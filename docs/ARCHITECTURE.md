# Architecture

## Overview

Creative Pipeline is a Python application for generating creative video content with voiceovers and captions. It orchestrates LLM-driven brief processing, embedding-based asset selection, video clip composition (via ffmpeg), voiceover generation (via ElevenLabs), caption rendering (ASS subtitles), and asset management. The full pipeline is exposed through a CLI (`generate` command) and a Streamlit web UI with human-in-the-loop review between pipeline stages.

> **See also:** [ARCHITECTURE-VISUAL.md](ARCHITECTURE-VISUAL.md) — diagram-first companion with tech view, domain view, ER, and coverage appendix.

## Module Map

```mermaid
graph TD
    CLI[cli]
    UI[ui]
    Pipeline[pipeline]
    FFmpeg[ffmpeg]
    Voiceover[voiceover]
    Captions[captions]
    Assets[assets]
    Config[config]

    CLI --> Pipeline
    UI[ui - Streamlit] --> Pipeline
    Pipeline --> FFmpeg
    Pipeline --> Voiceover
    Pipeline --> Captions
    Pipeline --> Assets
    FFmpeg --> Config
    Voiceover --> Config
    Captions --> Config
    Assets --> Config
```

## Module Details

### config

- **Path:** `src/config.py`
- **Status:** Implemented
- **Purpose:** Centralized application settings loaded from environment variables and `.env` files.
- **Key classes:**
  - `Settings(BaseSettings)` -- Pydantic settings model with fields for `elevenlabs_api_key`, `elevenlabs_voice_id`, `elevenlabs_model` (default: `"eleven_v3"`, validated against `ELEVENLABS_MODEL_CHAR_LIMITS`), `openai_api_key`, `gemini_api_key`, `llm_provider` (default: `"gemini"`), `llm_model` (default: `""` — empty uses provider default), `database_url` (default: `postgresql://localhost:5432/creative_pipeline`), and `assets_dir`.
  - `ELEVENLABS_MODEL_CHAR_LIMITS` — Module-level dict mapping model IDs to max character limits. Canonical registry used by config validation, `VoiceoverGenerator`, and CLI choices.
  - `settings` -- Module-level singleton instance.

### ffmpeg

- **Path:** `src/ffmpeg/`
- **Status:** Implemented
- **Purpose:** Video composition — normalizing clips to a target resolution and frame rate, then combining them via hard-cut concatenation or xfade transitions.
- **Key classes:**
  - `VideoComposer` — Main class. `compose(clips, output, resolution, transitions)` normalizes each clip, then either concatenates (hard cuts) or applies xfade transitions between them. When a transition's duration is `>=` the shortest adjacent clip (e.g. cut-rhythm trimmed a clip to 0.3s but dissolve is 0.5s), that single transition is silently demoted to a hard cut with a warning rather than failing the whole render. Also provides `mix_audio(video, audio, output)` for overlaying audio (pads video with `tpad` when audio is longer — see [ADR-003](adr/003-transition-overlap-compensation.md)) and `burn_subtitles(video, ass_file, output)` for burning ASS subtitles.
  - `TransitionType` — Enum of all 58 built-in ffmpeg xfade transitions plus `NONE` (hard cut).
  - `TransitionEffect` — Dataclass: `name` (TransitionType) + `duration` (0.1–2.0s).
  - `get_available_transitions()` — Returns list of xfade transition name strings (for UI dropdowns).
  - `CURATED_TRANSITIONS` — List of ~15 most useful transitions for the primary UI selector.
  - `TRANSITION_CATEGORIES` — Dict mapping category names to lists of transition names (all 58).
- **Normalization pipeline:** For each input clip: `fps=30` → `scale` (fit inside target) → `pad` (letterbox/pillarbox) → `libx264`/`aac`. Clips without audio get silent track injected. All normalized to `yuv420p`.
- **Transition pipeline:** After normalization, builds an ffmpeg `filter_complex` chain: `settb=AVTB` on each input → pairwise `xfade` (or `concat` for NONE) filters. Audio is stripped (`-an`) — the pipeline overlays TTS voiceover later. See [ADR-002](adr/002-xfade-two-pass.md).
- **Notes:** Uses `subprocess.run` directly. See [ADR-001](adr/001-subprocess-over-ffmpeg-python.md).

### ffmpeg/audio_mixer

- **Path:** `src/ffmpeg/audio_mixer.py`
- **Status:** Implemented
- **Purpose:** Audio mixing for transitions — SFX overlay, time-stretching, clip audio crossfade.
- **Key classes:**
  - `AudioMixer` — Main class. `mix_transition_audio(video, clip_paths, transitions, clip_durations, output, sfx_paths, keep_clip_audio)` handles all transition audio processing.
- **SFX processing pipeline:** trim silence (`silenceremove` filter) → time-stretch to transition duration (`atempo`, 0.5x–2.0x range) → position at transition offset (`adelay` + `amix`). SFX outside the atempo range are skipped with a warning.
- **Clip audio crossfade:** Extract audio from original clips, crossfade adjacent pairs with `acrossfade` (triangular curve), chain pairwise. Disabled by default (`--keep-clip-audio` to enable).
- **Notes:** Uses ffmpeg's `silenceremove` filter for silence detection rather than Python audio libraries, consistent with ADR-001. The `atempo` filter handles 0.5x–2.0x natively; outside this range the SFX is skipped with a warning.

### ffmpeg/music_mixer

- **Path:** `src/ffmpeg/music_mixer.py`
- **Status:** Implemented
- **Purpose:** Background music discovery and mixing — find MP3 files in `assets/music/`, mix background music with voiceover audio applying ducking, looping, volume scaling, and fade in/out. See [ADR-006](adr/006-background-music.md).
- **Key classes:**
  - `BackgroundMusicMixer` — Main class. `mix_music_with_voiceover(voiceover, music, output, volume, duck, loop, fade_in, fade_out, trim_start, trim_end)` produces a single combined audio file (voiceover + processed music) via ffmpeg.
  - `discover_music(music_dir)` — Module-level utility: returns sorted list of `.mp3` files in a directory (default `assets/music/`). Returns empty list if directory missing.
  - `probe_duration(path)` — Module-level utility: returns audio/video duration in seconds via ffprobe.
- **ffmpeg filter chain:** Optional trim (`-ss`/`-t` input flags for region extraction) → loop (`-stream_loop -1` for full track, `aloop` filter for trimmed sub-regions) → trim to voiceover length (`atrim`) → volume scaling (`volume`) → fade in/out (`afade`) → optional ducking (`sidechaincompress` with voiceover as sidechain: threshold=0.02, ratio=6, attack=20ms, release=1000ms) → mix with voiceover (`amix`).
- **Trim+loop interaction:** `-t` and `-stream_loop` are incompatible (ffmpeg caps total input to `-t` duration). When looping a trimmed sub-region, the mixer extracts the region with `-ss`/`-t` and uses the `aloop` filter to repeat it instead.
- **Music assets:** `assets/music/` — flat directory of MP3 files. No database integration. Users drop tracks there; UI and CLI discover them via `discover_music()`.
- **Notes:** The combined audio file replaces the plain voiceover in the existing pipeline — `composer.mix_audio()` and `_mix_audio_with_existing()` remain unchanged. Uses subprocess, consistent with ADR-001.

### voiceover

- **Path:** `src/voiceover/`
- **Status:** Implemented
- **Purpose:** Generate voiceover audio from text via the ElevenLabs API, with word-level timestamps.
- **Key classes:**
  - `VoiceoverGenerator` — Main class. `generate(text, voice_id, output_path, voice_settings, model_id)` calls ElevenLabs `convert_with_timestamps`, writes mp3, returns `VoiceoverResult` with word timestamps. Falls back to even distribution if alignment unavailable. After timestamp extraction, `_strip_audio_tags()` removes V3 audio tags (words matching `[...]` pattern like `[sighs]`, `[excited]`) from word timestamps so they don't appear in captions. Supports configurable `model_id` with instance-level and per-call overrides (same pattern as `voice_settings`). Validates text length against per-model character limits from `ELEVENLABS_MODEL_CHAR_LIMITS` before calling the API; warns on unknown models. See [ADR-007](adr/007-elevenlabs-v3-model-support.md). **Note:** TTS has no duration target — it speaks at the voice model's natural pace. Voiceover is now generated **before** asset selection (see [ADR-005](adr/005-voiceover-driven-duration.md)); word timestamps are mapped to segments to derive real per-segment durations that drive clip selection. The `tpad` safety net (see [ADR-003](adr/003-transition-overlap-compensation.md)) remains for minor ffprobe precision mismatches.
  - `VoiceoverResult` — Dataclass: `audio_path` (Path), `duration_seconds` (float), `word_timestamps` (list[WordTimestamp]).
  - `WordTimestamp` — Dataclass: `word` (str), `start_ms` (int), `end_ms` (int).
  - `SegmentVoiceover` (in `segment_mapper.py`) — Dataclass: `start_ms`, `end_ms`, `duration_seconds`, `word_timestamps` (subset for one segment).
  - `map_words_to_segments(word_timestamps, segment_texts, total_duration)` (in `segment_mapper.py`) — Maps word timestamps to segment boundaries by sequential word matching. Falls back to proportional text-length split on mismatch, with warning logs.
  - `estimate_cost(text)` — Estimates API cost based on character count.
- **Config:** `elevenlabs_voice_id` (default: Sarah / `EXAVITQu4vr4xnSDxMaL`), `elevenlabs_api_key`, `elevenlabs_model` (default: `"eleven_v3"`). Model selection flows through `CreativeBrief.tts_model` → `RenderBrief.tts_model` → `VoiceoverGenerator.generate(model_id=...)`.
- **Voice cache:** Voice metadata (names, IDs, descriptions, preview URLs) is cached in `src/ui/static/voices.json`, generated by `scripts/fetch_voices.py` from the ElevenLabs API. The UI loads this file at startup to populate the voice selector.

### captions

- **Path:** `src/captions/`
- **Status:** Implemented
- **Purpose:** Generate ASS (Advanced SubStation Alpha) subtitle files from word-level timestamps with configurable styles and karaoke-style word highlighting.
- **Key classes:**
  - `CaptionGenerator` — Main class. `generate(word_timestamps, style)` builds a complete ASS subtitle string with karaoke `\k` tags. `save(ass_content, output_path)` writes to file.
  - `CaptionStyle` — Dataclass for styling: font, colors, outline, position, animation mode. Optional `highlight_color` for per-word karaoke color change. Default `margin_v=350` targets the TikTok/Meta ads safe zone. **New fields:**
    - `back_color` (str, default `"&H00000000"`) — ASS BackColour; visible when `border_style=3` (opaque box). Use `rgb_hex_to_ass()` to convert from Streamlit color pickers.
    - `border_style` (int, default `1`) — ASS BorderStyle: `1` = outline+shadow (standard), `3` = opaque box behind text (no outline rendered).
    - `bold` (int, default `0`) — ASS bold flag: `0` = normal, `-1` = bold.
    - `margin_l` / `margin_r` (int, default `0`) — Left/right margins in pixels; use `SAFE_ZONE["left"]` / `SAFE_ZONE["right"]` (60px each) for side-safe positioning on 1080px-wide vertical video.
  - `CAPTION_PRESETS` — Module-level dict mapping string names to `CaptionStyle` presets. Shared by CLI, Stage2Pipeline, and PipelineRunner (single source of truth). **12 presets total** (4 original + 8 new):
    - Original: `bold_white`, `yellow_highlight`, `minimal_clean`, `word_highlight`
    - `big_center_white` / `big_center_yellow` / `big_center_highlight` — Large statement text (font_size=64, alignment=center, margin_l/r=60 for safe zones, bold=-1). Suited for hooks and punchy statements.
    - `tiktok_classic` — Mimics TikTok's native auto-caption style: white text, border_style=3, semi-transparent black box (back_color=`&H80000000`).
    - `reels_bold` — Instagram Reels chunky captions: font_size=56, heavy shadow (shadow_depth=4), bold=-1.
    - `neon_pop` — Energetic word-highlight style: cyan primary with magenta highlight_color for karaoke pop effect.
    - `minimal_dark` — Luxury/beauty aesthetic: small dark text (primary_color=`&H00404040`) on semi-transparent light box (border_style=3, back_color=`&H80FFFFFF`).
    - `subtitle_bar` — Educational style: white text on solid dark bar (border_style=3, back_color=`&H00333333`) with side margins.
  - `SAFE_ZONE` — Module-level dict of safe-zone pixel values for 1080×1920 vertical video: `{"top": 150, "bottom": 350, "left": 60, "right": 60}`. `top` guards against platform status bars; `bottom` guards against engagement buttons and swipe zones. Used by center-aligned presets and the UI caption editor.
  - `rgb_hex_to_ass(hex_color)` — Converts `'#RRGGBB'` (Streamlit color picker format) to ASS `'&H00BBGGRR'` (alpha=00, opaque). ASS stores channels in reversed BGR order.
  - `ass_to_rgb_hex(ass_color)` — Converts ASS `'&HAABBGGRR'` back to `'#RRGGBB'` (alpha stripped). Used to pre-populate Streamlit color pickers from a preset's stored ASS value.
- **`CaptionStyle` direct-pass:** `CreativeBrief.caption_style` accepts `str | CaptionStyle`. When a `CaptionStyle` object is passed (from the UI caption editor), both `Stage2Pipeline._build_render_brief()` and `PipelineRunner.prepare_and_render()` detect it via `isinstance(brief.caption_style, CaptionStyle)` and pass the object directly to the render layer, bypassing the `CAPTION_PRESETS` lookup. String values still resolve via the preset dict (backward compatible).
- **Caption customization UI:** Steps 1 and 4 in the Streamlit wizard share a caption customization form via `_render_caption_form(preset_key, defaults, key_prefix)` (in `src/ui/views/generate.py`). The form renders per-field overrides: font name/size, position, text color (color picker), outline color/width, animation mode, highlight color, and an opaque box toggle with back-color picker. `key_prefix` prevents widget key collisions between Step 1 (empty prefix) and Step 4's "Edit Captions" (`"reedit_"` prefix). `_build_caption_style_from_widgets(preset_key, key_prefix)` reads widget state and constructs a `CaptionStyle`. `_resolve_caption_style()` compares each override against the selected preset's defaults; if any field differs, it constructs and returns a `CaptionStyle` object. If all fields match the preset, it returns the preset key string — ensuring presets stay lightweight and only custom styles carry full objects.
- **Config:** No config needed — pure string building, no external dependencies.

### assets

- **Path:** `src/assets/`
- **Status:** Partially implemented (embeddings, database, and ingest modules)
- **Purpose:** Manage source assets (images, clips, fonts, audio) -- fetching, caching, organizing, and embedding them for the pipeline.

### assets/embeddings

- **Path:** `src/assets/embeddings.py`
- **Status:** Implemented
- **Purpose:** Compute semantic content and visual style embeddings for video assets, enabling text-to-image retrieval and visual consistency filtering.
- **Key classes:**
  - `EmbeddingService` — Main class. `embed_image(image)` and `embed_text(text)` return normalized 1152d SigLIP 2 vectors. `embed_video_keyframes(video_path, num_frames)` extracts and embeds keyframes. `embed_asset_full(video_path, num_frames)` — Single-pass method: extracts frames once, computes per-frame SigLIP content (1152d) and HSV style (149d) vectors, returns aggregates (L2-normalized means) plus all keyframe embeddings and timestamps. `compute_style_from_frame(frame)` — Computes 149d style vector from a single PIL Image frame. `style_similarity(vec_a, vec_b)` computes cosine similarity between style vectors. `embed_asset(video_path)` returns an `AssetEmbeddings` dataclass with all embeddings. **Note:** `embed_video_representative()` is deprecated in favor of `embed_asset_full()`.
  - `AssetEmbeddings` — Dataclass: `content_embedding` (1152d), `style_embedding` (149d), `keyframe_embeddings` (list of 1152d vectors), `keyframe_style_embeddings` (list of 149d vectors), `keyframe_timestamps` (list of floats in seconds).
  - `extract_frames(video_path, num_frames)` — Module-level utility: extracts evenly-spaced frames as PIL Images via ffmpeg.
- **Content embedding:** SigLIP 2 (`google/siglip2-so400m-patch14-384`) via `transformers`. Model lazy-loaded as module singleton, GPU if available, CPU fallback. Both image and text embed into the same 1152d space.
- **Style embedding (149d):** 128d HSV histogram (8 hue × 4 sat × 4 val bins, averaged across sampled frames) + 21d statistics (brightness mean/std, saturation mean/std, contrast ratio via log-scale, 5 dominant colors via K-means on 256×256 resized frames, color diversity). Histogram and stats are L2-normalized independently before concatenation to ensure equal contribution (without this, stats dominate and histogram signal is lost). Final vector is L2-normalized.
- **Why two embeddings:** SigLIP entangles content and style — searching for "warm-toned" also biases toward warm-toned content (sunsets, food), missing warm-toned product shots. Separating style into a cheap vector enables: (1) search by CONTENT via SigLIP cosine, (2) filter by STYLE via style_similarity threshold (e.g., 0.75 against a "style anchor" clip), ensuring visual coherence without manual tagging. Empirically, content and style similarities have ~0.18 Pearson correlation — they measure nearly independent signals.
- **Dependencies:** torch, transformers, Pillow, scikit-learn, numpy (all lazy-imported to avoid module-level import cost).

### assets/database

- **Path:** `src/assets/database.py`
- **Status:** Implemented
- **Purpose:** PostgreSQL + pgvector storage for video assets and embeddings. Stores source videos and scene clips with dual vector embeddings, supports content/style/two-stage search.
- **Key classes:**
  - `AssetDatabase` — Main class. Connection pooling via `psycopg2.pool.SimpleConnectionPool`. `migrate()` creates pgvector extension, tables, and conditionally IVFFlat indexes (deferred until ≥200 rows — empty tables use sequential scan). CRUD: `insert_source_video`, `insert_asset`, `get_by_id`, `get_source_video`, `find_source_by_hash` (dedup lookup via JSONB metadata), `get_scenes_for_source`, `count`, `count_source_videos`, `list_tags`, `list_tags_with_counts` (tag + count, sorted desc), `update_scene_count`, `delete_asset` (with file cleanup), `delete_source_video` (with optional cascade). Search: `search_by_content` (cosine + filters), `search_by_style` (cosine + min_similarity), `search_two_stage` (content retrieval → style re-ranking), `search_by_text` (embed text → two-stage).
  - `SourceVideoRecord` — Dataclass mirroring `source_videos` table (original files before scene splitting).
  - `AssetRecord` — Dataclass mirroring `assets` table (scene clips with embeddings and metadata).
- **Schema:**
  - `source_videos` — tracks original source videos with metadata (duration, resolution, fps, file_size, scene_count, scene_threshold). Includes 6 Drive columns (drive_file_id, drive_folder_id, etc.).
  - `assets` — scene clips with dual pgvector columns: `content_embedding vector(1152)` (SigLIP semantic, L2-normalized mean of keyframes) and `style_embedding vector(149)` (HSV histogram + color stats, L2-normalized mean of keyframes).
  - `asset_keyframes` — per-frame embeddings. Stores individual keyframe vectors with FK to assets (ON DELETE CASCADE). Columns: `id` (SERIAL PRIMARY KEY), `asset_id` (UUID FK), `frame_index` (INT, 0-4 for 5 frames per asset), `content_embedding vector(1152)` (SigLIP), `style_embedding vector(149)` (HSV), `timestamp_seconds` (FLOAT, frame position in video). Supports re-ranking search results by max-keyframe similarity for precision.
  - `characters` — recurring people detected across the asset library. Columns: `id` (UUID PK), `name` (TEXT — user-facing label, e.g. "Sarah"), `face_embedding vector(512)` (ArcFace centroid, mean of all face_samples; nullable for manual-only characters), `thumbnail_path`, `source_type` (TEXT: `real` / `ai_avatar` / `unknown`), `metadata` (JSONB), `created_at`, `updated_at`. See [ADR-012](adr/012-character-consistency.md).
  - `asset_characters` — junction table linking clips to characters. Columns: `asset_id` (UUID FK ON DELETE CASCADE), `character_id` (UUID FK ON DELETE CASCADE), `confidence` (FLOAT 0-1 — face-detection score or 1.0 for manual links), `is_primary` (BOOLEAN). UNIQUE on (asset_id, character_id).
  - `character_face_samples` — per-clip face embeddings used to compute the character centroid. Columns: `id` (UUID PK), `character_id` (UUID FK), `face_embedding vector(512)`, `source_asset_id`, `frame_timestamp`, `created_at`. Insert/delete trigger automatic centroid recomputation.
  - `generated_videos` — tracks every rendered video ad. Stable columns for filtering (status, platform, actual_duration, style_coherence, total_cost, hook_asset_ids UUID[]). JSONB columns for flexible data (settings, segments with per-asset scores, costs). Status lifecycle: draft → approved/rejected. CHECK constraint on status. External ID field for future ad platform matching.
- **Search paths:**
  1. **Content search** — cosine similarity on SigLIP 1152d aggregate (fast, uses pgvector indexes), with optional filters (scene_type, tags ANY match, min/max duration). Results optionally re-ranked using max-keyframe similarity for precision.
  2. **Style search** — cosine similarity on HSV 149d, with optional min_similarity threshold.
  3. **Two-stage search** — fetch top limit×3 by content cosine (uses aggregate), then re-rank with blended score: `final = (1 - style_weight) × max(keyframe_content_scores) + style_weight × style_score`. Falls back to aggregate scoring for assets without keyframes. Query vectors are L2-normalized before dot-product re-ranking.
  4. **`get_keyframes_for_assets(asset_ids)`** — Helper: batch-fetches keyframe embeddings for a set of assets from `asset_keyframes` table. Used for re-ranking precision.
  5. **Character-filtered search** — `search_by_content`, `search_by_content_with_scores`, and `search_two_stage` accept `character_id: UUID | None` and `min_character_confidence: float = 0.4`. When set, the query JOINs `asset_characters` and restricts to clips linked to that character with confidence ≥ threshold (see [ADR-012](adr/012-character-consistency.md)).
- **Character CRUD:** `insert_character`, `get_character`, `list_characters`, `update_character`, `delete_character`, `link_asset_to_character` (UPSERT — preserves higher confidence on conflict), `unlink_asset_from_character`, `get_characters_for_asset`, `get_assets_for_character`, `insert_face_sample` (auto-recalcs centroid), `delete_face_sample` (auto-recalcs centroid), `get_face_samples`, `recalculate_character_centroid`, `merge_characters(source_id, target_id)` (atomic: reassigns links + samples, keeps higher confidence on overlap, recalcs centroid, deletes source; returns target's new clip count).
- **Find unprocessed assets:** `find_assets_without_keyframes()` (for `backfill-keyframes`), `find_assets_without_character_links()` (for `backfill-faces`), and `find_assets_without_captions()` (for `backfill-captions`).
- **Caption columns** (ADR-013): `caption_text TEXT` and `caption_embedding vector(1152)` added for dense-caption hybrid retrieval. Both nullable. IVFFlat index `idx_caption_emb` created when ≥200 captioned rows.
- **Indexes:** IVFFlat with `vector_cosine_ops` — `idx_content_emb` (lists=20) and `idx_style_emb` (lists=10). IVFFlat indexes are **deferred** until the table has ≥200 rows (IVFFlat cannot be created on empty tables). `migrate()` checks row count and skips index creation on fresh installs; queries fall back to sequential scan until indexes exist. Functional index `idx_file_hash` on `source_videos (metadata->>'file_hash')` for dedup lookups.
- **Implementation notes:** Numpy arrays are passed directly to psycopg2 (no `.tolist()`) — `register_vector` provides native numpy→pgvector adapters. Row mappers return pgvector's numpy arrays as-is (no redundant copy). Query vectors in `search_two_stage` are L2-normalized before dot-product re-ranking.
- **Dependencies:** psycopg2-binary, pgvector, PostgreSQL with pgvector extension.

### assets/face_detector

- **Path:** `src/assets/face_detector.py`
- **Status:** Implemented
- **Purpose:** Detect faces in keyframes and produce 512d ArcFace embeddings for character matching/clustering. See [ADR-012](adr/012-character-consistency.md).
- **Key classes:**
  - `FaceDetector` — Main class. `detect_faces(frame_bgr)` returns list of `DetectedFace` (bbox, confidence, 512d embedding) — applies `min_confidence=0.6` and `min_area_pct=0.05` filters to drop background people. `match_to_characters(embedding, characters, threshold=0.55)` returns best-matching character (cosine sim ≥ threshold) or None. `cluster_faces(embeddings, distance_threshold=0.55)` runs agglomerative clustering and returns groups of indices. `aggregate_keyframe_faces(faces_per_frame)` averages embeddings of the same person across keyframes — returns one centroid per detected person.
  - `InsightFaceBackend` — Lazy wrapper around InsightFace `buffalo_l` ONNX model pack (`onnxruntime` CPU provider). Model auto-downloads on first use (~280 MB to `~/.insightface/models/`).
- **Pipeline call site:** `AssetIngestor` invokes the detector during ingest (per-scene) and end-of-batch (cluster unmatched). The detector is also invoked by the `backfill-faces` CLI for assets ingested before face detection was wired.
- **Dependencies:** `insightface>=0.7.3`, `onnxruntime>=1.17.0`. Build deps required for the slim Docker image — see `Dockerfile` builder stage.

### assets/ingest

- **Path:** `src/assets/ingest.py`
- **Status:** Implemented
- **Purpose:** Ingest video files into the pipeline — copy originals, detect scenes, split clips, embed, auto-tag, detect faces, and store in database. Implements Option C hybrid storage.
- **Key classes:**
  - `AssetIngestor` — Main class. Constructor takes `AssetDatabase`, `EmbeddingService`, `assets_dir`, optional `drive_connector`, and optional `face_detector` (when provided, face detection runs per-scene; when None, face detection is skipped — backward compatible). `ingest_file(video_path, ..., max_scene_duration=5.0)` ingests a single video: copies original, runs PySceneDetect, enforces max scene duration (sub-splits scenes > limit into equal chunks via `_enforce_max_duration()`), splits scenes via ffmpeg, embeds each scene with `embed_asset_full()` (single-pass: 5 keyframes for content + style), auto-tags using first 3 keyframe embeddings, **runs face detection on keyframes via `_process_faces_for_scene()` (matches to existing characters or buffers as unmatched)**, inserts asset + keyframes into DB. After all scenes for a video are processed, `_flush_unmatched_characters()` clusters the unmatched face embeddings into new "Unknown Character" rows (pending UI rename). Deduplicates by file content hash (SHA-256, chunked for large files). `reingest_source(source_video_id, threshold, max_scene_duration)` deletes old scenes and re-ingests with new threshold, preserving scene_type/tags/source metadata. `ingest_directory(dir_path, recursive)` walks a directory and ingests all video files with tqdm progress. `ingest_precut_clips(dir_path, max_scene_duration=5.0)` ingests pre-cut clips; clips exceeding max duration are sub-split. `auto_tag(video_path=None, frame_embeddings=None)` classifies scenes by matching frame embeddings against 15 predefined descriptions (cached); accepts pre-computed embeddings to skip frame extraction. `backfill_keyframes(num_frames)` populates keyframes for existing assets without them (CLI: `python -m src.cli backfill-keyframes`). **`backfill_faces()` runs face detection on assets that have no `asset_characters` entry yet — same per-scene + cluster flow as ingest. CLI: `python -m src.cli backfill-faces` (intended for assets ingested before face detection was wired). Result dict reports `assets_processed`, `assets_with_faces`, `new_characters_created`.** `get_storage_stats()` returns disk usage summary.
  - `_enforce_max_duration(scenes, max_duration)` — Module-level helper. Splits any scene longer than `max_duration` into equal chunks ≤ limit. A 12s scene with max=5s becomes 3×4s. Pass `max_duration <= 0` to disable.
  - `IngestResult` — Dataclass: `source_video_id`, `asset_ids`, `scene_count`, `skipped`.
- **Storage model:** Originals in `ASSETS_DIR/originals/{uuid}_{filename}.mp4`, scene clips in `ASSETS_DIR/scenes/{source_video_id}_scene_{index:03d}.mp4`. All scene clips re-encoded to 1080x1920, 30fps, libx264, aac. Videos without audio get a silent track injected during re-encoding.
- **Auto-tagging:** Uses first 3 of 5 pre-computed keyframe embeddings (no separate frame extraction), computes cosine similarity against 15 predefined scene descriptions (product_closeup, lifestyle_outdoor, etc.), returns top-3 with avg similarity > 0.15. Description embeddings are cached after first computation.
- **Caption generation** (opt-in via `AssetCaptioner`, see ADR-013): 3 keyframes → Gemini 2.5 Flash → 1–2 sentence caption → SigLIP text embed → stored alongside content/style embeddings. Failure is logged; row inserts with NULL captions (ingest never aborts).
- **Dependencies:** PySceneDetect (ContentDetector), ffmpeg (subprocess), tqdm.
- **Known limitations / future work:**
  - **Scene boundary precision:** `_split_and_reencode` uses `-ss` before `-i` (input seeking, keyframe-based) for speed. For scenes where a cut falls mid-GOP, a few frames from the adjacent scene may leak. For frame-exact splits, use `-ss` after `-i` (slower, decode-based). Current approach is the standard fast path and the re-encode trims precisely with `-t`.
  - **Shared ffprobe utility:** `_ffprobe_metadata` in ingest.py and `_probe_duration` in embeddings.py both call ffprobe with overlapping logic. Could be unified into a shared utility, but they serve different needs (ingest needs full metadata, embeddings only needs duration).

### assets/captioner (dense-caption retrieval)

- **Path:** `src/assets/captioner.py`
- **Status:** Implemented (opt-in via `settings.enable_caption_retrieval`, default True)
- **Purpose:** Generate a 1–2 sentence natural-language caption from 3 asset keyframes via Gemini 2.5 Flash. Caption is SigLIP-text-embedded and stored alongside the existing content/style embeddings so AssetSelector can run hybrid visual+caption retrieval (see ADR-013).
- **Key classes:**
  - `AssetCaptioner` — `caption_asset(keyframes: list[PIL.Image], metadata: dict) -> str`. Uses `gemini-2.5-flash` at `temperature=0.0`. Wraps `gemini_retry.call_with_retry`. Thread-safe `total_cost_usd` accumulation.
- **Cost:** ~$0.0002 per asset at Gemini 2.5 Flash pricing.
- **Config:** `settings.asset_captioner_model` (default `"gemini-2.5-flash"`). `settings.enable_caption_retrieval` (bool, default True). `settings.caption_retrieval_k` (int, RRF constant default 60).
- **Backfill:** `python -m src.cli assets backfill-captions [--limit N] [--batch-size B] [--dry-run]` populates captions for historical assets. NULL-only; never overwrites existing values.
- **Dependencies:** `google-genai`, PIL, existing `gemini_retry` helper.

### assets/drive

- **Path:** `src/assets/drive.py`
- **Status:** Implemented
- **Purpose:** Google Drive integration for fetching raw video footage as the primary source of truth (read-only access via `drive.readonly` scope).
- **Key classes:**
  - `DriveConnector` — Wraps the Google Drive v3 API. Constructor takes `config: Settings` and `db: AssetDatabase`. `authenticate()` runs OAuth2 InstalledAppFlow (loads/refreshes `token.json`, opens browser if needed). Token files are written with `0o600` permissions. `list_videos(folder_id, recursive)` returns `list[DriveVideoInfo]` with pagination and `already_ingested` flag (checked against `source_videos.drive_file_id`). `list_folders(parent_folder_id)` returns folder structure with video/subfolder counts. `get_file_info(file_id)` retrieves single file metadata. `download_to_temp(file_id, progress_callback)` downloads to `/tmp/creative-pipeline/{uuid}/`, with file size guard (`google_drive_max_file_size_gb`, default 10GB), returns local path. Caller must clean up temp files.
  - `DriveVideoInfo` — Dataclass: `file_id`, `name`, `mime_type`, `size_bytes`, `folder_id`, `folder_path`, `modified_time` (timezone-aware UTC), `already_ingested`.
  - `DriveFolderInfo` — Dataclass: `folder_id`, `name`, `path`, `video_count`, `subfolder_count`.
  - Exceptions: `DriveAuthError`, `DriveDownloadError`, `DriveNotFoundError`, `DriveQuotaError`. All API calls go through `_handle_api_error()` which maps HTTP 404→`DriveNotFoundError`, 403→`DriveQuotaError`.
- **Ingestion methods** (on `AssetIngestor`, injected via `drive_connector` param):
  - `ingest_from_drive(file_id, force=False)` — download → ffprobe → hash → insert source_videos (with `file_path="drive://{file_id}"`) → scene detect → split + embed + auto-tag → update scene_count. Temp always cleaned in `finally`. Partial ingest rolled back via `delete_source_video(cascade=True)`.
  - `ingest_drive_folder(folder_id, recursive)` — list new videos, ingest each sequentially with tqdm. Per-file failures logged but don't abort batch.
  - `reingest_from_drive(source_video_id)` — re-download from Drive, delete old data, re-process with new threshold. Rejects local-only sources.
- **Data flow:**
  ```
  Drive → download_to_temp → ffprobe + hash + scene detect + embed → scenes/ clips + DB rows → delete temp
  ```
- **CLI commands** (`python -m src drive <subcommand>`):
  - `auth` — OAuth2 setup, prints connected email
  - `ls [--folder] [--recursive]` — table of videos with ingestion status
  - `folders [--folder]` — table of subfolders with counts
  - `ingest --file FILE_ID [--threshold] [--max-scene-duration] [--force] [--scene-type] [--tags]` — ingest single video
  - `ingest-folder [--folder] [--recursive] [--threshold] [--max-scene-duration] [--scene-type] [--tags]` — ingest all new videos
  - `reingest --source-id UUID [--threshold]` — re-download + re-process
- **Database schema** — 6 additive nullable columns on `source_videos`:
  - `drive_file_id` (TEXT UNIQUE) — Google Drive file ID, NULL for local sources
  - `drive_folder_id` (TEXT) — parent folder ID on Drive
  - `drive_folder_path` (TEXT) — folder hierarchy path (e.g. "Assets/March Shoot/Raw")
  - `drive_filename` (TEXT) — original filename on Drive
  - `drive_modified_at` (TIMESTAMPTZ) — Drive's `modifiedTime` (UTC)
  - `drive_size_bytes` (BIGINT) — file size on Drive
  - `file_path` set to `drive://{file_id}` for Drive sources (synthetic, no local original)
  - Migration: `migrate()` adds columns via conditional ALTER TABLE (checks `information_schema.columns`), idempotent
  - New methods: `get_source_by_drive_id()`, `list_source_videos_by_folder()`
- **Config fields** (in `Settings`): `google_drive_credentials_path`, `google_drive_token_path`, `google_drive_folder_id`, `google_drive_temp_dir`, `google_drive_max_file_size_gb`
- **Dependencies:** google-api-python-client, google-auth-oauthlib, google-auth-httplib2

### pipeline

- **Path:** `src/pipeline/`
- **Status:** Implemented (Stage 1 + BriefProcessor + AssetSelector + Stage 2)
- **Purpose:** Top-level orchestrator that wires together ffmpeg, voiceover, captions, and assets into an end-to-end content generation workflow.
- **Key classes:**
  - `Stage1Pipeline` — Orchestrates a full render: compose clips → (optional) mix transition audio → generate voiceover → (optional) mix background music → generate captions → mix audio → burn subtitles. Constructor accepts optional `VideoComposer`, `VoiceoverGenerator`, `CaptionGenerator`, `AudioMixer`, `BackgroundMusicMixer` for dependency injection.
  - `RenderBrief` — Dataclass: `script_text`, `clip_paths`, `voice_id`, `caption_style`, `resolution`, `transitions` (`list[TransitionEffect] | None` — one per clip boundary, supports per-transition types), `output_path`, `sfx_paths`, `keep_clip_audio`, `background_music_path` (Path|None), `music_volume` (0.0–1.0, default 0.2), `music_fade_in`/`music_fade_out` (seconds, default 2.0), `music_loop` (bool, default True), `music_duck` (bool, default True). See [ADR-006](adr/006-background-music.md).
  - `RenderResult` — Dataclass: `output_path`, `duration`, `voiceover_cost`, `render_time_seconds`, `intermediate_id` (str|None — identifies the saved intermediate for caption re-editing).
- **Caption re-editing:** After `mix_audio` and before `burn_subtitles`, the pipeline saves the pre-caption video and word timestamps to `output/.intermediates/<render_id>/` via `save_intermediate()`. This enables `reburn_captions(intermediate_id, caption_style, output_path)` — regenerates only the ASS file and burns it, skipping composition, TTS, and audio mixing (~85-90% faster than a full re-render). The intermediate is a copy of `_tmp_mixed.mp4` plus a `metadata.json` with serialized word timestamps and caption style.
- **Music re-editing:** The intermediate system also stores the pre-audio video (`pre_audio.mp4` — composed video before voiceover/music mixing) and the raw voiceover audio (`voiceover.mp3`). `remux_music(intermediate_id, music_path, ..., caption_style, output_path)` loads these, re-mixes voiceover with new music settings via `BackgroundMusicMixer`, mixes audio onto the pre-audio video, and re-burns captions — skipping composition and TTS entirely. See [ADR-011](adr/011-music-re-editing.md).
- **Error handling:** Each pipeline step is wrapped with `_run_step()` which logs timing and raises `RuntimeError(f"Stage1 failed at step '{name}'")` with chained exception on failure.
- **Temp files:** Intermediate files (`_tmp_*`) in the output directory are cleaned up on success, retained on failure for debugging.
- **Intermediate files:** Pre-caption videos, pre-audio videos, and voiceover audio saved to `output/.intermediates/` for caption and music re-editing. Cleaned up eagerly on Approve/Reject/Start New, with a 6-hour TTL safety-net sweep at app startup and before each render. See `src/pipeline/intermediates.py`.

### pipeline/stage2

- **Path:** `src/pipeline/stage2.py`
- **Status:** Implemented
- **Purpose:** Full creative pipeline orchestrator — takes a `CreativeBrief`, runs it through BriefProcessor → AssetSelector → Stage1Pipeline, and returns a `Stage2RenderResult` with cost tracking and asset traceability.
- **Key classes:**
  - `Stage2Pipeline` — Main class. Uses composition (owns BriefProcessor, AssetSelector, Stage1Pipeline). Constructor accepts optional dependencies (hybrid DI — None creates from `settings`, injected deps used as-is). `render(brief: CreativeBrief) -> Stage2RenderResult` orchestrates the full pipeline. `close()` cleans up self-created database connections (respects `_owns_database` flag — injected DBs are not closed).
  - `Stage2RenderResult` — Dataclass: `output_path`, `duration`, `render_time_seconds`, `brief_processing_cost` (LLM provider — Gemini or OpenAI), `voiceover_cost` (ElevenLabs), `total_cost`, `selected_assets` (list[SelectedAssetInfo]), `style_coherence_score`, `segment_breakdown` (list[SegmentBreakdown]).
  - `SelectedAssetInfo` — Dataclass: `asset_id`, `source_video_id`, `filename` — traceability for each selected clip.
  - `SegmentBreakdown` — Dataclass: `segment_type`, `duration`, `asset_count`, `avg_content_score`, `avg_style_score` — per-segment summary.
- **Pipeline flow:**
  1. Early validation (caption_style, transition name — before any API calls)
  2. Empty database check (`database.count() == 0` → fail fast)
  3. `BriefProcessor.process(brief)` → `ProcessedBrief` (LLM call, returns processing_cost)
  4. Generate voiceover (`stage1.voiceover.generate`) → `VoiceoverResult` (see [ADR-005](adr/005-voiceover-driven-duration.md))
  5. `map_words_to_segments(word_timestamps, segment_texts)` → override `segment.target_duration` with real voiceover durations
  6. `AssetSelector.select(segments, style_config, database, embedding_service)` → `SelectionResult` (now uses real durations)
  7. `build_transitions_list(brief, total_clips, segment_clip_counts)` → `list[TransitionEffect] | None` (default + per-segment-boundary overrides, see [ADR-004](adr/004-per-transition-selection.md))
  8. `_prepare_clips(segment_assets, temp_dir, transition_overlap)` → trimmed clip paths
  9. `_build_render_brief(processed, clip_paths, brief, transitions, voiceover)` → `RenderBrief` for Stage1 (includes pre-generated voiceover + music fields)
  10. `Stage1Pipeline.render(render_brief)` → `RenderResult` (skips voiceover generation, reuses pre-generated audio; if `background_music_path` set, mixes music with voiceover before audio overlay — see [ADR-006](adr/006-background-music.md))
  11. `_build_result(...)` → `Stage2RenderResult` with costs, traceability, breakdown
- **Clip trimming (`_prepare_clips`):** For overfilled segments (`needs_trimming=True`), drops trailing clips while overshoot exceeds their duration, then trims the last remaining clip via `ffmpeg -t <duration> -c copy`. Accepts `transition_overlap` — total seconds lost to xfade overlaps — and distributes it proportionally across segments as extra trim budget, so the composed video matches the target duration after transitions are applied. Validates: no empty asset lists, no None `duration_seconds` during trimming, no negative trimmed duration. Trimmed clips saved to temp directory; originals referenced directly from `scenes/`.
- **Temp files:** Trimmed clips in `tempfile.mkdtemp(prefix="stage2_")`. Cleaned up on success (`shutil.rmtree`), retained on failure for debugging.
- **Cost tracking:** `ProcessedBrief.processing_cost` (from LLM provider — each provider calculates cost from its own token pricing) + `RenderResult.voiceover_cost` (ElevenLabs: 0.0003/char).
- **Dependencies:** All pipeline modules (brief_processor, asset_selector, stage1), assets modules (database, embeddings), captions (CAPTION_PRESETS).

### pipeline/llm_provider

- **Path:** `src/pipeline/llm_provider.py`
- **Status:** Implemented
- **Purpose:** LLM provider abstraction — protocol + implementations for Gemini (default) and OpenAI, with a factory function for config-driven creation.
- **Key classes:**
  - `LLMProvider` — Protocol: `call(system_prompt, user_prompt) -> tuple[dict, float]`. Returns parsed JSON dict and cost in USD.
  - `GeminiProvider` — Google Gemini via `google-genai` SDK. Default model: `gemini-2.5-flash`. Uses `response_mime_type: "application/json"` for structured output, `system_instruction` for system prompts, and `temperature=0.0` for deterministic output across ShotPlanner / NarrationRewriter / BriefProcessor. Wraps calls in the shared `gemini_retry.call_with_retry` helper (5 attempts, 2/4/8/16/32 s, retries `ServerError`, 429, and `httpx.ReadTimeout`). Pricing: $0.30/$2.50 per 1M tokens (input/output). Validates empty candidates (content filtering) and empty API key. Token count fields accessed defensively via `getattr` with fallback.
  - `OpenAIProvider` — OpenAI via `openai` SDK. Default model: `gpt-4o-mini`. Uses `response_format: {"type": "json_object"}`. Pricing: $0.15/$0.60 per 1M tokens. Validates empty choices, None content (refusal), and empty API key.
  - `create_llm_provider(provider, model)` — Factory. Reads `settings.llm_provider` (default `"gemini"`) and `settings.llm_model` (empty → provider default). Returns the appropriate provider instance.
- **Lazy imports:** Both providers defer SDK imports (`openai`, `google.genai`) to first use. Gemini uses a module-level `genai = None` + `_ensure_genai()` pattern for testability.
- **JSON parsing:** `_parse_json_lenient()` — both providers use a lenient JSON parser that first tries strict `json.loads()`, then falls back to bracket-matching to extract the outermost valid JSON object. This handles Gemini occasionally returning extra trailing braces or garbage after valid JSON, even with `response_mime_type: "application/json"`.
- **Error handling:** Retryable HTTP errors (429 rate-limit, 503 overload) → `LLMOverloadedError(RuntimeError)`. Other SDK errors → `RuntimeError`. JSON parse errors → `ValueError` with raw content. Programming errors (`TypeError`, `AttributeError`) are re-raised in GeminiProvider to avoid masking bugs. The UI catches `LLMOverloadedError` in Step 1 brief processing and retries up to 3 times with a 5-second countdown between attempts.
- **Dependencies:** openai (lazy), google-genai (lazy).

### pipeline/brief_processor

- **Path:** `src/pipeline/brief_processor.py`
- **Status:** Implemented
- **Purpose:** Translate a high-level `CreativeBrief` into a structured `ProcessedBrief` using an LLM, producing a segmented voiceover script with per-segment visual search queries for downstream clip selection.
- **Key classes:**
  - `BriefProcessor` — Main class. `process(brief)` sends the brief to the LLM and returns a `ProcessedBrief` with `processing_cost`. Constructor accepts optional `LLMProvider` (default: created via `create_llm_provider()` factory, which reads `settings.llm_provider`). `_call_llm()` extracts system/user from a messages list and delegates to `provider.call()`, returning `tuple[dict, float]` (parsed JSON + cost in USD).
  - `CreativeBrief` — Input dataclass: `hook_text`, `body_text`, `cta_text`, `creative_direction`, `brief_text` (single-text alternative to hook/body/cta), `platform` (meta/tiktok/youtube_shorts), `duration_target` (seconds), `style_consistency` (0.0–1.0), `style_anchor_mode` (first_clip/reference_clip/average), `style_reference_path`, `default_transition` (str|None), `default_transition_duration` (default 0.3), `transition_overrides` (list[dict]|None), `voice_id` (default "default"), `tts_model` (default "eleven_v3"), `voice_style` (default "auto" — one of 10 presets: auto/energetic/calm/urgent/playful/cinematic/warm/mysterious/professional/raw; only effective with V3 model), `caption_style` (`str | CaptionStyle`, default `"bold_white"` — accepts a preset key string or a fully-constructed `CaptionStyle` object from the UI editor), `background_music_path` (Path|None), `music_volume` (0.0–1.0, default 0.2), `music_fade_in`/`music_fade_out` (seconds, default 2.0), `music_loop` (bool, default True), `music_duck` (bool, default True), `output_path`, `tags` (list[str], default empty — optional tag filter for asset selection), **`character_id` (UUID|None — auto-coerced from string for YAML briefs), `character_consistency` (bool, default False — enables character-aware selection; raises ValueError if True without `character_id`)**. Validated in `__post_init__`. See [ADR-006](adr/006-background-music.md) for music fields, [ADR-012](adr/012-character-consistency.md) for character fields.
  - `ScriptSegment` — Dataclass: `segment_text` (voiceover text), `segment_type` (Literal["hook", "body", "cta"]), `target_duration` (seconds), `visual_search_queries` (2-3 concrete visual descriptions for SigLIP text-to-image matching), `visual_style_hint`, `segment_id` (UUID4 str, stable identity assigned at construction — used as key in `ShotPlan.shots_by_segment`; see [ADR-010](adr/010-shot-list-vision-judge-alignment.md)), **`requires_character` (bool, default False — set by the LLM when the segment naturally features a person; the asset selector applies the character filter only on segments where this is True; see [ADR-012](adr/012-character-consistency.md))**.
  - `PlatformSpecs` — Dataclass: `width`, `height`, `max_duration`, `safe_zone_pct`. Factory `for_platform()` with presets for meta/tiktok/youtube_shorts.
  - `StyleConfig` — Dataclass: `consistency` (0.0–1.0 weight), `anchor_mode`, `reference_path`, `tags` (list[str], default empty — passed through from CreativeBrief for optional tag-based pre-filtering in AssetSelector). Carries style parameters from the brief for downstream asset selection without coupling to `CreativeBrief`.
  - `ProcessedBrief` — Output dataclass: `full_script`, `segments` (list[ScriptSegment]), `platform_specs`, `style_config`, `processing_cost` (float, USD from LLM token usage). `estimated_duration` is a computed `@property` (sum of segment durations).
- **Validation:** `_parse_response()` validates LLM output: segment_type must be hook/body/cta, visual_search_queries must be non-empty (warns outside 2-3 range), warns on missing visual_style_hint, warns if segment durations drift >10% from target.
- **Notes:**
  - `visual_search_queries` are concrete visual descriptions (e.g. "close-up of hands typing on laptop") designed for SigLIP text-to-image matching — `AssetSelector` encodes them via `EmbeddingService.embed_text()` and searches `AssetDatabase` via `search_by_content`.
  - `PlatformSpecs` will become the authoritative source for resolution in a future orchestrator refactor; `RenderBrief.resolution` exists independently for now.
- **Dual prompt system:** `BriefProcessor` selects between two system prompts based on `brief.tts_model`:
  - `prompts/brief_processor.md` — Base prompt for V2 models. Produces clean text without audio tags.
  - `prompts/brief_processor_v3.md` — V3 prompt with audio tags reference (emotions, delivery, non-verbal, sound FX, narrative style), punctuation tricks (`...`, `—`, `-`), and a `{voice_style_guidance}` placeholder. At runtime, `BriefProcessor.process()` replaces the placeholder with the matching `VOICE_STYLE_GUIDANCE` entry based on `brief.voice_style`. Unknown styles fall back to "auto". If the V3 prompt file is missing, falls back to the base prompt with a warning.
- **Character consistency in prompts:** Both prompts include a `## Character Consistency` section instructing the LLM to set `requires_character: true` per segment when the visuals naturally feature a person (talking head, lifestyle scene), and `false` for impersonal segments (app screen, product close-up, text overlay, flat-lay). When unsure, prefer `false` (the asset selector falls back gracefully).
- **Verbatim mode** (`CreativeBrief.verbatim=True`): preserves the user's spoken words exactly. The LLM is prompted via `prompts/brief_processor_verbatim.md` to insert V3 audio tags and derive `visual_search_queries` for each segment, but not to rewrite the words. A post-hoc `_verify_verbatim` guardrail strips bracketed tags, normalizes whitespace and case, and raises `VerbatimDriftError` on any word or punctuation change. `verbatim=False` is the default and leaves the existing path unchanged. Design: [`superpowers/specs/2026-04-20-verbatim-brief-mode-design.md`](superpowers/specs/2026-04-20-verbatim-brief-mode-design.md).
- **Script-aware assembly (optional, pre-TTS).** When enabled via
  `CreativeBrief.script_aware_rewrite`, `PipelineRunner.run_script_aware_rewrite`
  runs a coverage check on a pre-TTS retrieval pass; segments with
  `max(per_asset_content_scores) < settings.script_aware_content_threshold`
  are rewritten once via `ScriptAwareRewriter` using the top-K captions of
  the near-miss candidates. Orthogonal to `PipelineTier`. See ADR-014.
- **Dependencies:** LLMProvider (from `src/pipeline/llm_provider`).

### pipeline/asset_selector

- **Path:** `src/pipeline/asset_selector.py`
- **Status:** Implemented
- **Purpose:** Select video clips from the asset database to match script segments, using content similarity, style consistency, duration fitting, and variety penalties.
- **Key classes:**
  - `AssetSelector` — Main class. `select(segments, style_config, database, embedding_service, shot_plan=None, character_id=None)` returns a `SelectionResult` with matched clips per segment. Constructor accepts tunable hyperparameters: `candidates_per_query` (default 10), `content_style_budget` (default 0.8), `duration_weight` (default 0.1), `variety_weight` (default 0.1), `max_asset_duration` (default 5.0 — excludes clips longer than this from candidates). Weights must sum to 1.0.
  - `_fetch_candidates(query_embeddings, database, limit, tags, character_id)` — Helper that fetches candidate assets via `search_by_content`. Passes `max_duration` filter when `max_asset_duration > 0`. When `tags` is non-empty, passes `filters={"tags": tags, "max_duration": ...}` (OR semantics via PostgreSQL `&&`). When `character_id` is provided, the DB JOINs `asset_characters` and restricts to clips linked to that character (confidence ≥ 0.4). Returns `tuple[dict, bool]` — the second value is `character_fallback_used`. Implements two soft fallbacks (in order): **(1) Character fallback** — if `character_id` was set and the result is < `MIN_CHARACTER_CANDIDATES` (3) OR the top content-similarity score < `MIN_CHARACTER_TOP_SCORE` (0.15), drops the character filter, re-queries, logs a WARNING, and sets `character_fallback_used=True`. **(2) Tag fallback** — if fewer than `MIN_TAG_CANDIDATES` (10) unique assets remain with tag filter, retries without tag filter. Both fallbacks ensure the pipeline never fails due to a too-restrictive filter.
  - `SegmentAssets` — Dataclass: `segment`, `assets` (ordered list), `total_duration`, `needs_trimming`, `avg_content_score`, `avg_style_score`, `per_asset_content_scores`, `per_asset_style_scores`, plus various Phase-2 fields (`shots`, `rewritten_segments`, `original_narration`, `needs_review`) and **`fallback_used` (bool, default False — set True when the character filter was dropped to generic for any shot in this segment; surfaced in Step 3 UI as a warning indicator)**.
  - `SelectionResult` — Dataclass: `segment_assets`, `style_anchor_asset_id`, `style_coherence_score`, `anchor_mode`, `reference_path`.
- **Scoring formula:** Content and style share a budget (default 0.8), split by `style_config.consistency`. Duration fit (0.1) and variety penalty (0.1, -0.7 penalty for reused assets). Composite = weighted sum, always sums to 1.0. Content score uses max-keyframe similarity when available (via `_score_candidate()` calling `get_keyframes_for_assets()`), falls back to aggregate for assets without keyframes.
- **Tag filtering:** Optional pre-filter via `style_config.tags`. When tags are provided, `_fetch_candidates()` searches with tag filter first. If fewer than `MIN_TAG_CANDIDATES` (10) unique candidates are found, falls back to unfiltered search. Tags are OR-matched (asset matches if it has **any** of the provided tags). No tags = no filter (backward compatible).
- **Character filtering:** When `brief.character_consistency=True` and `brief.character_id` is set, the runner threads `character_id` into `AssetSelector.select()`. Per-segment / per-shot dispatch applies the filter only on segments where `seg.requires_character=True` (set by the LLM); generic segments query unfiltered. Threshold-gated fallback (above) ensures the pipeline produces good visuals even when the chosen character has no on-topic clips. See [ADR-012](adr/012-character-consistency.md).
- **Hybrid caption retrieval** (ADR-013): when `enable_caption_retrieval=True` and asset captions are populated, `_fetch_candidates` runs a second search via `database.search_by_caption_text` in addition to the visual SigLIP search, then fuses the two ranked lists via `reciprocal_rank_fusion(k=60)`. Visual-only fallback on exception or kill-switch. Zero behavior change when captions are NULL across the library (caption search returns empty, RRF reduces to visual ranking). Character-filtered queries skip caption search (deliberate scope limit).
- **Anchor modes:**
  - `first_clip` — Hook segment selected first (content-only). Top asset's style embedding becomes the anchor for all remaining segments. Falls back to first segment if no hook type. Logs warning if hook asset lacks style embedding.
  - `reference_clip` — Style anchor computed from an external reference video via `EmbeddingService.compute_style_vector()`. Validates path exists.
  - `average` — Two-pass: content-only first pass (with `style_consistency=0.0`) to pick top candidates, compute mean style vector, then re-rank cached candidates (no DB re-fetch) with full composite score.
- **Duration filling:** Greedy — picks top-scored candidate, adds to segment until `total_duration >= target_duration`. Sets `needs_trimming=True` if overfilled.
- **Style coherence:** Mean pairwise cosine similarity of all selected assets' style embeddings, clamped to [0.0, 1.0].
- **`preview(result)`:** Human-readable summary with per-asset scores, coherence label (excellent/good/mixed/inconsistent), reuse warnings, mode-specific anchor display.
- **Dependencies:** numpy (vector math). Uses existing `AssetDatabase`, `EmbeddingService`, `ScriptSegment`, `StyleConfig`.

### pipeline/shot_planner (ALIGNED tier)

- **Path:** `src/pipeline/shot_planner.py`
- **Status:** Implemented; active only when `pipeline_tier=PipelineTier.ALIGNED`. Enable via Step 1 "Quality Tier → Aligned" radio or `PIPELINE_TIER=aligned`.
- **Purpose:** LLM-driven decomposition of each `ScriptSegment` into fine-grained "shots" (~1.5 s units) aligned to voiceover word timestamps. Runs between TTS and asset selection when enabled. See [ADR-010](adr/010-shot-list-vision-judge-alignment.md).
- **Key classes:**
  - `ShotPlanner` — Main class. `plan_brief(processed, voiceover_result)` sends each segment's word timestamps to Gemini (default `gemini-2.5-flash`, `temperature=0.0`) and returns a `ShotPlan`. Uses shared `gemini_retry.call_with_retry` (5 attempts, 2/4/8/16/32s). Per-segment entry point is `plan_segment`.
  - `Shot` — Dataclass: `shot_id` (UUID4), `segment_id` (str, FK to `ScriptSegment.segment_id`), `motion_aware_query` (visual description tuned to the action beat), `anchor_ts` (float seconds — scoring timestamp within the selected clip), `start_ms` / `end_ms` (approximate narration window for this shot).
  - `ShotPlan` — Dataclass: `shots_by_segment` (dict[segment_id → list[Shot]]). Keyed by stable `segment_id`, not list position.
- **Pipeline position (when enabled):** BriefProcessor → TTS → **ShotPlanner** → AssetSelector (per-shot path) → Rendering.
- **Cost telemetry:** accumulated into `PipelineRunner.total_shot_planner_cost_usd`; reported in eval harness `report.json` under `cost_breakdown.shot_planner_usd`.
- **Config:** `settings.pipeline_tier` (`PipelineTier.FAST` | `PipelineTier.ALIGNED`, default `FAST`).

### pipeline/vision_judge (ALIGNED tier)

- **Path:** `src/pipeline/vision_judge.py`
- **Status:** Implemented; active only when `pipeline_tier=PipelineTier.ALIGNED`.
- **Purpose:** Gemini vision-LLM reranker that inspects actual keyframe JPEGs to rerank top-K SigLIP candidates per shot. Replaces raw SigLIP top-1 with the candidate whose keyframe best matches the shot's `motion_aware_query`. See [ADR-010](adr/010-shot-list-vision-judge-alignment.md).
- **Key classes:**
  - `VisionJudge` — Main class. `rank(narration_excerpt, visual_queries, candidates)` extracts keyframes via `KeyframeCache`, sends them to Gemini vision with the narration excerpt + visual queries, and returns `JudgeVerdict` scores. `score_single(asset, visual_queries, narration_excerpt, database)` re-scores one asset after UI clip replacement (Phase 2c). Model comes from `settings.vision_judge_model` (default `gemini-3-flash-preview`); `temperature=0.0` for determinism. Accepts both `{"verdicts": [...]}` and bare-list Gemini responses.
- **Error handling:** Shared retry via `gemini_retry.call_with_retry` (5 attempts, 2/4/8/16/32 s). `settings.vision_judge_on_error` controls whether a persistent failure falls back to SigLIP top-1 (default) or raises.
- **Cost telemetry:** `total_cost_usd` attribute accumulates per-call cost; reported in eval harness `report.json` under `cost_breakdown.vision_judge_usd`.
- **Config:** `settings.pipeline_tier` (`PipelineTier.FAST` | `PipelineTier.ALIGNED`, default `FAST`), `settings.vision_judge_model` (str, default `"gemini-3-flash-preview"`), `settings.vision_judge_top_k` (int, default 5 — candidates sent to judge), `settings.vision_judge_on_error` (str: `"fallback"` | `"raise"`, default `"fallback"`), `settings.judge_review_threshold` (float, default 0.65 — badge color threshold in UI).

### pipeline/keyframe_cache

- **Path:** `src/pipeline/keyframe_cache.py`
- **Status:** Implemented
- **Purpose:** On-demand ffmpeg extraction of JPEG keyframes at `Shot.anchor_ts` timestamps, with persistent caching. Shared across VisionJudge calls to avoid redundant ffmpeg invocations when multiple shots reference the same asset.
- **Cache key:** includes `st_mtime_ns` of the source video — re-ingesting a file with the same asset id invalidates stale cached frames (I5).
- **Key classes:**
  - `KeyframeCache` — Main class. `get(asset_path, timestamp_s)` returns a local JPEG path, extracting via ffmpeg on cache miss.

### pipeline/asset_selector — aligned path

When `settings.pipeline_tier == PipelineTier.ALIGNED`, `AssetSelector.select()` routes to `_select_all_shot_plan` instead of the baseline segment loop:

- **`_select_all_shot_plan(shot_plan, segments, ...)`** — iterates shots rather than segments.
- **`_prepare_shot_data(shots, ...)`** — Phase A bulk I/O: batch-embeds all shot queries in one forward pass via `EmbeddingService.embed_texts()`, fetches DB candidates per shot, then parallel keyframe JPEG extraction (`ThreadPoolExecutor`, 8 workers) and parallel vision judge calls (`ThreadPoolExecutor`, 5 workers). The old `_select_for_shot()` method is deleted; all I/O now happens here.
- **`_select_for_shot_plan(segment, shots, ...)`** — Phase B sequential picking: consumes pre-fetched scored data from `_prepare_shot_data()`. For each shot, picks one or more clips (multi-clip fill) until duration is covered; results are stored in `_ShotClipResult` dataclass instances. Fill threshold is `MIN_FILL_DURATION` (0.3 s), max `MAX_FILL_CLIPS` (8). Vision judge runs on the primary clip only; fill clips get empty alternatives. When the candidate pool is exhausted but a gap remains, a **gap re-query** extracts a proportional word-slice of `shot.narration_excerpt`, embeds it, and fetches a fresh candidate set to continue filling.
- **`suppress_intra_shot_transitions()`** (`transition_utils.py`) — called after Phase B. Sets transitions between fill clips of the same shot to `TransitionType.NONE` (hard cut) using `(seg_pos, shot.index)` as stable identity across serialization, preventing visual jarring between fill clips.
- **`EmbeddingService.embed_texts(texts)`** — single SigLIP forward pass for a list of texts; used by `_prepare_shot_data()` to batch all shot queries at once.
- **`ShotPlanner.plan_brief_parallel()`** — concurrent segment planning via `ThreadPoolExecutor` (capped at 10 workers, one per segment). Thread-safe cost tracking via `_cost_lock`. `_judge_fallback_count` protected by `_judge_fallback_lock`.
- `SegmentAssets.shots` and `alternatives[]` are populated in this path; `replace_clip_in_selection` uses existing `clip_trim_specs[clip_index].duration_sec` (not `shot.duration`) for fill clip replacements.
- Style anchor modes (`first_clip`, `reference_clip`) are honored identically to the baseline path.
- **Duration diagnostic logging:** Five structured log points in `stage1.py`, `stage2.py`, and `composer.py` record duration at key pipeline stages to help diagnose frozen-frame and duration-loss issues.
- **`-shortest` flag removal:** The `-shortest` ffmpeg flag was removed from `audio_mixer.py:mix_transition_audio()` and `composer.py:mix_audio()`. Previously this flag silently truncated the longer stream; the tpad freeze-frame path (see [ADR-003](adr/003-transition-overlap-compensation.md)) is the correct mechanism for audio/video length reconciliation.
- **Tuning flags:** `settings.retrieval_top_k` (int, default 10 — candidates per shot query).

### cli

- **Path:** `src/cli.py`
- **Status:** Implemented
- **Purpose:** Command-line interface for running the pipeline and verifying the ffmpeg setup.
- **Commands:**
  - `render` — Validates inputs (clips, style, transition, resolution, transition audio, background music), builds a `RenderBrief`, runs `Stage1Pipeline.render()`, prints summary (duration, cost, render time). Supports `--transition-audio` (one or more SFX files), `--keep-clip-audio` (preserve and crossfade original clip audio), and `--background-music PATH` (or `random`) with `--music-volume`, `--music-no-duck`, `--music-no-loop`, `--music-fade`, `--music-trim-start`, `--music-trim-end`.
  - `generate` — Builds a `CreativeBrief` from CLI args. Accepts either `--brief` (single text, LLM splits into hook/body/cta) or `--hook`/`--body`/`--cta` (structured). Optional: `--direction`, `--platform`, `--style-consistency`, `--anchor-mode`, `--transition`, `--duration`, `--caption-style`, `--voice-id`, `--output`, `--tags` (comma-separated tag filter, e.g. `fashion,beauty`), `--max-asset-duration` (default 5.0 — exclude clips longer than this from selection), `--background-music` (PATH or `random`), `--music-volume`, `--music-no-duck`, `--music-no-loop`, `--music-fade`. Runs `Stage2Pipeline.render()`, prints summary with segment breakdown, style coherence, costs, and asset traceability.
  - `assets stats` — Shows asset library statistics: source video count, scene clip count, avg scenes per source, storage usage, top tags with counts. Uses `AssetIngestor.get_storage_stats()` and new `AssetDatabase.count_source_videos()` / `list_tags_with_counts()` methods. Handles fresh installs (no assets directory) gracefully.
  - `assets ingest file <path>` — Ingest a single video file with scene detection. Options: `--scene-type`, `--tags`, `--threshold`, `--max-scene-duration` (default 5.0), `--source`, `--verbose`. Auto-runs `database.migrate()`. Prints summary with source_video_id, scene count, asset IDs. Dedup by file hash (skips already-ingested).
  - `assets ingest directory <path>` — Batch ingest all video files in a directory. Options: `--recursive`, `--max-scene-duration`, plus same as `file`. Uses tqdm progress bar. Prints ingested/skipped summary.
  - `assets ingest precut <path>` — Ingest pre-cut clips; clips exceeding `--max-scene-duration` (default 5.0) are sub-split into equal chunks. Options: `--tags`, `--source`, `--max-scene-duration`, `--verbose`.
  - `assets ingest reingest <uuid>` — Re-ingest a source video with a new scene detection threshold (`--threshold`). Deletes old scenes, re-runs detection and embedding.
  - `assets generations` — List tracked video generations. Options: `--status` (draft/approved/rejected), `--platform`, `--limit`. Table output: ID, status, platform, duration, coherence, cost, created.
  - `test-ffmpeg` — Checks ffmpeg, ffprobe, and libass availability with platform-specific install hints (macOS and Linux).
- **Entry points:** `python -m src.cli <command>` or `python -m src <command>`.
- **Helpers:** `parse_resolution()`, `resolve_style()`, `resolve_transition()` — validate and map CLI args to domain types.

### ui

- **Path:** `src/ui/`
- **Status:** Implemented (Streamlit)
- **Purpose:** Web interface for the full pipeline with human-in-the-loop review between stages. Runs via `make ui` (Streamlit on `localhost:8501`).
- **Authentication:** Google OAuth SSO via Streamlit's built-in `st.login("google")`. Access is restricted to `@dealpump.co` domain — non-domain users are logged out immediately. Requires `authlib` and Streamlit secrets (`.streamlit/secrets.toml`) with Google OAuth client credentials.
- **Architecture:** The UI does NOT import `Stage2Pipeline`. Instead, `PipelineRunner` orchestrates the same building blocks (BriefProcessor, AssetSelector, Stage1Pipeline, AssetIngestor) with human checkpoints between each step. Session state holds intermediate results.
- **Files:**
  - `app.py` — Streamlit entry point: Google SSO gate (`_require_auth`), page config, sidebar settings (platform, caption style, voice with description caption and audio preview, TTS model, voice style, duration, style consistency, anchor mode, tags), page routing via radio selector. Default transition moved to Step 1 form; per-transition overrides in Step 3 (see [ADR-004](adr/004-per-transition-selection.md)). Quality Tier selector moved from sidebar to Step 1 main area (horizontal radio).
  - `pipeline_runner.py` — Thin orchestration layer wrapping all pipeline components. Exposes per-step methods (`process_brief`, `generate_voiceover`, `select_assets`, `prepare_and_render`, `reburn_captions`, `remux_music`, `delete_intermediate`) and asset library operations (`search_assets`, `search_assets_with_scores`, `list_assets`, `ingest_file`, etc.). `recompute_segment_budgets(segments, vo_durations)` — module-level helper that sets each segment's `target_duration` to its actual VO duration and returns overshoot warnings (>10% threshold). `build_tracking_record()` assembles a `GeneratedVideoRecord` from brief/selection/render result for the `generated_videos` table. Re-exports pipeline types (`CreativeBrief`, `ScriptSegment`, `StyleConfig`, `GeneratedVideoRecord`) so views never import pipeline internals. Auto-generates unique output paths (`output/ad_{timestamp}.mp4`). Calls `cleanup_stale_intermediates()` before each render. `run_aligned_selection()` and `_attempt_aligned_selection()` accept an optional `progress_callback: Callable[[str, str|None], None]` for live status updates.
  - `state.py` — Session state helpers: `init_state()` (set defaults), `reset_to_step()` (clear downstream state for "Start New"). Tracks `intermediate_id`, `_editing_captions`, and `_editing_music` in session state, cleared on step reset.
  - `views/generate.py` — **Generate Ad** page: 4-step wizard with read-only navigation between steps.
    - Step 1 (Brief Input): structured (hook/body/CTA) or free-form mode + creative direction. Default transition selector with animated GIF preview and "Browse all transitions" grid (58 transitions with GIF thumbnails, see [ADR-004](adr/004-per-transition-selection.md)). Background music controls: track selection (None/Random/specific MP3 from `assets/music/`), volume slider, ducking checkbox, loop checkbox, fade slider, trim range slider (select start/end portion of a track with formatted timestamps), and audio preview (see [ADR-006](adr/006-background-music.md)). **"Customize captions" expander:** per-field overrides for the selected preset — font size, position, text color, outline color/width, word animation toggle, highlight color, and an opaque box (border_style=3) toggle with back-color picker. Values are persisted in `st.session_state["_form"]`. `_resolve_caption_style()` compares each stored override against the selected preset's defaults; returns a `CaptionStyle` object only when at least one field differs, otherwise returns the preset key string.
    - Step 1 also hosts the **Quality Tier** toggle (Fast / Aligned) as a horizontal radio at the top, with inline cost estimate for Aligned mode. **Character consistency widgets:** "Keep consistent character across the ad" checkbox + character picker dropdown (sorted by clip count, format `<name> — <N> clips`) + low-clip warning banner when selected character has < 10 clips. Persisted as `selected_character_id` and `character_consistency` in session state, threaded into `CreativeBrief.character_id` / `character_consistency`. See [ADR-012](adr/012-character-consistency.md).
    - Step 2 (Review Segments): editable voiceover text, search queries, durations per segment. On "Select Assets": generates voiceover first, maps word timestamps to segments via `recompute_segment_budgets()` for real VO-driven durations (see [ADR-005](adr/005-voiceover-driven-duration.md)), then selects assets using those durations. Overshoot warnings (>10%) are stored in `_budget_warnings` for display on Step 4. When aligned mode is active, asset selection shows live progress via `st.status` with stage-level updates (Planning shots → Selecting assets → Complete). **Per-segment Character/Generic badge** in the expander header (`👤 Character` / `🎬 Generic`) reflecting `seg.requires_character`; toggle to override (disabled when consistency is off in Step 1).
    - Step 3 (Review Assets): per-segment clip tables with content/style scores, style coherence indicator, asset reuse warning, per-transition selectors with GIF previews between scenes (see [ADR-004](adr/004-per-transition-selection.md)), re-selection controls (adjust consistency/tags). Caption tooltips explain each score: **Content Score** = how well the clip matches the search query, **Style Score** = visual similarity to the style anchor, **Style Coherence** = overall visual consistency across all selected clips. All are tech scores from 0 to 1. **Character labels:** when a character is selected and the segment requires character, header shows `· 👤 <Name>`; when the character filter fell back to generic for this segment, header shows `· ⚠ Fallback (no suitable character clip)` with an explanatory caption.
    - Step 4 (Results): video player, freeze-frame overshoot warnings (yellow callouts when VO exceeded target by >10%), segment breakdown with avg content/style score tooltips, download button, approve/reject/edit captions/edit music/start new. **Edit Captions** button (enabled when an intermediate exists) opens the caption customization form (shared with Step 1 via `_render_caption_form()` with `key_prefix="reedit_"`); "Apply New Captions" calls `PipelineRunner.reburn_captions()` to re-burn with the new style without regenerating the full pipeline. **Edit Music** button opens a music form with full parity to Step 1 (track selection, volume, duck, loop, fade); "Apply New Music" / "Remove Music" calls `PipelineRunner.remux_music()` to re-mux audio without re-rendering visuals (see [ADR-011](adr/011-music-re-editing.md)). Edit Captions and Edit Music are mutually exclusive (opening one closes the other). Each render is tracked in `generated_videos` table (draft on render, approved/rejected on button click). Intermediates are cleaned up on Approve, Reject, and Start New.
    - **Navigation:** Completed steps are clickable buttons. Clicking just switches the view — no state clearing. State only changes on action buttons (Process Brief, Select Assets, Render, Start New).
    - **Form persistence:** Widget values are saved to `_form` / `_form_segments` dicts before switching steps, surviving Streamlit's widget key cleanup.
    - **Video cleanup:** Rendered videos are auto-deleted on Reject, Start New, re-render, or re-process. Only "Approve" keeps the file.
  - `views/library.py` — **Asset Library** page:
    - Scene Clips tab: semantic search + tag filter, paginated browse, per-clip expander with metadata. Search results include inline video previews via `st.video()`. **Character row per clip:** shows the linked character (or "— unassigned —"), inline `st.selectbox` to switch/unassign, and "+ Create new character from this clip" action (creates with `source_type=real`, links at confidence 1.0). See [ADR-012](adr/012-character-consistency.md).
    - Source Videos tab: list with expand-to-scenes, re-ingest with threshold slider.
    - **Characters tab (NEW):** grid of detected characters (3-column cards sorted by clip count). Each card shows source-type emoji (👤 real / 🤖 ai_avatar / ❓ unknown), name, clip count. Click "Inspect" → detail view with editable name, source-type radio, list of linked clips with confidence, face-sample count, two-click delete confirmation, and "Merge into …" dropdown (calls `database.merge_characters` — atomic transfer of links + samples + centroid recalc + source delete).
    - Upload section: single video, directory path, or multi-file pre-cut clips. Temp files cleaned up after ingest.
    - Storage stats: originals/scenes/total size in GB.
  - `views/search.py` — **Asset Search** page: dedicated embedding quality inspection tool. Text query input, result count slider (10/20/30/50), optional tags filter. Results displayed as video player + color-coded similarity score (green ≥0.7, orange ≥0.4, red <0.4) + metadata (filename, duration, resolution, tags). Uses `search_by_content_with_scores()` for score-returning search. Cached results in session state to avoid re-execution on reruns.
- **Key constants:**
  - `VOICE_OPTIONS` — voice name-to-ID mapping loaded from `src/ui/static/voices.json` at import time. Display names include a gender marker suffix (`· W` for female, `· M` for male, `· N` for neutral). Default selection is Sarah (W). `get_voice_meta(name)` returns description and preview URL for the selected voice.
  - `VOICE_STYLE_OPTIONS` — display name-to-slug mapping for 10 voice style presets (Auto/Energetic/Calm/Urgent/Playful/Cinematic/Warm/Mysterious/Professional/Raw). Only effective when TTS model is `eleven_v3`; selectbox is disabled in sidebar for V2 models.
- **DB methods added:** `AssetDatabase.list_assets(page, page_size)` and `AssetDatabase.list_source_videos()` for paginated UI listing. `AssetDatabase.search_by_content_with_scores()` returns `list[tuple[AssetRecord, float]]` with cosine similarity scores for embedding quality inspection.

## Data Flow

### Stage 2 (full pipeline — `generate` command)
```mermaid
flowchart LR
    Brief["CreativeBrief"] --> BP["BriefProcessor\n(LLM)"]
    BP --> PB["ProcessedBrief\n(segments + queries)"]
    PB --> TTS["VoiceoverGenerator\n(TTS)"]
    TTS --> SP["ShotPlanner\n(LLM — if pipeline_tier=ALIGNED)"]
    SP --> AS["AssetSelector\n(per-shot retrieval\n+ VisionJudge rerank)"]
    PB --> AS2["AssetSelector\n(baseline — if pipeline_tier=FAST)"]
    AS --> SR["SelectionResult\n(clips per shot/segment)"]
    AS2 --> SR
    SR --> Trim["_prepare_clips\n(trim to fit)"]
    Trim --> S1["Stage1Pipeline"]
    S1 --> Result["Stage2RenderResult\n(video + costs + traceability)"]
```

**Aligned path** (when `pipeline_tier=ALIGNED`): BriefProcessor → TTS → ShotPlanner → AssetSelector (per-shot SigLIP retrieval + optional VisionJudge rerank) → Rendering. Adds 60–90 s wall clock per ad. See [ADR-010](adr/010-shot-list-vision-judge-alignment.md).

**Feature flags:** `pipeline_tier` (`PipelineTier.FAST` | `PipelineTier.ALIGNED`, default `FAST`) — quality tier selected via Streamlit sidebar radio. Aligned enables shot planning and vision-based reranking for higher quality at ~60–90 s extra latency per ad. Additional settings: `vision_judge_top_k` (int, candidates sent to judge), `vision_judge_on_error` (`"fallback"` | `"raise"`), `retrieval_top_k` (int, SigLIP candidates per shot). Default tier is `FAST` — production pipeline unchanged until switched to `ALIGNED`. Note: `ENABLE_SHOT_PLANNER` and `ENABLE_VISION_JUDGE` env vars are retired — use `PIPELINE_TIER=aligned` instead.

### Phase 2c — UI badges + judge re-score on replacement

**New config fields:**
- `Settings.judge_review_threshold: float = 0.65` — threshold below which the `⚠️` needs-review badge fires on a clip card. Env var: `JUDGE_REVIEW_THRESHOLD`.
- `Settings.rewrite_soft_threshold: float | None = None` — when set, segments with best judge score below this value trigger a narration rewrite after hard-failure retries are exhausted. Disabled by default.

**New `SegmentAssets` field:**
- `rewritten_segments: set[int] | None = None` — set of segment indices whose narration was rewritten by Phase 2d. `None` (default) suppresses the badge entirely. When populated, `render_segment_clips` renders a `🔄 Rewritten` badge in the segment header.

**`_judge_score_badge` helper (`src/ui/views/step3_helpers.py`):**
- Pure function `(score: float | None, threshold: float = 0.65) → (label: str, color: str)`.
- Color tiers: `green` (≥ 0.85), `orange` (≥ threshold, < 0.85), `red` (< threshold), `gray` (no score).
- Unit-testable without Streamlit.

**`render_clip_card` extension:**
- New keyword params: `shot`, `judge_score`, `judge_review_threshold` (all default to values that reproduce pre-2c behavior when omitted).
- Renders `🎬 Shot: "..."` narration excerpt (first 60 chars) when `shot` is set.
- Renders `:color[score]` judge badge in the scores caption line.
- Renders `⚠️` warning caption when `judge_score < judge_review_threshold` (never fires when `judge_score` is `None`).

**`VisionJudge.score_single` (`src/pipeline/vision_judge.py`):**
- Wraps `rank()` for a single-asset evaluation.
- Reuses `JUDGE_SYSTEM_PROMPT` verbatim (no separate prompt).
- Returns `float` (raw score / 100.0); returns `0.0` on empty rank result.
- Raises on transport errors — caller (`replace_clip_in_selection`) catches and logs.

**`replace_clip_in_selection` re-score branch (`src/ui/pipeline_runner.py`):**
- Fires when: `tier == ALIGNED` AND `_vision_judge is not None` AND `sa.shots[clip_index] is not None`.
- Calls `score_single`; updates `sa.per_asset_judge_scores[clip_index]`.
- On error: logs at ERROR, old score preserved, replacement still proceeds.
- Fast tier path: unchanged, no latency added.

### Phase 2d — narration rewrite loop (PipelineTier.ALIGNED only)

- `ZeroClipsError` (src/pipeline/asset_selector.py): typed ValueError subclass raised from
  `_select_for_shot_plan` when the shot-planner path cannot pick any clip for a segment.
  Carries `.segment_id` and `.segment_text`.
- `NarrationRewriter` (src/pipeline/narration_rewriter.py): LLM wrapper that reads
  `prompts/narration_rewriter.md` and rewrites a failing narration line to match what the
  library can show. Rejects rewrites longer than 120% of the original word count.
- `PipelineRunner._attempt_aligned_selection`: orchestration loop wrapping
  `plan_shots` + `select_assets`. Catches `ZeroClipsError`, rewrites via `NarrationRewriter`,
  regenerates TTS via `VoiceoverGenerator.regenerate_full_script`, retries.
  `MAX_REWRITE_ATTEMPTS = 2` per run. Hook/CTA segments never rewritten.
- `PipelineRunner.run_aligned_selection`: unified entry point; delegates to
  `_attempt_aligned_selection` for ALIGNED tier, bypass for FAST tier.
- On exhaustion (max rewrites or rewriter returns None), falls back to the non-shot-plan
  path and sets `SegmentAssets.needs_review = True` on the affected segment.
- New `SegmentAssets` fields: `original_narration: str | None` (set on any rewritten segment),
  `needs_review: bool` (set on exhaustion).
- Cost telemetry: `self.total_rewrite_cost_usd` logged at INFO on run completion and reported in eval harness `report.json` under `cost_breakdown.narration_rewriter_usd`. `LLMOverloadedError` propagates so the caller can retry; other errors log with `exc_info` and return `None` (graceful degradation to the needs-review fallback).
- `settings.rewrite_soft_threshold` (float | None, default `None`): when set, successful selections whose best judge score is below this value ALSO trigger a rewrite attempt (soft-failure gate). Disabled by default; enable per-deployment if library quality varies.

#### Library dependency (important)

ALIGNED-tier output quality is dominated by whether the asset library contains clips for the narration concepts. A brief whose library was curated for it scores ~20 pts higher on Layer 2 than a brief run against a generic library (measured 2026-04-15: Amazon UGC L2=82.0 vs Findies TryOn L2=63.7 on the same pipeline). Library expansion is the first lever for new briefs — not shot-planner prompt tuning. See `reports/findies-tryon-2026-04-15/report.md`.

### Streamlit UI (multi-step wizard)
```mermaid
flowchart LR
    S1["Step 1: Brief Input"] -->|Process Brief| S2["Step 2: Review Segments"]
    S2 -->|Select Assets| S3["Step 3: Review Assets"]
    S3 -->|Render Video| S4["Step 4: Results"]
    S4 -->|Start New| S1
    S4 -->|Reject| S3
    S4 -->|Edit Captions| S4
    S4 -->|Edit Music| S4
    S1 <-.->|browse| S2
    S2 <-.->|browse| S3
    S3 <-.->|browse| S4
```
Navigation between steps is read-only browsing (dotted arrows). State only changes on action buttons (solid arrows). "Edit Captions" and "Edit Music" are self-loops on Step 4 — re-burn captions or re-mux music via the intermediate without leaving the step.

### Stage 1 (render engine — `render` command)
```mermaid
flowchart LR
    Input["RenderBrief\n(clips + script)"] --> Compose["VideoComposer"]
    Compose --> VO["VoiceoverGenerator"]
    VO --> Cap["CaptionGenerator"]
    Cap --> Mix["Audio Mix"]
    Mix --> Save["Save Intermediate\n(pre-caption video\n+ pre-audio video\n+ voiceover audio)"]
    Save --> Burn["Burn Subtitles"]
    Burn --> Output["RenderResult\n(final video)"]
```

### Caption Re-editing (fast path)
```mermaid
flowchart LR
    Inter["Intermediate\n(pre-caption video\n+ word timestamps)"] --> Cap2["CaptionGenerator\n(new style)"]
    Cap2 --> Burn2["Burn Subtitles"]
    Burn2 --> Output2["Updated video\n(same path)"]
```
Skips composition, TTS, and audio mixing. Uses `Stage1Pipeline.reburn_captions()` with the saved intermediate.

### Music Re-editing (fast path)
```mermaid
flowchart LR
    Inter3["Intermediate\n(pre-audio video\n+ voiceover audio)"] --> MusicMix["BackgroundMusicMixer\n(new settings)"]
    MusicMix --> MixAudio["Mix Audio\n(video + new audio)"]
    MixAudio --> Cap3["CaptionGenerator\n(current style)"]
    Cap3 --> Burn3["Burn Subtitles"]
    Burn3 --> Output3["Updated video\n(same path)"]
```
Skips composition and TTS. Uses `Stage1Pipeline.remux_music()` with the saved pre-audio video and voiceover. See [ADR-011](adr/011-music-re-editing.md).

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| python | ^3.11 | Runtime |
| ffmpeg-python | ^0.2.0 | Declared but not used at runtime (see ADR-001); may serve future convenience utilities |
| elevenlabs | ^1.0.0 | Voiceover generation API client |
| openai | ^1.0 | LLM API client for script generation (OpenAI provider) |
| google-genai | ^1.0 | LLM API client for script generation (Gemini provider, default) |
| google-api-python-client | >=2.100.0 | Google Drive v3 API client |
| google-auth-oauthlib | >=1.0.0 | OAuth2 authentication for Drive |
| pydantic | ^2.0.0 | Data validation and settings schema |
| pydantic-settings | ^2.0.0 | `.env` file and environment variable loading for `Settings` |
| python-dotenv | ^1.0.0 | `.env` file parsing (used by pydantic-settings) |
| torch | >=2.0.0 | GPU-accelerated tensor computation (SigLIP inference) |
| transformers | >=4.45.0 | SigLIP 2 model loading and inference |
| Pillow | >=10.0.0 | Image loading, HSV color space conversion |
| scikit-learn | >=1.3.0 | K-means clustering for dominant color extraction |
| numpy | >=1.24.0 | Numerical computation for embeddings |
| psycopg2-binary | >=2.9.0 | PostgreSQL database driver |
| pgvector | >=0.2.0 | pgvector Python client for vector similarity search |
| scenedetect | >=0.6.0 | Video scene detection (ContentDetector) for automatic scene splitting |
| tqdm | >=4.60.0 | Progress bars for batch ingestion |
| streamlit | >=1.30.0 | Web UI framework |
| authlib | >=1.3.2 | OAuth/OpenID Connect library (required by Streamlit Google SSO) |
| pytest | ^8.0.0 | Test runner (dev) |
| ruff | ^0.4.0 | Linter and formatter (dev) |

External system dependencies:
- **ffmpeg** (and **ffprobe**) must be installed on the host. For subtitle burning, ffmpeg must be compiled with **libass** support. On macOS: `brew install homebrew-ffmpeg/ffmpeg/ffmpeg` (the default Homebrew formula lacks libass).
- **PostgreSQL** with the **pgvector** extension must be running for the asset database. On macOS: `brew install postgresql@16 pgvector`. The database URL is configured via `DATABASE_URL` env var.

## Deployment

### Docker Architecture

The application runs as three Docker services defined in `docker-compose.yml`:

| Service | Image | Purpose |
|---|---|---|
| `db` | `pgvector/pgvector:pg17` | PostgreSQL with pgvector extension |
| `ui` | Built from `Dockerfile` | Streamlit web UI (port 8501) |
| `cli` | Built from `Dockerfile` | One-off CLI commands (on-demand via `--profile cli`) |

### Auto-Migration

`docker-entrypoint.sh` runs database migrations automatically before any command. This handles:
- Creating the pgvector extension (done before `register_vector` to avoid the chicken-and-egg problem)
- Creating all tables (`source_videos`, `assets`, `generated_videos`)
- Adding columns for additive migrations (Drive columns)
- Creating indexes (IVFFlat indexes when enough rows exist)

### Quick Deploy

```bash
# 1. Clone and configure
cp .env.example .env
nano .env                    # Set API keys

# 2. Create required directories
mkdir -p assets/originals assets/scenes output .streamlit drive-creds
chmod 777 assets assets/originals assets/scenes output drive-creds

# 3. Build and start (migrations run automatically)
docker compose up -d --build

# 4. Access UI at http://<host>:8501
```

### Volume Mounts

| Host Path | Container Path | Purpose |
|---|---|---|
| `./assets/` | `/app/assets/` | Video assets (originals + scenes) |
| `./output/` | `/app/output/` | Generated videos |
| `./.streamlit/` | `/app/.streamlit/` | Streamlit auth secrets (read-only) |
| `./drive-creds/` | `/app/drive-creds/` | Google Drive OAuth credentials |
| `model_cache` (named) | `/app/.cache/huggingface/` | SigLIP model cache (persists across rebuilds) |
| `insightface_models` (named, recommended) | `/home/appuser/.insightface/` | InsightFace ArcFace ONNX cache (~280 MB; avoids re-download on container recreate) |

### CLI Commands via Docker

```bash
# Drive integration
make docker-drive-ls                       # List Drive videos
make docker-drive-ingest                   # Ingest from Drive folder

# Any CLI command
make docker-cli CMD="assets list"
make docker-cli CMD="assets stats"
make docker-cli CMD="drive ingest --file FILE_ID"

# Backfills (for assets ingested before a feature was wired)
docker compose exec ui python -m src.cli backfill-keyframes
docker compose exec ui python -m src.cli backfill-faces -v   # populates characters table

# Tests (builds with dev deps)
make docker-test

# Logs
docker compose logs -f ui
```

**Build-deps note:** the Dockerfile builder stage installs `build-essential gcc g++ cmake pkg-config` and pre-installs `numpy<2.0 + cython>=3.0` so `insightface 0.7.3` (which lacks PEP 517 metadata and ships compiled C++ extensions) can build. The slim runtime image only copies `.venv` from the builder, so the final image stays small.

### Streamlit Auth Setup

The UI uses Google OAuth for access control (restricted to `@dealpump.co` accounts). Requires `.streamlit/secrets.toml`:

```toml
[auth]
redirect_uri = "http://<domain-or-nip.io>:8501/oauth2callback"
cookie_secret = "<random-secret>"

[auth.google]
client_id = "<google-oauth-client-id>"
client_secret = "<google-oauth-client-secret>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

Note: Google OAuth requires a domain name (not a raw IP). Use `nip.io` for quick setup: `<ip-with-dashes>.nip.io` (e.g. `45-159-220-17.nip.io`).

### Google Drive Setup

1. Auth locally first (requires browser): `make drive-auth`
2. Copy `credentials.json` and `token.json` into `drive-creds/` on the server
3. Set `GOOGLE_DRIVE_CREDENTIALS_PATH=drive-creds/credentials.json` and `GOOGLE_DRIVE_TOKEN_PATH=drive-creds/token.json` in `.env`

## Key Files

| File | Description |
|---|---|
| `pyproject.toml` | Project metadata, dependencies, tool configuration (Poetry) |
| `Dockerfile` | Multi-stage build: Poetry deps → runtime with ffmpeg + libass |
| `docker-compose.yml` | Services: db (pgvector), ui (Streamlit), cli (on-demand) |
| `docker-entrypoint.sh` | Auto-runs DB migrations before any command |
| `Makefile` | Shortcuts for install, test, lint, ui, docker-*, drive-* |
| `src/config.py` | Application settings (env vars, `.env`) |
| `src/ffmpeg/composer.py` | VideoComposer -- clip normalization and concatenation |
| `src/ffmpeg/transitions.py` | TransitionType enum, TransitionEffect dataclass |
| `src/ffmpeg/audio_mixer.py` | AudioMixer — transition SFX and clip audio crossfade |
| `src/voiceover/elevenlabs_tts.py` | VoiceoverGenerator, dataclasses, timestamp helpers |
| `src/captions/ass_generator.py` | CaptionGenerator, CaptionStyle, ASS helpers |
| `src/assets/embeddings.py` | EmbeddingService — SigLIP 2 content + HSV style embeddings |
| `src/assets/database.py` | AssetDatabase — PostgreSQL + pgvector storage, CRUD, vector search |
| `src/assets/ingest.py` | AssetIngestor — scene detection, splitting, embedding, auto-tagging, storage |
| `src/assets/drive.py` | DriveConnector — Google Drive auth, listing, downloading |
| `src/cli.py` | CLI — render, generate, assets, drive commands |
| `src/__main__.py` | Enables `python -m src` entry point |
| `src/ui/app.py` | Streamlit entry point — sidebar, routing |
| `src/ui/pipeline_runner.py` | Thin UI orchestration layer wrapping pipeline components |
| `src/ui/state.py` | Session state helpers (init, reset) |
| `src/ui/views/generate.py` | Generate Ad page — 4-step wizard |
| `src/ui/views/library.py` | Asset Library page — browse, search, upload |
| `src/ui/views/search.py` | Asset Search page — embedding quality inspection with scored results |
| `src/pipeline/asset_selector.py` | AssetSelector, SegmentAssets, SelectionResult — clip selection via embedding similarity |
| `src/pipeline/llm_provider.py` | LLMProvider protocol, GeminiProvider, OpenAIProvider, create_llm_provider factory |
| `src/pipeline/brief_processor.py` | BriefProcessor, CreativeBrief, ProcessedBrief, ScriptSegment, PlatformSpecs, StyleConfig |
| `src/pipeline/stage1.py` | Stage1Pipeline, RenderBrief, RenderResult |
| `src/pipeline/stage2.py` | Stage2Pipeline, Stage2RenderResult, SegmentBreakdown, SelectedAssetInfo |
| `tests/test_composer.py` | Tests for VideoComposer (unit + integration) |
| `tests/test_composer_audio.py` | Tests for mix_audio and burn_subtitles |
| `tests/test_transitions.py` | Tests for transition effects (unit + integration) |
| `tests/test_voiceover.py` | Tests for VoiceoverGenerator (unit + mocked API) |
| `tests/test_captions.py` | Tests for CaptionGenerator (unit + integration) |
| `tests/test_stage1.py` | Tests for Stage1Pipeline (unit + integration, mocked voiceover) |
| `tests/test_audio_mixer.py` | Tests for AudioMixer (unit + integration) |
| `tests/test_embeddings.py` | Tests for embedding service (unit + integration) |
| `tests/test_database.py` | Tests for asset database (unit + integration, requires PostgreSQL) |
| `tests/test_ingest.py` | Tests for asset ingestor (unit + integration, mocked DB/embeddings) |
| `tests/test_drive.py` | Tests for DriveConnector (auth, listing, download — mocked Drive API) |
| `tests/test_asset_selector.py` | Tests for AssetSelector (unit, mocked DB + EmbeddingService) |
| `tests/test_llm_provider.py` | Tests for LLM providers (OpenAI, Gemini, factory) |
| `tests/test_brief_processor.py` | Tests for BriefProcessor (unit, mock LLMProvider) |
| `tests/test_stage2.py` | Tests for Stage2Pipeline (unit, mocked deps) |
| `tests/test_cli.py` | Tests for CLI parsing, validation, commands |
| `tests/test_ui_state.py` | Tests for session state helpers |
| `tests/test_pipeline_runner.py` | Tests for PipelineRunner (delegation, options, clip preparation) |
| `docs/ARCHITECTURE.md` | This file |
| `try_compose.py` | Quick manual test script -- composes all clips in `assets/` into `output/merged.mp4` |
| `try_full_pipeline.py` | End-to-end test -- compose, voiceover, subtitles into `output/final_with_subtitles.mp4` |
| `try_embeddings.py` | Manual test -- embeds all assets, text search ranking, style similarity matrix |
| `try_embeddings_compare.py` | Diagnostic — content vs style correlation, histogram vs stats energy breakdown |
| `docs/adr/` | Architecture Decision Records |

## Testing

**Framework:** pytest ^8.0.0

**Location:** `tests/` directory (configured in `pyproject.toml` under `[tool.pytest.ini_options]`).

**Running tests:**

```bash
make test          # or: poetry run pytest
```

**Linting:**

```bash
make lint          # or: poetry run ruff check src tests
```

**Current coverage:**

- `src/ffmpeg/composer.py` -- covered by `tests/test_composer.py`:
  - Validation: empty clip list, missing files, missing ffmpeg binary.
  - Integration: multi-clip merge with resolution and duration assertions, silent-clip audio injection.
  - Integration tests are skipped when ffmpeg is not installed (`@requires_ffmpeg` marker).
- `src/ffmpeg/transitions.py` — covered by `tests/test_transitions.py`:
  - Unit: enum member count, dataclass defaults, duration validation, string conversion.
  - Integration: uniform transition, per-pair transitions, NONE mixed, backward compat, audio stripping.
- `src/voiceover/elevenlabs_tts.py` -- covered by `tests/test_voiceover.py`:
  - Unit: dataclass construction, cost estimation, character-to-word aggregation, fallback distribution.
  - Integration (mocked API): generate with timestamps, generate with fallback, empty text validation, default voice_id resolution, voice_settings passthrough, model_id override chain (default/instance/per-call), per-model character limit validation (V3: 5000, V2: 10000).
- `src/captions/ass_generator.py` — covered by `tests/test_captions.py`:
  - Unit: CaptionStyle defaults and presets, word grouping, time formatting, position mapping.
  - Integration: ASS output validation, karaoke tags, custom styles, position alignment, save to file.
- `src/ffmpeg/composer.py` (mix_audio, burn_subtitles) — covered by `tests/test_composer_audio.py`:
  - Integration: audio mixing output validation, parent dir creation, subtitle burning output.
- `src/pipeline/asset_selector.py` — covered by `tests/test_asset_selector.py`:
  - Unit: SegmentAssets and SelectionResult fields, per-asset score storage.
  - Constructor: default and custom hyperparameters, weight sum validation.
  - Scoring: content-only (no anchor), style consistency ranking shift, duration fit ordering, variety penalty, zero/full style consistency, None content_embedding guard, empty queries guard.
  - Per-segment selection: single asset (trimming), multiple short assets (filling), no candidates error, missing embedding skip with warning, empty queries error, underfilled duration.
  - Style coherence: single asset (1.0), identical embeddings (1.0), orthogonal embeddings (0.0), empty list (1.0), non-normalized clamping.
  - Anchor modes: first_clip (hook anchor, missing style_embedding fallback, no-hook fallback), reference_clip (path validation, compute_style_vector call, None/missing path errors), average (re-rank, anchor=None).
  - Integration: 3-segment happy path, empty segments error, candidates_per_query override, unknown anchor_mode error.
  - Tag filtering: tags passed to search, no-tags no-filter, soft fallback when too few filtered results, tags flow through all three anchor modes (first_clip, reference_clip, average), backward compatibility without tags.
  - Preview: segment/score display, coherence labels, reuse warning, trimming status, reference_clip mode, average mode.
  - Pipeline exports: importable from src.pipeline.
- `src/pipeline/llm_provider.py` — covered by `tests/test_llm_provider.py`:
  - OpenAIProvider: default/custom model, lazy client init, call returns JSON+cost, correct message format, empty choices error, API error wrapping, invalid JSON error, None content error, no usage → zero cost, empty API key validation.
  - GeminiProvider: default/custom model, lazy client init, call returns JSON+cost, correct config (system_instruction, response_mime_type), API error wrapping, 503/429 → LLMOverloadedError, invalid JSON error, no candidates (content filtered) error, None token counts handling, no usage_metadata → zero cost, empty API key validation.
  - Factory: gemini default, openai provider, explicit provider override, model override, settings model used, unknown provider error.
- `src/pipeline/brief_processor.py` — covered by `tests/test_brief_processor.py`:
  - Unit: CreativeBrief validation (duration_target, style_consistency range, platform, anchor_mode). PlatformSpecs presets and unknown platform. StyleConfig propagation from brief defaults and custom values. ProcessedBrief estimated_duration as computed property. Tags field (default empty, set values, process passthrough to StyleConfig).
  - Unit (mock LLMProvider): _call_llm returns provider response, extracts system/user prompts correctly, propagates cost.
  - Integration (mock LLMProvider): process() happy path (full_script, segments, duration), segment type coverage, visual_search_queries validation, style_config propagation, platform_specs resolution, invalid segment_type, empty queries, missing fields, duration drift warning, missing visual_style_hint warning.
- `src/pipeline/stage1.py` — covered by `tests/test_stage1.py`:
  - Unit: RenderBrief defaults and custom values (including sfx_paths, keep_clip_audio), RenderResult fields, constructor DI (including AudioMixer).
  - Validation: empty clips, empty script, missing clip files.
  - Integration (mocked voiceover, real ffmpeg): full render, render with transition, step failure context, temp file cleanup.
- `src/ffmpeg/audio_mixer.py` — covered by `tests/test_audio_mixer.py`:
  - Unit: offset calculation (with real transitions and NONE), SFX expansion (single/multi/mismatch), atempo ratio validation.
  - Integration: silence trimming, time-stretching, SFX overlay (with None entries), clip audio crossfade (with/without audio clips), full transition audio mix (SFX + clip audio, SFX only).
- `src/pipeline/stage2.py` — covered by `tests/test_stage2.py`:
  - Unit: SelectedAssetInfo, SegmentBreakdown, Stage2RenderResult field construction.
  - Constructor: injected deps used as-is, default deps created from settings.
  - `_prepare_clips`: no-trim passthrough, trim last clip (correct `-t` value), drop-then-trim cascade, multi-segment ordering, empty assets error, negative trimmed duration error, None duration_seconds error, missing clip FileNotFoundError, ffmpeg trim failure RuntimeError.
  - `_build_render_brief`: basic construction (script, clips, resolution, voice_id), transition mapping (dissolve), invalid transition/caption_style errors.
  - `_build_result`: full assembly (costs, assets, breakdown), None source_video_id → empty string.
  - `render()`: happy path (all fields correct), empty database check (fails before LLM), step ordering verification, early validation (caption_style/transition fail before LLM), temp cleanup on success, temp retained on failure.
  - `close()`: self-created DB closed, injected DB not closed.
  - CLI: `generate` parser (defaults + all options), `assets stats` parser, `cmd_generate` summary output with DB close verification, `cmd_assets_stats` formatted output.
  - Pipeline exports: Stage2Pipeline, Stage2RenderResult, SegmentBreakdown, SelectedAssetInfo importable from src.pipeline.
- `src/cli.py` — covered by `tests/test_cli.py`:
  - Unit: resolution parsing, style mapping, transition mapping, `--keep-clip-audio` flag parsing, `--tags` parsing (comma-separated, default None).
  - Parser: `assets ingest` subcommands (file defaults/options, directory defaults/recursive, precut defaults, reingest with threshold).
  - Ingest handlers (mocked DB/EmbeddingService/Ingestor): `cmd_ingest_file` (happy path, skipped duplicate, missing path, options passthrough), `cmd_ingest_directory` (happy path with recursive, missing path), `cmd_ingest_precut` (happy path with tags), `cmd_ingest_reingest` (happy path, invalid UUID).
  - Integration: render validation (missing clips, invalid style, invalid transition, SFX count mismatch), test-ffmpeg mocked checks.
- `src/assets/embeddings.py` — covered by `tests/test_embeddings.py`:
  - Unit: frame extraction (count, type, single frame), content embedding (shape, normalization, text-image similarity sanity), style embedding (shape, normalization, self-similarity, cross-video dissimilarity), combined interface (dataclass, shapes, keyframes).
  - Integration tests require ffmpeg (marked with `@requires_ffmpeg`) and ML dependencies (marked with `@requires_ml`).
- `src/assets/database.py` — covered by `tests/test_database.py`:
  - Unit: dataclass defaults and required fields.
  - Integration: connection, migration idempotency, insert/retrieve source videos and assets, embedding round-trip (shape + values), FK relationships, scenes for source, count, tags aggregation, content search ordering and filters (scene_type, tags, duration), style search with min_similarity, two-stage blended search (verifies ranking order flips with different style_weight), text search with mocked EmbeddingService, delete asset, delete source video (cascade and no-cascade with FK nulling).
  - Drive columns (TestDriveColumns): insert with drive fields roundtrip, get_source_by_drive_id lookup (found + not found), list_source_videos_by_folder filtering, local source has NULL drive fields.
  - Generated videos (TestGeneratedVideoDataclass + TestGeneratedVideoCRUD): dataclass defaults, insert/retrieve with JSONB roundtrip (nested segments with assets arrays), update status (sets updated_at), list with filters (status, platform), external_id uniqueness, nonexistent ID returns None.
  - Integration tests require PostgreSQL with pgvector (marked with `@requires_db`, skipped when `DATABASE_URL` not set).
- `src/assets/drive.py` — covered by `tests/test_drive.py`:
  - Dataclasses: DriveVideoInfo field construction, DriveFolderInfo field construction.
  - Exceptions: DriveAuthError, DriveDownloadError, DriveNotFoundError, DriveQuotaError instantiation.
  - Authentication: service creation with valid token, missing credentials.json raises DriveAuthError, expired token refresh.
  - Listing: list_videos filters by mime type, marks already_ingested via DB lookup, get_file_info returns correct fields, list_folders with video/subfolder counts.
  - Download: download_to_temp creates file at correct path, rejects oversized files, cleans up temp on error, calls progress callback per chunk.
  - All tests mock the Google Drive API service object (no real API calls).
- `src/assets/ingest.py` — covered by `tests/test_ingest.py`:
  - Unit: IngestResult dataclass defaults, ffprobe metadata extraction, scene detection (single scene), scene splitting/re-encoding.
  - Integration (mocked DB/embeddings): auto_tag with SigLIP similarity matching, ingest_file single-scene and multi-scene (verifies scene indices, start/end times), duplicate detection (skip already-ingested by filename), reingest_source with cascade delete and metadata preservation, ingest_directory with recursive/non-recursive walk, ingest_precut_clips (verifies scene detection not called), get_storage_stats disk usage.
  - Drive ingestion (TestDriveIngestion): ingest_from_drive raises without connector, skips existing drive_file_id, full flow with real ffmpeg (scene detect + embed + source_videos insert with drive fields + file_hash in metadata), temp cleanup on processing error, force=True deletes existing before re-ingest, ingest_drive_folder partial failure (one file failing does not abort batch).
  - ffmpeg-dependent tests marked with `@requires_ffmpeg`.
- `src/ui/state.py` — covered by `tests/test_ui_state.py`:
  - Init: default values set, existing values preserved.
  - Reset: step 1 clears all downstream, step 2 keeps brief, step 3 keeps selection, running flag cleared, download_video_bytes cleared, generated_video_id cleared.
- `src/ui/pipeline_runner.py` — covered by `tests/test_pipeline_runner.py`:
  - Init/close: creation, DB close delegation, close error swallowing.
  - Option accessors: caption presets, transition types, voice options (returns copy), asset count delegation.
  - Delegation: process_brief, select_assets, list_assets, list_source_videos, get_scenes_for_source, search_assets (with/without tags), search_assets_with_scores, ingest_file, ingest_directory, ingest_precut_clips, reingest_source, get_storage_stats.
  - _prepare_clips: no-trimming passthrough, empty assets error, missing clip error, drop excess clips, trim last clip via ffmpeg, ffmpeg failure, missing duration.
  - build_tracking_record (TestBuildTrackingRecord): field mapping from brief/selection/render_result, hook asset IDs extracted from hook segment, segments structure with per-asset scores, costs structure.

**Manual testing:**

```bash
# Launch via Docker (recommended for server):
docker compose up -d --build    # DB + UI with auto-migration
# Access at http://<host>:8501

# Launch the Streamlit UI (local dev):
make ui
# Opens at http://localhost:8501 with Generate Ad, Asset Library, and Asset Search pages.

# Verify ffmpeg setup:
python -m src.cli test-ffmpeg

# Generate a video ad from a creative brief (full Stage 2 pipeline):
python -m src.cli generate \
  --hook "Stop scrolling!" \
  --body "Our app saves you 2 hours a day" \
  --cta "Download now — link in bio" \
  --direction "energetic, bright colors, fast cuts" \
  --platform meta \
  --style-consistency 0.4 \
  --transition dissolve \
  --output output/generated_ad.mp4

# Generate from a single brief (LLM splits into hook/body/cta):
python -m src.cli generate \
  --brief "Show how Findies helps people discover outfits that match their style" \
  --tags fashion,beauty,lifestyle_outdoor \
  --output output/findies_ad.mp4
# Requires: GEMINI_API_KEY (default) or OPENAI_API_KEY (with LLM_PROVIDER=openai) + ElevenLabs API key in .env,
#           ffmpeg with libass, PostgreSQL with pgvector, ingested assets in database

# View asset library stats:
python -m src.cli assets stats

# List tracked video generations:
python -m src assets generations                        # all
python -m src assets generations --status approved      # only approved
python -m src assets generations --platform meta --limit 10

# Google Drive integration:
make drive-auth           # OAuth2 setup — opens browser, saves token.json
make drive-ls             # List all videos in configured Drive folder
make drive-ingest         # Ingest all new videos from Drive folder
python -m src drive ingest --file FILE_ID --threshold 27.0  # Ingest single video
python -m src drive folders                                  # List subfolders
python -m src drive reingest --source-id UUID --threshold 30 # Re-process with new threshold

# Render from explicit clips (Stage 1 only):
python -m src.cli render \
  --script "Black Friday deals are here" \
  --clips assets/clip1.mp4 assets/clip2.mp4 \
  --style word_highlight \
  --transition fade --transition-duration 1.0 \
  --tts-model eleven_v3 \
  --output output/ad.mp4
# Requires: ElevenLabs API key in .env, ffmpeg with libass, clips in assets/
# --tts-model: eleven_v3 (default, better quality, 5K char limit) or eleven_multilingual_v2 (10K char limit)

# Render with transition SFX and clip audio:
python -m src.cli render \
  --script "Check this out" \
  --clips assets/clip1.mp4 assets/clip2.mp4 assets/clip3.mp4 \
  --transition fade --transition-duration 1.0 \
  --transition-audio assets/whoosh.mp3 \
  --keep-clip-audio \
  --output output/with_sfx.mp4

# Simple composition (hard cuts):
python try_compose.py
# Output: output/merged.mp4

# Full pipeline (composition + voiceover + subtitles):
python try_full_pipeline.py
# Outputs: output/final_with_voiceover.mp4, output/final_with_subtitles.mp4
# Requires: ElevenLabs API key in .env, ffmpeg with libass, clips in assets/

# Embeddings — text search + style similarity matrix:
python try_embeddings.py
# Embeds all clips in assets/, runs text queries, prints style similarity matrix
# First run downloads SigLIP 2 model (~1.6GB). Requires: ffmpeg, clips in assets/
```

---

## SMM format-2 — seasonal portrait reel (`src/smm/format2/`)

A second SMM reel format, independent of color-combos. CLI: `python -m smm
format2 "<Celebrity Name>" <photo.jpg> -o reel.mp4`. Canonical design lives in
`docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md`
(umbrella) and the per-workstream specs/plans under `docs/superpowers/`; this
section is a pointer, not a duplicate.

Module map:

- `brief.py` — `Format2Brief` / `CelebrityConfig` (+ `save_brief`,
  `validate_brief`); run provenance.
- `seasons.py` — the four season identities.
- `portrait_gen.py` / `portrait_cache.py` — Gemini-stylized seasonal portraits
  (`generate_seasonal_portraits`), sha-keyed cache.
- `matte_cache.py` — `matte_template()`: sha-keyed RVM alpha matte of the
  local-only speaker template (`assets/smm/reel_format_2_speaker_template.mp4`).
- `splice.py` — `splice_name_clip()`: ffmpeg splice of the name clip into the
  template (one filter pass, ADR-001).
- `overlays.py` — `render_collage` / `render_reveal`: PIL overlay PNGs with the
  speaker-pip holes (`PIP_HOLE_*` constants are the single source of truth for
  pip geometry, asserted against the compositor's `PHASE_TIMINGS`).
- `compositor.py` (WS5) — `compose_reel()`: one ffmpeg `filter_complex` pass
  compositing spliced speaker + alpha matte + overlays + drawtext captions
  (cues 4-7) into the final reel. `PHASE_TIMINGS` (6 phases, asymmetric
  crossfade margins), `SPEAKER_PIP_CROP`, `_escape_drawtext_text`. Atomic
  `.tmp` + `os.replace`; failures raise `Format2ComposeError`. Reads
  `brief.compositor.speed` (default 1.25, range [1.0, 2.0]) for the final
  `setpts/atempo` retime — see ADR-017. Also exposes `append_cta(reel_path,
  cta_path, cut_s=14.0, out_path)`: one-pass `trim + atrim + concat` that
  swaps the tail of an already-rendered reel for a pre-baked CTA clip; used
  by stage G below. Both subprocess calls pass `-nostats` because
  `-loglevel error` doesn't silence libx264's per-frame stats and the
  `capture_output=True` PIPE deadlocks otherwise (2026-05-21 diagnosis).
- `orchestrator.py` (WS5+) — `reel(brief, out_path)`: stages heygen →
  portraits → matte → splice → overlays → compose → cta_append (stage G,
  opt-in), each via `_run_stage` (skip-when-artifact-present resume +
  non-`Format2`-exception wrapping). Stage G runs iff
  `brief.compositor.cta_clip_path` is set AND stage F actually ran this
  invocation, so editing brief.yaml (which forces stage F via mtime gate)
  transitively re-runs stage G. `Format2Error(stage, run_dir, cause)` is the
  umbrella; no silent fallbacks (hard rule 5). `name_clip.{mp4,srt}` aliased
  into the run-dir root via `os.link` with a `shutil.copyfile` fallback on
  cross-device `OSError`.
- `cli.py` — argparse front end. Positional mode (`format2 NAME PHOTO`)
  auto-populates `brief.compositor.cta_clip_path` from
  `DEFAULT_CTA_CLIP_PATH = "assets/smm/format2_cta.mp4"` when that file
  exists. Flags: `--cta-clip PATH` overrides, `--no-cta` disables,
  `--speed FLOAT` overrides `brief.compositor.speed`. `--inputs` mode skips
  the CTA convenience default (brief author already decided). Exit codes 0
  (ok) / 1 (`Format2*Error`) / 2 (argparse misuse).

Real `compose_reel` is exercised by `tests/test_smm_format2_compositor_smoke.py`
(RUN_FFMPEG-gated): real WS3/WS4 artifacts when the local template asset +
`GEMINI_API_KEY` are present, else a synthetic-input real-ffmpeg fallback that
still guards filter-graph/argv correctness in CI.
