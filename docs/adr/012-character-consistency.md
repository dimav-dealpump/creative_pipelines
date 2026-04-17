# ADR-012: Character Consistency for UGC-Style Ads

**Status:** Accepted
**Date:** 2026-04-17

## Context

The pipeline picks clips by content/style similarity only. A 30s ad may show 5 different people across its segments, while real UGC ads typically feature one consistent creator/actor (or AI avatar) throughout, mixed with generic B-roll (app screens, product shots). We needed a way to keep a chosen character consistent across person-featuring scenes without breaking generic-B-roll selection.

## Decision

1. **Data model.** Three new tables populated during ingest:
   - `characters` — id, name, `face_embedding vector(512)` (ArcFace centroid), `source_type` (real/ai_avatar/unknown), thumbnail, metadata.
   - `asset_characters` — junction linking clips to characters with `confidence` (0–1) and `is_primary`.
   - `character_face_samples` — per-clip face embeddings used to compute the character centroid.
2. **Face detection.** `FaceDetector` wraps InsightFace `buffalo_l` ArcFace (512d, CPU ~100 ms/frame). Runs per-scene on the 3 existing keyframes. Filters: confidence ≥ 0.6, face area ≥ 5% of frame. Unmatched faces accumulate across a batch and are clustered (agglomerative, distance 0.55) into new "Unknown Character" rows at the end.
3. **Brief processing.**
   - `CreativeBrief` gains `character_id: UUID | None` (auto-coerced from string for YAML briefs) and `character_consistency: bool`.
   - `ScriptSegment` gains `requires_character: bool`, populated by the LLM per segment when `character_consistency=True`. Both prompt files (`brief_processor.md` and `brief_processor_v3.md`) carry a `## Character Consistency` instruction: `true` for talking-head / lifestyle segments, `false` for app screens / product close-ups / text overlays / flat-lays.
4. **Asset selection.**
   - `AssetSelector.select()` accepts `character_id`. Per-segment and per-shot dispatchers apply the filter only on segments where `seg.requires_character=True`.
   - `_fetch_candidates` threads `character_id` into `database.search_by_content(character_id=..., min_character_confidence=0.4)`.
   - **Threshold-gated fallback.** If the character filter returns < 3 candidates OR the top content similarity is < 0.15 for this segment, drop the filter, re-query, log a `WARNING`, and set `SegmentAssets.fallback_used=True`. This prevents "consistent but irrelevant" visuals when the chosen character has no on-topic clips.
5. **UI surfaces.**
   - Library → **Characters** tab: grid of detected characters with rename, source-type, merge, and delete actions.
   - Library → Scene Clips per-clip character row: dropdown + "+ Create new from this clip".
   - Generate Step 1: "Keep consistent character" checkbox + picker + low-clip warning.
   - Generate Step 2: per-segment `👤 Character` / `🎬 Generic` badge + manual toggle.
   - Generate Step 3: character name in segment header + `⚠ Fallback` indicator when the filter was dropped.
6. **Backfills.** `backfill-faces` CLI runs the same per-scene detect + match + cluster flow on assets that were ingested before face detection was wired. Idempotent — skips assets already linked to any character.

## Consequences

- **Character continuity** for UGC-style ads without manual per-segment clip picking.
- **Graceful degradation:** the fallback means users never get irrelevant character clips — the pipeline quietly uses generic clips when the character's corpus doesn't match the brief, and the UI flags this in Step 3.
- **New dependencies:** `insightface>=0.7.3` and `onnxruntime>=1.17.0`. First face detection triggers a one-time ~280 MB ONNX model download; recommend persisting via a named Docker volume (`insightface_models:/home/appuser/.insightface`).
- **Docker build complexity:** insightface 0.7.3 lacks PEP 517 metadata and ships C++ extensions. Dockerfile builder stage adds `build-essential gcc g++ cmake pkg-config` and pre-installs `numpy<2.0 + cython>=3.0`. Runtime image stays slim (only `.venv` is copied).
- **Tradeoffs of auto-clustering:** detected "Unknown Character" clusters aren't always pure (angle/lighting variance can split a real person into two rows, or join visually similar strangers). Users curate via the Library Characters tab's merge / rename / delete.
- **Not in scope:** AI avatar generation, character-aware auto-tag refinement, per-character voice pairing, analytics on character usage. Deferred to future work.
- **Migration required:** existing deployments need to re-run `database.migrate()` (adds the 3 new tables + pgvector indexes). Backward compatible — briefs without `character_consistency` behave exactly as before.
