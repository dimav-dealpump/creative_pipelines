# SMM Layered Composition — Design

**Status:** Design approved (brainstorming session 2026-04-29). Awaiting plan.
**Module:** new top-level subsystem at `src/smm/`.
**Origin memory:** `project_overlay_template_mode_idea.md` (research, 2026-04-23) and `project_heygen_transparent_avatar.md` (constraints, 2026-04-27).

## Goal

Add a self-contained pipeline that produces vertical short-form videos by layered composition: a HeyGen-rendered talking-head avatar (matted via local RVM) on top of per-scene backgrounds, color chips, model-style images, and text — driven by an operator-picked JSON template.

The first concrete template reproduces the "color combos carousel" format observed in the source video at `assets/Best color combinations with electric blue 2026💙….mp4`.

## Non-goals

- No reuse of `BriefProcessor`, `AssetSelector`, `visual_search_queries`, hybrid retrieval, script-aware rewrite, or any other Stage 1/2 plumbing — this is an independent flow.
- No Streamlit UI in V1. CLI only.
- No semantic search on the existing main asset library — SMM has its own curated library (`src/smm/library/`).
- No per-brief AI generation of model-style images in V1 — pre-generated entries in the curated library only. Generation is out-of-band.
- Tag-query asset resolution is reserved in the schema but not implemented.

## Architecture overview

```
Operator picks template.json
            │
            ▼
SmmBrief (template name, voiceover refs, per-scene fields, asset ids)
            │
            ▼
TemplateLoader → validated Template (layers ordered by z)
            │
            ▼
LayoutComposer
   for each layer (sorted by z):
     LayerRenderer.resolve(brief, scene_ctx) → asset path (cached)
     LayerRenderer.ffmpeg_args(layer, time_window) → filter spec
   build single ffmpeg filter_complex graph → render
            │
            ▼
Mix audio (existing utility) → Burn captions (existing utility)
            │
            ▼
Final MP4 (720×1280, 9:16)
```

**New module:** `src/smm/`. **Reused utilities (call-site only, no shared types):** `src/voiceover/` (VO synthesis + word timestamps), `src/captions/` (caption burn), `src/ffmpeg/audio_mixer.py` (audio mixing).

**Two new external dependencies:** HeyGen API (avatar render) and PyTorch + RVM weights (matting). Pillow is already in the stack.

## Module layout

```
src/smm/
├── cli.py                       # `python -m src.smm render|validate|vo`
├── brief.py                     # SmmBrief model + load-time validator
├── library/                     # data + tiny code module
│   ├── __init__.py              # `get(asset_id) -> Asset`, manifest loader
│   ├── manifest.json            # asset registry
│   ├── videos/                  # background clips
│   ├── images/                  # model-style images, props
│   └── CLAUDE.md                # manifest schema + how to add an asset
├── composition/
│   ├── composer.py              # LayoutComposer (orchestrates render)
│   ├── template.py              # Template model + JSON loader/validator
│   ├── renderers/
│   │   ├── __init__.py          # RENDERERS dict: {"video": BackgroundRenderer, ...}
│   │   ├── background.py        # video, library lookup by id
│   │   ├── color.py             # Pillow solid/gradient
│   │   ├── chip.py              # Pillow Pantone-style chip
│   │   ├── text.py              # Pillow Montserrat text
│   │   ├── image.py             # static image, library lookup by id
│   │   └── talking_head.py      # HeyGen → matting → composite
│   └── CLAUDE.md                # how renderers work, how to add a layer type
├── heygen/
│   └── client.py                # submit → poll → download
├── matting/
│   ├── rvm.py                   # PyTorch RVM inference
│   ├── weights/                 # checkpoint (download-on-first-run, sha256-pinned)
│   └── CLAUDE.md                # device selection, perf notes
├── templates/
│   └── color_combos_carousel.json
└── CLAUDE.md                    # module purpose, divergence from main pipeline
```

The legacy `src/ffmpeg/composer.py` is untouched — `src/smm/composition/composer.py` is a parallel implementation, picked when the brief is an `SmmBrief`.

## Layer types

V1 ships six. Each is a `LayerRenderer` class implementing:

```python
class LayerRenderer(Protocol):
    layer_type: str
    def resolve(self, layer: LayerSpec, brief: SmmBrief, scene_ctx: SceneContext) -> ResolvedAsset: ...
    def ffmpeg_args(self, layer: LayerSpec, asset: ResolvedAsset, window: TimeWindow) -> FilterSpec: ...
```

| Layer | Source resolution | Time semantics |
|---|---|---|
| `background` | `library.get(asset_id)` from brief | per-scene |
| `color` | hex(es) inline in template or from brief; Pillow renders solid/gradient PNG | per-scene or static |
| `chip` | `(hex, label)` from brief; Pillow renders Pantone-style card | per-scene |
| `text` | string from brief or literal in template; Pillow renders with Montserrat | per-scene or static |
| `image` | `library.get(asset_id)` from brief (single id or id list rendered as a row) | per-scene |
| `talking_head` | HeyGen API (white BG) → RVM matting → cached `(rgb.mp4, alpha.mp4)` pair | continuous (overrideable) |

New layer type = new file under `composition/renderers/` + add an entry to the `RENDERERS` dict in `composition/renderers/__init__.py`. New template using existing types = JSON only.

## Template JSON schema

```jsonc
{
  "name": "color_combos_carousel",
  "version": 1,
  "canvas": [720, 1280],
  "duration_source": "voiceover",
  "scenes": { "source": "voiceover_segments" },

  "layers": [
    {
      "id": "background",
      "type": "video",
      "z": 0,
      "size": "fill",
      "position": [0, 0],
      "windows": "all_scenes",
      "source": { "from_brief": "scenes[].background_asset_id" }
    },
    {
      "id": "models_row",
      "type": "image",
      "z": 2,
      "size": [720, 320],
      "position": [0, 960],
      "windows": "all_scenes",
      "source": { "from_brief": "scenes[].model_image_asset_ids" }
    },
    {
      "id": "color_chip",
      "type": "chip",
      "z": 4,
      "size": [200, 240],
      "position": [40, 80],
      "windows": "all_scenes",
      "source": {
        "hex":   { "from_brief": "scenes[].color_hex" },
        "label": { "from_brief": "scenes[].color_label" }
      }
    },
    {
      "id": "talking_head",
      "type": "talking_head",
      "z": 3,
      "size": [720, 1280],
      "position": [0, 0],
      "windows": "continuous",
      "source": {
        "audio":     { "from_brief": "voiceover.audio_path" },
        "avatar_id": { "from_env":   "BRAND_AVATAR_ID" },
        "matting":   { "method": "rvm", "device": "auto" }
      }
    },
    {
      "id": "headline_pill",
      "type": "text",
      "z": 5,
      "size": [600, 80],
      "position": [60, 600],
      "windows": "continuous",
      "source": { "text": { "literal": "ELECTRIC BLUE / COLOR COMBOS" } }
    }
  ]
}
```

**Field semantics:**

- `canvas` — `[w, h]` pixels. Fixed 720×1280 in V1.
- `duration_source` — `"voiceover"`. Total duration matches VO duration.
- `scenes.source` — `"voiceover_segments"`. Scene boundaries derived from word timestamps (sentence segmentation).
- `z` — int z-index, lowest renders first.
- `size` — `[w, h]` pixels, or `"fill"`.
- `position` — `[x, y]` top-left origin, pixels.
- `windows` — one of: `"continuous"` (full duration), `"all_scenes"` (cuts on every scene boundary), or explicit `[[start, end], ...]` in seconds. Explicit windows give the fully-arbitrary timing requirement.
- `source` — block whose shape depends on layer type. Inside, values use one of three forms: `{from_brief: "<json_path>"}`, `{from_env: "<VAR>"}`, `{literal: <value>}`. `{from_library: {tags: [...]}}` is reserved but not implemented in V1.

`json_path` syntax: dotted path with `[]` to index into list-of-scenes (`scenes[].color_hex` resolves to `brief.scenes[i].color_hex` for the i-th scene context).

**Validation at template load:**
- Schema valid (jsonschema).
- All `from_brief` paths resolve against the chosen `SmmBrief` shape.
- All `from_env` vars are set.
- All literal asset ids exist in `library/manifest.json`.
- z values are unique.

## Talking-head pipeline (HeyGen → RVM → composite)

```
brief.voiceover.audio_path ──┐
                             │
                  HeyGen v3  ▼
                  POST /v3/videos
                  body: avatar_id, audio, background.type=color, background.value=#FFFFFF, dimension=720x1280
                             │
                             ▼  (poll status every 5s, ~30–120s typical)
                       avatar.mp4 (RGB, white BG)
                             │
                             ▼
                  RVM matting (PyTorch)
                  device priority: mps > cuda > cpu
                             │
                             ▼  cached
                       (avatar_<hash>.rgb.mp4, avatar_<hash>.alpha.mp4)
                             │
                             ▼
                  LayoutComposer assembles ffmpeg graph:
                    [bg]
                    [avatar_rgb][avatar_alpha] alphamerge
                    overlay over bg with x:y, enable='between(t,a,b)'
```

**HeyGen config:**
- v3 endpoint, `avatar_iv` engine (only option per `project_heygen_transparent_avatar.md`).
- `background.type=color`, `background.value=#FFFFFF` (white is uniform and easy to verify; matting ignores it).
- `dimension={width:720, height:1280}`.
- API key from `.env` `HEYGEN_API_KEY`.
- Polling: submit, then poll status every 5s until `done` or `failed`.
- Retry on 5xx and rate-limit: 3× exponential backoff (5s, 30s, 120s).
- `status=failed` raises `HeyGenRenderError(failure_message)` — no silent placeholder.

**RVM step:**
- Output: two files — `<hash>.rgb.mp4` (re-encoded from HeyGen output to match canvas) + `<hash>.alpha.mp4` (single-channel matte).
- Two-file form chosen over RGBA WebM because ffmpeg overlay support is more uniform and avoids encoder-support edge cases.
- Device selection: `mps` on Apple Silicon, `cuda` if available, `cpu` fallback (warn-logged).
- CUDA OOM: halve batch size and retry once; otherwise raise.
- Cache key: `sha256(audio_bytes + avatar_id + heygen_settings_json + rvm_weights_hash)`.

**Compositing:**
- The matted talking head joins the same `LayoutComposer` filter graph as every other layer — no special case in the composer. All special-casing lives inside the `talking_head` renderer.

## SmmBrief

```jsonc
{
  "template": "color_combos_carousel",
  "voiceover": {
    "audio_path":      "briefs/2026-04-29-blue-combos/voiceover.mp3",
    "transcript_path": "briefs/2026-04-29-blue-combos/transcript.json"
  },
  "scenes": [
    {
      "color_hex": "#FFFFFF",
      "color_label": "WHITE",
      "background_asset_id": "bg_studio_warm_01",
      "model_image_asset_ids": ["model_white_01", "model_white_02", "model_white_03"]
    },
    {
      "color_hex": "#000000",
      "color_label": "BLACK",
      "background_asset_id": "bg_studio_neutral_02",
      "model_image_asset_ids": ["model_black_01", "model_black_02", "model_black_03"]
    }
  ]
}
```

**Validation rules (load-time, fail before any work):**
- `template` resolves to a file under `src/smm/templates/`.
- `voiceover.audio_path` exists and is decodable.
- `voiceover.transcript_path` provides word-level timestamps in the format produced by `src/voiceover/`.
- `len(brief.scenes) == len(transcript.segments)` — mismatch is a hard error, no truncate/pad.
- Every `*_asset_id` resolves in `library/manifest.json` to a file that exists on disk.
- Every `from_brief` path declared in the chosen template resolves against the brief.

VO is **not** synthesised inside `src/smm/`. The caller supplies `audio_path` + `transcript_path` (produced by the existing `src/voiceover/` module via the `vo` CLI helper below).

## Library manifest

`src/smm/library/manifest.json`:

```jsonc
{
  "version": 1,
  "assets": {
    "bg_studio_warm_01": {
      "type": "video",
      "path": "videos/bg_studio_warm_01.mp4",
      "tags": ["bg", "studio", "warm"],
      "duration_sec": 4.2,
      "fps": 30
    },
    "model_white_01": {
      "type": "image",
      "path": "images/model_white_01.png",
      "tags": ["model", "color:white", "style:editorial"]
    }
  }
}
```

`library/__init__.py` exposes `get(asset_id) -> Asset`. Tag-query (`tags_query(tags)`) is reserved but not implemented in V1. Adding an asset = drop file under `videos/` or `images/` + add a manifest entry by hand. (`smm library add` CLI is V1.5 sugar; V1 edits the JSON directly.)

## CLI

```
python -m src.smm render   <brief.json> [-o output.mp4]
python -m src.smm validate <brief.json>
python -m src.smm vo       <script.txt> <out_dir>     # writes voiceover.mp3 + transcript.json
```

`render` is the primary command. `validate` runs all load-time checks without rendering. `vo` is a thin wrapper over `src/voiceover/` so the SMM flow is self-contained from a user's POV without duplicating that module.

Briefs live wherever the user wants; brief path is a positional argument. No magic directory.

## Error handling

Fail loud, no silent fallbacks.

| Source | Behavior |
|---|---|
| Brief / template validation | Fail before any work; print offending field path |
| HeyGen `status=failed`, timeout, 4xx | `HeyGenRenderError(failure_message)`, no placeholder |
| HeyGen 5xx / rate limit | 3× exponential backoff (5s, 30s, 120s) before raising |
| RVM: MPS unavailable | warn + CPU fallback |
| RVM: CUDA OOM | halve batch size, retry once; else raise |
| ffmpeg per-layer | `LayerRenderError(layer_id, stderr)` — per-layer attribution |
| ffmpeg composite | error includes full `filter_complex` string |
| Cache stale settings | cache key includes hash of (rvm_weights, heygen_settings, audio, avatar_id) — staleness can't happen |

Composer renders to a temp path and `os.replace`s on success — no partial writes.

## Testing strategy

**Unit tests** (no external deps):
- `template.py` — schema valid/invalid, `windows` parsing, `from_brief` path resolution, z-order sort, duplicate-z detection.
- `brief.py` — every validation rule has one passing + one failing fixture.
- `library.py` — `get()` happy path, missing id, missing file on disk.
- `renderers/color.py`, `chip.py`, `text.py` — Pillow output, byte-exact comparison against golden PNGs.
- `renderers/background.py`, `image.py` — library lookup, error on bad id.

**Integration tests** (real ffmpeg, no real HeyGen):
- 6-second fixture brief (2 scenes, ~3s each), fixture VO, fixture transcript.
- 4-asset fixture library (2 BG mp4s, 2 model PNGs).
- Template exercising all 6 layer types.
- HeyGen client mocked — returns the committed `tests/fixtures/smm/heygen/sample_white_bg.mp4` (6s pre-recorded clip, ~2MB).
- RVM real (CPU mode in CI for determinism, MPS locally) — assert alpha file produced, size > 0, not all-black/all-white.
- Composer real — assert final MP4 plays, has expected duration, 720×1280, peak signal exists.

**Opt-in tests:**
- Real HeyGen call gated behind `HEYGEN_API_KEY` env var + `--smm-real-heygen` pytest flag — sanity test, not on every run.
- RVM perf benchmark in `tests/perf/`, not in default suite.

**Coverage targets:** 80% line coverage on `src/smm/`. Renderers > 90%. `heygen/client.py` covered with mocked HTTP; real-API path untestable in CI.

**Fixtures committed:**
- `tests/fixtures/smm/library/` — 4 tiny assets (~1MB total).
- `tests/fixtures/smm/heygen/sample_white_bg.mp4` — 6s pre-recorded clip (~2MB).
- `tests/fixtures/smm/voiceover/sample.mp3` + `.json` (~200KB).

## Risks

- **HeyGen IV-engine quirks** — only path is white-BG render + RVM matting. If HeyGen retires the IV engine or changes the v3 schema, talking-head pipeline breaks. Probe script `scripts/test_heygen_webm.py` already exists; add a similar `scripts/test_heygen_v3_render.py` to fail fast on contract changes.
- **RVM perf on CPU** — fallback is slow (~5–10× realtime). Loud warn on first use; the cache makes the cost a one-time hit per `(audio, avatar_id)` pair.
- **PyTorch dependency weight** — adds ~1GB to the env if not already present. Keep matting in its own subpackage so the import is lazy and only paid when `talking_head` is in the layer stack.
- **Scope creep** — this design is deliberately minimal (one template, one entry point, no UI, no tag-query, no asset CRUD CLI). Resist absorbing the asset-management UI or AI-gen layer into V1.

## Open / deferred

- Asset reference style (direct id vs tag-query) — deferred. Schema reserves `from_library: {tags: [...]}`, V1 implements only `from_brief` (direct ids) and `literal`.
- `smm library add/list` CLI — deferred to V1.5.
- Per-brief AI generation of model-style images — deferred.
- Streamlit UI — deferred.
- Multiple canvas sizes — V1 is fixed 720×1280; widen later if needed.
- Avatar position transitions / motion within a scene — V1 is static position per window.

## Child CLAUDE.md files

- `src/smm/CLAUDE.md` — module purpose, entry point, divergence from main pipeline (no AssetSelector, no Streamlit, own brief).
- `src/smm/composition/CLAUDE.md` — how renderers work, the `LayerRenderer` protocol, how to add a new layer type, how `windows` resolves.
- `src/smm/library/CLAUDE.md` — manifest schema, how to add an asset, naming conventions, tag conventions.
- `src/smm/matting/CLAUDE.md` — RVM device selection, cache key composition, perf expectations, fallback policy.
