# Sub-spec 05 — Color-matched models (Gemini recolor + cache)

**Parent:** `00-architecture.md`
**Module:** `src/smm/recolor/`
**Roadmap reference:** R4 path 4b in `docs/color_combos_ffmpeg_pipeline.md`.
**Status:** implemented 2026-05-05

## Goal

Replace the random-cutout model row with cutouts whose outfits match each segment's `(base, contrast)` color pair. Use Gemini image edit + persistent cache so repeated combos are free after first use.

## Public API

```python
# src/smm/recolor/pipeline.py

def recolor_for_segment(
    base: str,
    contrast: str,
    n: int,
    *,
    source_cutouts: list[Path] | None = None,   # default: all in assets/smm/models/cutouts/
) -> list[Path]:
    """Return n PNG paths of cutouts recolored to (base, contrast).

    Cache-first: hits Gemini only for missing entries.

    Raises:
        RecolorError: Gemini API failure, RVM rematte failure, or
            insufficient source cutouts to satisfy n.
    """
```

## Cache layout

```
assets/smm/recolored_cache/
├── manifest.json
├── red__black/
│   ├── 01.png
│   ├── 02.png
│   └── ...
├── pink__white/
│   └── ...
```

**Manifest entry:**
```json
{
  "key": "red__black__01",
  "base": "red", "contrast": "black", "src_idx": 1,
  "src_cutout_path": "assets/smm/models/cutouts/1000083219.png",
  "output_path": "red__black/01.png",
  "gemini_model": "gemini-2.5-flash-image",
  "rematted": true,
  "created_at": "2026-04-30T12:34:56Z",
  "prompt_version": 1
}
```

## Lookup flow

1. Compositor needs n=4 cutouts for `(red, black)` → call `recolor_for_segment("red", "black", 4)`.
2. Module asks cache for entries with `(red, black, *)` and `prompt_version == current`.
3. If ≥4 hits, return those paths.
4. If <4 hits, pick `n − cached` source cutouts (deterministic — by `src_idx` order, skipping ones already cached).
5. For each missing cutout: send to Gemini, RVM-rematte the result, write to cache, append to manifest.
6. Return all 4 paths.

## Gemini call

- **Model:** `gemini-2.5-flash-image` (or current image-edit-capable model at implementation time).
- **Prompt template:**
  ```
  Recolor this person's outfit to {base_display} top with {contrast_display}
  accents. Preserve the pose, face, hair, body, and background transparency.
  Photorealistic, fashion editorial style.
  ```
- **Input:** source cutout PNG (RGBA, alpha preserved).
- **Output:** PIL image. Alpha channel may be lost or degraded — this is why RVM rematte is mandatory before write.

## RVM rematte (mandatory)

After Gemini emits a recolored PNG:
1. Strip any returned alpha (Gemini often returns flat RGB on a synthesized background).
2. Run RVM segmentation on the RGB result → fresh alpha mask.
3. Combine RGB + new alpha → final cutout.
4. Only then write to cache directory + manifest.

The cache invariant: **every PNG in the cache has been RVM-rematted.** No write path bypasses this. Reuses `src/smm/source_prep/matte.py` (same RVM wrapper used for the speaker matte).

> **v1 limitation — no empty-mask check.** `matte_image` returns RGBA whatever RVM emits, including all-zero alpha. If RVM fails to find a person (e.g. Gemini drew an abstract shape), the cache stores an invisible PNG and the reel renders with a missing model in that slot. Cleanup deferred — see "Known v1 limitations" below.

## Cost surface

Image-edit calls are billable. First render of a brief with 6 segments × 4 cutouts each = up to 24 fresh Gemini calls (~$0.04/call → ~$1 cold-cache run). Subsequent renders of the same `(base, contrast)` pairs cost zero.

- The orchestrator's `--no-cache` flag clears per-run render artifacts but **does NOT clear `assets/smm/recolored_cache/`** — that's intentional (recolor is the most expensive stage). The only in-code invalidation is bumping `_PROMPT_VERSION` in `pipeline.py`.
- Manual invalidation is `rm -rf assets/smm/recolored_cache/`. There is no CLI surface for this in v1.
- A future `smm prebake <colors.txt>` CLI (architecture index line ~165) would warm the cache offline. Currently `smm prebake` is a stub that returns `rc=2`; full implementation deferred.

## Known v1 limitations (deferred backlog from 2026-05-05 deep tech review)

- **Lookup ignores `gemini_model`.** `cache.lookup` filters only by `(base, contrast, prompt_version)`. Upgrading `GeminiImageGenAIClient.DEFAULT_MODEL` without bumping `_PROMPT_VERSION` silently serves PNGs from the old model. Recovery: bump `_PROMPT_VERSION` whenever the model changes; track in memory.
- **No "RVM produced empty mask" hard-fail.** Design Q6 (and architecture's "no silent fallbacks" rule) say this should raise; the implementation does not. Add an alpha-extrema check in `matte_image` (e.g. `if pha_np.max() < 32: raise MatteError("no person detected")`) when convenient.
- **No retry on Gemini 429 / transient errors.** A single rate-limit failure aborts the entire reel. Pattern from `smm.heygen._http` (3 attempts, 1s/2s/4s exponential backoff) is the natural fix.
- **No structured logging in the recolor pipeline.** When the orchestrator stalls on recolor for ~90s, `orchestrator.log` shows no per-cutout progress. Add `logging.getLogger("smm.recolor")` calls at cache hit/miss totals, each Gemini call (with `(base, contrast, src_idx)`), each rematte, and a final summary.
- **`_SOURCE_FILENAME_RE = ^\d+\.png$` silently skips non-numeric files.** A future contributor who drops `model_a.png` into `assets/smm/models/cutouts/` will get no warning. Add an inline comment in `pipeline.py` and a `_log.warning` in `_list_default_source_cutouts`.
- **No test exercises the `palette` hex-substitution path.** `test_recolor_writes_manifest_entry_with_correct_metadata` asserts only that the color name appears in the prompt, not that the hex anchor was substituted when a palette is provided. Add one assertion against `"#" in prompt` style.

## prompt_version invalidation

When the recolor prompt template changes, bump `_PROMPT_VERSION` in `src/smm/recolor/pipeline.py`. Lookup checks: `cache_entry.prompt_version == current`. Older entries are still on disk (not deleted) but won't be served — they're only used if you explicitly downgrade. Lets you upgrade quality without nuking the cache, and lets you A/B by holding two versions.

`output_path` is **cache-dir-relative** (e.g., `"red__black/01.png"`), not repo-relative — the cache directory is injectable (defaults to `assets/smm/recolored_cache/` via `smm.paths.RECOLORED_CACHE_DIR`), so the pipeline reconstructs absolute paths via `cache.cache_dir / e.output_path` at lookup time.

The source-cutout pool that keys `src_idx` (1-based position in the sorted list) must be **stable across calls** for the same `(base, contrast)` pair. Adding, removing, or renaming files under `assets/smm/models/cutouts/` re-keys the pool, and `src_cutout_path` recorded in older manifest rows will no longer match the current source at that index. To roll over the pool: bump `_PROMPT_VERSION`, which invalidates all cached entries.

## Tests

See the **Module layout** section below for the as-implemented test file list. Headline numbers: 15 cache + 4 Gemini + 7 pipeline + 4 matte_image (3 unit + 1 gated `RUN_RVM=1`) + 1 gated `RUN_EXTERNAL=1` integration smoke.

Gemini stubbed by injecting a `GeminiImageClient` protocol that returns a canned PIL image. RVM stubbed similarly. Real-API integration test (`RUN_EXTERNAL=1`) renders one `(red, black, 1)` combo end-to-end.

## Failure surface

| Failure | Behavior |
|---|---|
| Gemini API failure on one cutout | Raise `RecolorError`; cache writes are atomic (no partial entry) |
| RVM rematte failure | Raise `RecolorError`; gemini output discarded |
| Source cutout missing | Raise `RecolorError` with path |
| `n` larger than source cutout pool | Raise (cannot fulfill request) |

## Module layout

- `src/smm/recolor/cache.py` — `RecolorCache`, `CacheEntry`, `CacheError`. Atomic
  PNG + manifest writes (last-write-wins on key); `lookup(base, contrast, prompt_version)`.
- `src/smm/recolor/gemini.py` — `GeminiImageClient` Protocol (`@runtime_checkable`)
  + `GeminiImageGenAIClient` (google-genai adapter for `gemini-2.5-flash-image`,
  `Part.from_bytes` multimodal `generate_content` path).
- `src/smm/recolor/pipeline.py` — `recolor_for_segment()`, `_PROMPT_VERSION = 1`,
  `_PROMPT_TEMPLATE`, `_SOURCE_FILENAME_RE = ^\\d+\\.png$`.
- `src/smm/source_prep/matte.py` — gains `matte_image(rgb) -> rgba` for the
  single-frame RVM rematte step (module-level `_RVM_MODEL_CACHE` +
  `_load_rvm_model(device)` lazy loader).
- `tests/test_smm_recolor_cache.py` (15 unit tests including public-API import smoke)
- `tests/test_smm_recolor_gemini.py` (4 SDK-mock unit tests)
- `tests/test_smm_recolor_pipeline.py` (7 orchestration tests with injected fakes)
- `tests/test_smm_matte.py` (3 new `matte_image` unit tests + 1 gated `RUN_RVM=1` smoke)
- `tests/integration/test_smm_recolor_real.py` (1 gated `RUN_EXTERNAL=1` smoke)

## Out of scope

- The `prebake` CLI command (one-time batch fill of cache) — implement in sub-spec 07 (orchestrator) once the runtime path is solid.
- Quality assessment (auto-discard low-quality recolors). v1 trusts Gemini + RVM; manual review of the cache directory is the QA path.
