# TODO: Frozen frame in aligned mode — COMPLETE

## Status (2026-04-17)

**Code fix:** ✅ implemented + unit/integration tests passing
**End-to-end render validation:** ✅ confirmed — aligned-mode render produced pre_audio 53.05s vs voiceover 52.88s → **0.17s gap** (target was ≤ 0.2s; was 3.94s before the fix). See intermediate `output/.intermediates/20260417_134503_7z92/`.

## What was wrong

Aligned-mode renders ended with a ~3.94s frozen last frame (voiceover continued over a held still). Concrete measurement from intermediate `output/.intermediates/20260417_061811_7txh/`:

| File | Duration |
|---|---|
| `pre_audio.mp4` (composed video) | 46.30s |
| `voiceover.mp3` | 50.24s |
| → composed video was **3.94s short** | tpad froze last frame |

## Root cause

`_select_for_shot_plan` in `src/pipeline/asset_selector.py` silently dropped up to `MIN_FILL_DURATION` (0.3s) per shot. The fill loop terminates when `remaining < MIN_FILL_DURATION`, but in that case the *last picked clip already used its full source duration* — so no clip in `shot_results` had headroom to extend. The residual was just lost. Across 8–13 shots, this compounded to multi-second tpad freezes.

## Fix shipped

`src/pipeline/asset_selector.py:_select_for_shot_plan` now adds a **tail-filler** pass: when `0 < remaining < MIN_FILL_DURATION` and `shot_results` is non-empty, pick the next-best unused candidate with `clip_dur >= remaining` and use it for exactly `remaining` seconds. A 0.2s visual blip beats a 4-second freeze.

Tail-filler block placed after both the main fill loop and the re-query branch, so any sub-MIN_FILL_DURATION residual from either path is absorbed.

If no unused candidate has the required duration (rare), a warning is logged: "Shot %d has %.2fs unabsorbed residual (no unused candidate fits)".

## Tests

- `tests/pipeline/test_asset_selector_per_shot.py::test_multi_clip_fill_small_residual_absorbed_by_tail_filler` — single shot 2.2s with two 2.0s assets → primary (2.0) + tail-filler (0.2)
- `tests/pipeline/test_asset_selector_per_shot.py::test_multi_shot_residuals_each_absorbed_by_tail_filler` — 3 shots × 2.2s, 6 assets → no cumulative drift
- `tests/pipeline/test_asset_selector_per_shot.py::test_production_scale_13_shots_no_cumulative_drift` — 13 shots, simulates the actual bug magnitude (~2.6s would-be drift)

All 13 tests in the per-shot suite pass. Full test suite: 777 passed, 48 skipped, 0 failed.

## End-to-end validation (pending)

Need to run a real aligned-mode render and probe the new `pre_audio.mp4` vs `voiceover.mp3`. Steps:

1. Render an aligned brief end-to-end (e.g. via `eval/alignment/runner.py` with `eval/alignment/amazon_ugc_brief.yaml`, or any UI/CLI flow that exercises `shot_plan`).
2. Probe durations:
   ```bash
   ffprobe -v quiet -show_entries format=duration -print_format json output/.intermediates/<latest>/pre_audio.mp4
   ffprobe -v quiet -show_entries format=duration -print_format json output/.intermediates/<latest>/voiceover.mp3
   ```
3. Expected: gap ≤ 0.2s (down from 3.94s).
4. Visually: open the output mp4, scrub to the end. No held-still frame during the final seconds of voiceover.

If the gap is still > 0.2s, the secondary contributors documented below take over and need a follow-up.

## Secondary contributors (still unaddressed, smaller magnitude)

These were identified during the investigation but are not the primary cause of the observed 3.94s freeze:

1. **`_prepare_clips` overlap_budget proportional to `segment.target_duration` rather than actual `sum(spec.duration_sec)`.** When shots had unfilled gaps (now mostly addressed by the tail-filler), the budget distribution undercompensates xfade overlap.
2. **`_normalize_clip` re-encode loss.** Existing diagnostic warns when >0.1s. Cumulative effect across 10+ clips is small (<0.5s) but compounds.
3. **No final "did sum(clip_dur) hit segment.target_duration?" probe** in `_prepare_clips`. Anything that escapes the per-shot fix silently lands in tpad.

Address these in a follow-up if end-to-end gap > 0.2s.

## Files changed

- `src/pipeline/asset_selector.py` — added tail-filler block in `_select_for_shot_plan` (~lines 805–838)
- `tests/pipeline/test_asset_selector_per_shot.py` — flipped `test_multi_clip_fill_small_residual_absorbed` → `..._by_tail_filler`; added `test_multi_shot_residuals_each_absorbed_by_tail_filler` and `test_production_scale_13_shots_no_cumulative_drift`
