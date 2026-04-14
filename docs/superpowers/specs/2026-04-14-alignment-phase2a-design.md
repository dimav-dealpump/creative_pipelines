# Alignment Phase 2a — Segment identity + Scene replacement in aligned path

**Date:** 2026-04-14
**Branch:** `feature/alignment-eval-harness`
**Prior work:** Phase 0 baseline, Phase 1 shot-plan retrieval, Phase 1.5 VisionJudge fixes (L2 overall 74.0 → 83.7)
**Full Phase 2 roadmap:** memory `project_alignment_phase2_roadmap.md`

## Goal

Make the aligned path (`enable_shot_planner=True` + `enable_vision_judge=True`) safe to run in production. Today it breaks two things: step-3 scene replacement in the UI emits empty alternatives, and style anchors are silently discarded. It also has a latent correctness bug in how shot plans are keyed to segments. This phase fixes all three, plus tightens ShotPlanner input validation.

## Background

Phase 1.5 delivered a working aligned pipeline end-to-end, but gated the whole thing behind feature flags. Three things kept it from being usable in production:

1. **C3 — `ShotPlan` keyed by integer segment position.** `ShotPlan.shots_by_segment: dict[int, list[Shot]]` uses the segment's position in `ProcessedBrief.segments`. Any operation that reorders or replaces segments (Phase 2d rewrite loop, a hypothetical UI that adds/removes segments) silently breaks the lookup. Today nothing triggers it, but Phase 2d will. Must fix first.

2. **I2 — `_select_all_shot_plan` hardcodes `style_anchor=None, anchor_mode="none"`.** Production UI integration with `reference_clip`, `first_clip`, or `average` style modes silently loses styling. The user would not see an error, just worse style coherence than in the non-aligned path.

3. **D — Scene replacement emits no alternatives.** `_select_for_shot_plan` sets `alternatives=[]`, so the step-3 "Replace this clip" UI panel shows an empty list and the user can't swap a bad pick. The aligned path is unusable for the one interaction that matters most when the pipeline makes a questionable choice.

4. **I1 — ShotPlanner input validation gaps.** `COVERAGE_TOLERANCE_SEC = 0.05` catches only end-to-end coverage. Non-monotonic starts, negative durations, empty `visual_queries`, missing JSON keys, and `segment_duration <= 0` all either silently succeed or blow up deep in asset retrieval. Cheap to fix while we're already in that file.

All four touch the same three files (`shot_planner.py`, `asset_selector.py`, `brief_processor.py`) and ship as one coherent change.

## Architecture

Three layered changes:

1. **Segment identity layer.** Add `segment_id: str` (UUID4 default factory) to `ScriptSegment`. Re-key `ShotPlan.shots_by_segment` from `dict[int, list[Shot]]` → `dict[str, list[Shot]]`. Every call site that looks up shots by segment position changes to look up by `seg.segment_id`. The LLM-parsed JSON from BriefProcessor does not carry segment_id — it is always generated locally.

2. **Style anchor plumbing.** `_select_all_shot_plan` resolves the style anchor at the top (the same way `_select_all_first_clip` / `_select_all_reference_clip` do) and passes it down to each `_select_for_shot_plan` → `_select_for_shot` call. The `SelectionResult.anchor_mode` returned reflects the actual mode used, not hardcoded "none".

3. **Alternatives + shot-aware replacement.** `_select_for_shot` returns its runner-up candidates (up to 5) alongside the winner. `_select_for_shot_plan` stores these per-clip in `SegmentAssets.alternatives` / `per_alternative_content_scores` / `per_alternative_style_scores`. A new field `SegmentAssets.shots: list[Shot] | None` holds the originating Shot for each clip slot — `None` when the segment fell back to `_select_for_segment` (no shots in the plan). `replace_clip_in_selection` branches on `sa.shots[clip_index] is not None`: if set, it recomputes the trim_spec using that shot's duration and the new asset's anchor_ts; otherwise it uses the existing code path unchanged.

## Components

### `ScriptSegment` (`src/pipeline/brief_processor.py:178`)

Add a single field:

```python
@dataclass
class ScriptSegment:
    segment_text: str
    segment_type: SegmentType
    target_duration: float
    visual_search_queries: list[str]
    visual_style_hint: str
    segment_id: str = field(default_factory=lambda: str(uuid4()))
```

`uuid4` import added at top of file. No other changes to the class. Default factory means existing test constructors that pass the other five fields positionally or by keyword still work — every `ScriptSegment(...)` call gets a fresh UUID automatically.

### `ShotPlan` (`src/pipeline/shot_planner.py`)

Change the key type and the accessor signature:

```python
@dataclass
class ShotPlan:
    shots_by_segment: dict[str, list[Shot]]  # keyed by ScriptSegment.segment_id

    def shots_for_segment(self, segment_id: str) -> list[Shot]:
        return self.shots_by_segment.get(segment_id, [])

    def total_shots(self) -> int:
        return sum(len(s) for s in self.shots_by_segment.values())
```

### `ShotPlanner.plan_brief` (`src/pipeline/shot_planner.py`)

Iterates segments and builds the plan keyed by `seg.segment_id`:

```python
def plan_brief(self, processed_brief, voiceover_result) -> ShotPlan:
    shots_by_segment: dict[str, list[Shot]] = {}
    for seg, words, seg_duration in segments_with_timing:
        shots = self.plan_segment(seg, words, seg_duration)
        shots_by_segment[seg.segment_id] = shots
    return ShotPlan(shots_by_segment=shots_by_segment)
```

### ShotPlanner validation (I1)

Inside `plan_segment`, before returning:

- If `segment_duration <= 0`: raise `ValueError("segment_duration must be > 0")`
- If any shot has `end_sec <= start_sec`: raise `ValueError(f"shot {i} has non-positive duration")`
- If shot starts are not monotonically non-decreasing: raise `ValueError("shot starts must be monotonic")`
- If any shot has empty `visual_queries`: raise `ValueError(f"shot {i} has no visual_queries")`
- In JSON parsing: if any shot dict is missing required keys (`start_sec`, `end_sec`, `narration_excerpt`, `visual_queries`): raise `ValueError(f"shot {i} missing key {k}")`

All raised before the existing coverage check runs.

### `SegmentAssets` (`src/pipeline/asset_selector.py:44`)

Add one field:

```python
@dataclass
class SegmentAssets:
    ...  # existing fields
    shots: list[Shot] | None = None  # Phase 2a: originating Shot per clip slot
```

`None` means "this segment was not selected via the shot-plan path" — `replace_clip_in_selection` uses this as the branch signal. When set, `len(shots) == len(assets)`.

### `_select_for_shot` (`src/pipeline/asset_selector.py:398`)

Signature extends to return runner-ups:

```python
def _select_for_shot(...) -> tuple[
    AssetRecord | None,      # best
    float,                   # content_score
    float,                   # style_score
    float | None,            # anchor_ts
    float | None,            # judge_score
    list[AssetRecord],       # alternatives (runner-ups, up to 5)
    list[float],             # alt content scores
    list[float],             # alt style scores
]:
```

After the existing scoring + optional judge reranking, take up to 5 runner-up assets from the already-scored list (excluding the winner and anything in `already_used`). Recompute content/style scores for each using the existing per-asset scoring. Return them alongside the winner.

### `_select_for_shot_plan` (`src/pipeline/asset_selector.py:336`)

Accepts `style_anchor` (from the caller) instead of forcing `None`. Populates the alternatives-related fields and the new `shots` field:

```python
def _select_for_shot_plan(
    self,
    segment, shots, database, embedding_service,
    style_anchor,               # now plumbed through
    style_consistency,
    selected_asset_ids,
    tags=None,
) -> SegmentAssets:
    picked, trim_specs = [], []
    used = set(selected_asset_ids)
    per_content, per_style, per_judge = [], [], []
    per_shot_for_picked: list[Shot] = []
    alternatives_per_slot: list[list[AssetRecord]] = []
    alt_content_per_slot: list[list[float]] = []
    alt_style_per_slot: list[list[float]] = []

    for shot in shots:
        (asset, content, style, anchor_ts, judge, alts, alt_cs, alt_ss) = \
            self._select_for_shot(
                shot=shot, ..., style_anchor=style_anchor, ..., already_used=used,
            )
        if asset is None:
            continue
        used.add(asset.id)
        picked.append(asset)
        per_shot_for_picked.append(shot)
        alternatives_per_slot.append(alts)
        alt_content_per_slot.append(alt_cs)
        alt_style_per_slot.append(alt_ss)
        # ... existing trim_specs + score append ...

    # ... existing empty-pick guard ...

    return SegmentAssets(
        ...,
        alternatives=alternatives_per_slot,
        per_alternative_content_scores=alt_content_per_slot,
        per_alternative_style_scores=alt_style_per_slot,
        shots=per_shot_for_picked,
    )
```

### `_select_all_shot_plan` (`src/pipeline/asset_selector.py:288`)

Resolves style anchor at the top and passes it down. Mirrors the logic from the existing anchor-mode dispatchers (`_select_all_first_clip`, `_select_all_reference_clip`, `_select_all_average`). The fallback path (segment with no shots) continues to go through `_select_for_segment`, but with the resolved style anchor instead of `None`. `SelectionResult.anchor_mode` is set to whatever mode was resolved (`first_clip`, `reference_clip`, `average`, or `none` if the style config truly disables anchoring).

### `replace_clip_in_selection` (`src/ui/pipeline_runner.py:205`)

Branches on shot-plan provenance:

```python
def replace_clip_in_selection(self, selection, segment_index, clip_index, new_asset, ...):
    sa = selection.segment_assets[segment_index]
    sa.assets[clip_index] = new_asset

    is_shot_plan_clip = sa.shots is not None and clip_index < len(sa.shots) and sa.shots[clip_index] is not None

    if is_shot_plan_clip:
        shot = sa.shots[clip_index]
        # Recompute anchor_ts for the new asset against shot.visual_queries
        # Recompute trim_spec: start clamped to keep shot.duration within asset bounds
        # (mirrors the logic in _select_for_shot)
        ...
    else:
        # Existing path: duration_override clamped to natural duration
        ...
```

The score recomputation and coherence recomputation (the last third of the existing function) stay unchanged. No VisionJudge re-run on replace — deferred to Phase 2c to keep the replacement interaction snappy. A user swapping five clips in a row does not want to wait on 5× Gemini round-trips.

### Step 3 UI (`src/ui/views/step3_helpers.py`)

**No changes required.** The alternatives tab already reads `sa.alternatives[clip_index]`, `sa.per_alternative_content_scores`, `sa.per_alternative_style_scores`. Populating those fields in the shot-plan path is enough to make the panel work. Visual badges for shot plan and judge scores are explicitly out of scope (Phase 2c).

## Data flow

```
BriefProcessor.run() → ProcessedBrief with [ScriptSegment(segment_id=uuid4())...]
  ↓
ShotPlanner.plan_brief() → ShotPlan(shots_by_segment={segment_id: [Shot...]})
  ↓
AssetSelector.select(shot_plan=...):
  _select_all_shot_plan(segments, shot_plan, style_config):
    resolve style_anchor from style_config.anchor_mode
    for seg in segments:
      shots = shot_plan.shots_for_segment(seg.segment_id)   # ← was seg_index
      if shots:
        sa = _select_for_shot_plan(seg, shots, style_anchor=...)
          for shot in shots:
            best, ..., alts, alt_cs, alt_ss = _select_for_shot(shot, style_anchor=...)
            sa.shots.append(shot)
            sa.alternatives.append(alts)
      else:
        sa = _select_for_segment(seg, style_anchor=...)
  ↓
UI step 3: user clicks Replace on clip_index → render_replacement_panel reads sa.alternatives[clip_index]
  ↓
User picks alternative → _do_replacement → runner.replace_clip_in_selection(selection, seg_index, clip_index, new_asset)
  → branches on sa.shots[clip_index] is not None
  → shot-plan path recomputes trim_spec from the originating Shot's duration
```

## Error handling

- **ShotPlanner validation errors** bubble up as `ValueError` to the pipeline runner. The pipeline runner already has a try/except around `plan_shots` from Phase 1 that logs and falls back to the non-aligned path when shot planning fails. Same behavior applies.
- **`_select_for_shot` returning `None`** (no valid asset for the shot) continues to skip that shot — the segment still has the clips that succeeded. The existing "picked 0 clips" guard in `_select_for_shot_plan` still raises for the pathological all-shots-failed case.
- **`replace_clip_in_selection` on a shot-plan clip when `sa.shots[clip_index]` is unexpectedly None** (mismatch between `assets` and `shots` list lengths) falls through to the non-shot-plan branch. Logged at WARN.
- **`ScriptSegment` constructed without a segment_id** uses the default factory — cannot happen by accident.

## Testing

### New unit tests

- `tests/pipeline/test_brief_processor.py::test_segment_id_unique_across_segments` — two `ScriptSegment()` calls produce different UUIDs
- `tests/pipeline/test_shot_planner.py::test_shot_plan_keyed_by_segment_id` — `ShotPlanner.plan_brief` output has keys equal to the input segments' `segment_id`s
- `tests/pipeline/test_shot_planner.py::test_rejects_non_monotonic_shots`
- `tests/pipeline/test_shot_planner.py::test_rejects_negative_duration`
- `tests/pipeline/test_shot_planner.py::test_rejects_empty_visual_queries`
- `tests/pipeline/test_shot_planner.py::test_rejects_missing_json_keys`
- `tests/pipeline/test_shot_planner.py::test_rejects_zero_segment_duration`
- `tests/pipeline/test_asset_selector_per_shot.py::test_shot_plan_populates_alternatives` — asserts each clip slot has non-empty `alternatives[i]`, matching `per_alternative_content_scores[i]` length
- `tests/pipeline/test_asset_selector_per_shot.py::test_shot_plan_stores_shots_on_segment_assets` — asserts `len(sa.shots) == len(sa.assets)` and each element is the originating Shot
- `tests/pipeline/test_asset_selector_per_shot.py::test_shot_plan_plumbs_style_anchor` — mock `_select_for_shot` to capture the style_anchor arg; assert it equals the one resolved from `style_config`, not `None`
- `tests/ui/test_pipeline_runner_replace.py::test_replace_clip_shot_plan_recomputes_trim_from_shot_duration` — build a SelectionResult with `sa.shots` set, call `replace_clip_in_selection`, assert the resulting `trim_spec.duration_sec` equals the original `shot.duration`
- `tests/ui/test_pipeline_runner_replace.py::test_replace_clip_non_shot_plan_uses_legacy_path` — `sa.shots=None`, assert behavior matches current baseline

### Integration test update

- `tests/pipeline/test_aligned_v1_integration.py` — extend existing test to:
  1. Assert `len(sa.shots) == len(sa.assets)` on each `SegmentAssets` produced
  2. Assert `sa.alternatives[0]` is non-empty for at least one clip slot
  3. Call `replace_clip_in_selection` on a shot-plan clip and assert the trim updates correctly

### Regression guard

- Full harness rerun: `PYTHONPATH=. .venv/bin/python scripts/eval_alignment.py --variant aligned_v1 --out reports/phase2a-regression-2026-04-14`
- Acceptance: L2 overall ≥ 83 (no regression from Phase 1.5's 83.7), recall@12 ≥ 0.70 (soft floor, L1 is smoke test only per Phase 2 roadmap), no new worst moments added

## Out of scope (explicitly)

Per Phase 2 roadmap in memory, deferred to later sub-phases:
- Tiered mode toggle (`--aligned` CLI + UI switch) → **Phase 2b**
- Step-3 UI badges for shot plan / judge verdicts / rewrite badges → **Phase 2c**
- Re-running VisionJudge on single-clip replacement → **Phase 2c** (wait until badges exist to show the new score)
- Narration rewrite loop → **Phase 2d**
- Re-labeling ground truth for Layer 1 → deferred; Layer 1 stays smoke-test-only
- Judge prompt tuning → deferred; accepted L2 83.7 as the phase bar
- Testing against briefs beyond Amazon UGC → deferred; needs new labeled sets
- Tech debt I4/I5/I8/N6/N8 → deferred; tracked in task list

## Success criteria

1. `ScriptSegment.segment_id` exists and is unique per instance
2. `ShotPlan.shots_by_segment` is keyed by segment_id (type-checked and test-covered)
3. `_select_all_shot_plan` passes a non-None style anchor when `style_config.anchor_mode != "none"`
4. `SegmentAssets.alternatives` is non-empty for shot-plan-selected clips
5. `SegmentAssets.shots` is set and aligned 1:1 with `SegmentAssets.assets` for shot-plan-selected segments
6. `replace_clip_in_selection` on a shot-plan clip recomputes trim_spec using the originating shot's duration
7. All existing 151 tests still pass
8. New unit + integration tests all pass
9. Harness rerun: L2 overall ≥ 83, no new worst moments, no regression
10. Feature flags still default to False — nothing in production changes until Phase 2b adds the toggle
