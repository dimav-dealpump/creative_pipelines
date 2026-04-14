# Alignment Phase 2d — Narration rewrite loop

**Date:** 2026-04-14
**Branch:** `feature/alignment-eval-harness`
**Prior work:** Phase 2a (segment_id, shot-plan alternatives, L2 89.1), Phase 2b (PipelineTier toggle), Phase 2c (UI badges, `rewritten_segments: set[int]` on `SegmentAssets`, `needs_review` indicator)
**Full Phase 2 roadmap:** memory `project_alignment_phase2_roadmap.md`

## Goal

When the library cannot serve a narration segment adequately, rewrite that segment's narration to match what the library *can* show — then regenerate TTS and re-plan shots for that segment only. This is the biggest remaining lever for alignment quality: instead of accepting a bad visual match, the pipeline changes the narration to one the library can serve well.

## Background

Phase 2a introduced stable `segment_id` on `ScriptSegment`, which makes it safe to replace one segment's text without invalidating the rest of the shot plan. Phase 2c added `rewritten_segments: set[int] | None` to `SegmentAssets` (schema only, populated `None` until 2d) and the `needs_review` indicator used when a segment's judge score stays low after all attempts. Phase 2d is the first phase that writes back to the narration layer of the pipeline.

The current failure path for a segment with no acceptable library match is a `ValueError("ShotPlan path picked 0 clips …")` raised inside `_select_for_shot_plan`. That exception propagates to the UI as a hard crash. Phase 2d converts this into a recoverable event: catch the failure, ask an LLM to rewrite the narration with reference to the available library clips, regenerate TTS for the full script, rebuild the shot plan for the affected segment, and retry selection.

## Architecture

Four layers:

1. **Trigger detection.** `_select_for_shot_plan` already raises a `ValueError` when all shots yield no asset (hard failure). A new named exception `ZeroClipsError` wraps the failing segment's `segment_id` so the orchestrator can target the rewrite precisely. A soft-failure path (judge score below a settings threshold) is added as a second, gated trigger.

2. **Rewrite LLM call.** A new module `src/pipeline/narration_rewriter.py` holds the `NarrationRewriter` class. Its prompt lives in `prompts/narration_rewriter.md`. Input: original narration, the failed shot's visual queries, a top-K menu of retrievable library clips (from the embedding search that ran before the hard failure), brief goal/tone, and the segment's `target_duration`. Output: `{"rewritten_text": "...", "rationale": "..."}`.

3. **TTS and shot-plan refresh.** After rewriting one segment, the full voiceover is regenerated from the updated script (segment-level splice deferred to Phase 2e). `ShotPlanner.plan_brief` is re-called for the affected segment only; the other segments' shot-plan entries are preserved unchanged.

4. **Orchestration loop.** A new private method `PipelineRunner._attempt_aligned_selection` wraps the existing `plan_shots → select_assets` calls, catches `ZeroClipsError`, rewrites and reruns, and enforces a hard cap of two rewrite attempts per segment.

## Components

### `ZeroClipsError` (`src/pipeline/asset_selector.py`)

Replace the raw `ValueError` at the end of `_select_for_shot_plan` with a typed exception that carries the failing segment's identity:

```python
class ZeroClipsError(ValueError):
    """Raised when the shot-plan path picks 0 clips for a segment."""
    def __init__(self, segment_id: str, segment_text: str) -> None:
        super().__init__(
            f"ShotPlan path picked 0 clips for segment '{segment_text[:40]}'"
        )
        self.segment_id = segment_id
        self.segment_text = segment_text
```

This is a subclass of `ValueError` so existing `except ValueError` blocks continue to catch it without modification. The `segment_id` attribute lets the orchestrator rewrite the correct segment without scanning the entire `segments` list.

### `SegmentAssets` additions (`src/pipeline/asset_selector.py`)

Phase 2c added `rewritten_segments: set[int] | None = None`. Phase 2d adds two more fields:

```python
@dataclass
class SegmentAssets:
    ...  # existing fields
    rewritten_segments: set[int] | None = None     # Phase 2c schema; populated by Phase 2d
    original_narration: str | None = None          # Phase 2d: original text before rewrite
    needs_review: bool = False                     # Phase 2d: set when all rewrites exhausted
```

`original_narration` is set by the orchestrator on the `SegmentAssets` produced after a successful rewrite, so Phase 2c can show a tooltip diff. `needs_review` is set on the final `SegmentAssets` for a segment that exhausted all rewrite attempts and still has low judge confidence, matching the indicator contract defined in Phase 2c.

### `NarrationRewriter` (`src/pipeline/narration_rewriter.py`)

A new module. Single class, thin wrapper around `GeminiProvider.call`:

```python
@dataclass
class RewriteResult:
    rewritten_text: str
    rationale: str

class NarrationRewriter:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self._llm = llm_provider
        self._system_prompt = Path("prompts/narration_rewriter.md").read_text(encoding="utf-8")
        self.total_cost_usd = 0.0

    def rewrite(
        self,
        original_text: str,
        failed_visual_queries: list[str],
        available_clips: list[dict],   # [{"caption": str, "content_score": float}]
        brief_goal: str,
        target_duration: float,
    ) -> RewriteResult:
        ...
```

`available_clips` is the top-K list (up to 8) returned by the SigLIP retrieval step that ran before the `ZeroClipsError`, each entry carrying the asset's caption/tags and its content similarity score. This gives the LLM a concrete inventory menu to write toward.

`brief_goal` is the concatenation of `CreativeBrief.hook_text` and `CreativeBrief.creative_direction` — both are in scope at orchestration time. It stays under ~200 tokens to keep the prompt cheap.

`target_duration` is the segment's `target_duration` (real TTS seconds from Phase 2a's voiceover mapping). The prompt instructs the LLM to produce a rewrite that fits within ±15% of this value. The returned `rewritten_text` is post-validated: if `len(rewritten_text.split()) / len(original_text.split()) > 1.2` (rough word-count proxy), the rewrite is rejected and `None` is returned.

Response parsing: strict JSON via `GeminiProvider.call` (`response_mime_type="application/json"` is already set in `GeminiProvider`). On `json.JSONDecodeError`, `KeyError`, or missing `rewritten_text`, `rewrite` returns `None` (no retry — the caller logs a warning and keeps the original narration).

### `prompts/narration_rewriter.md`

New prompt file. Structure:

```
# Role
You are a creative copywriter for short-form social ads. Your job is to rewrite
ONE narration line so that a video library of stock clips can illustrate it.

# Task
Given:
- original_narration: the current script line
- failed_queries: the visual description that found nothing
- available_clips: a menu of clips the library CAN serve (with captions)
- brief_goal: what this ad is trying to achieve and its tone
- target_duration_sec: how long this segment of audio should be (~words)

Write a new narration line that:
1. Preserves the ad's intent (same product, same benefit claim)
2. Refers to something visually concrete that appears in available_clips
3. Fits within ±15% of the original word count
4. Does NOT rewrite hook lines or CTA lines (caller enforces this guard)
5. Does NOT introduce new product claims or brand names

# Output
Return strict JSON only:
{"rewritten_text": "...", "rationale": "one sentence"}
```

The prompt is intentionally short (~200 tokens system). The user turn is structured JSON.

### `Settings` additions (`src/config.py`)

```python
rewrite_soft_threshold: float | None = None   # None = disabled; soft-failure rewrite gate
MAX_REWRITE_ATTEMPTS: int = 2                 # hard cap per segment
```

`rewrite_soft_threshold` is `float | None`. When `None` (the default), only hard failures (ZeroClipsError) trigger a rewrite. When set (e.g., `0.5`), segments whose best judge score after selection is below this value also trigger a rewrite attempt. This is the Phase 2e tuning surface; for Phase 2d, the default is `None` and the soft path is not exercised. The soft threshold does not need to equal `judge_review_threshold` (the Phase 2c display threshold).

### `_attempt_aligned_selection` (`src/ui/pipeline_runner.py`)

New private method on `PipelineRunner`. This is the orchestration loop:

```python
MAX_REWRITE_ATTEMPTS = 2  # module-level constant

def _attempt_aligned_selection(
    self,
    processed: ProcessedBrief,
    voiceover_result: VoiceoverResult,
    brief: CreativeBrief,
    attempt_count: int = 0,
) -> tuple[SelectionResult, VoiceoverResult, ProcessedBrief]:
    """Try plan_shots → select_assets. On ZeroClipsError or soft failure, rewrite
    the failing segment and retry. Capped at MAX_REWRITE_ATTEMPTS total rewrites."""
    ...
```

**Algorithm:**

```
attempt = 0
total_rewrites_this_run = 0
current_processed = processed
current_vo = voiceover_result

while True:
    shot_plan = self.plan_shots(current_processed, current_vo)
    try:
        selection = self.select_assets(
            current_processed.segments,
            style_config_from_brief(brief),
            shot_plan=shot_plan,
        )
    except ZeroClipsError as e:
        if total_rewrites_this_run >= MAX_REWRITE_ATTEMPTS:
            # All attempts exhausted — run without shot plan, mark needs_review
            selection = self.select_assets(
                current_processed.segments,
                style_config_from_brief(brief),
                shot_plan=None,     # fall back to segment-level selection
            )
            sa = _find_segment_assets(selection, e.segment_id)
            sa.needs_review = True
            return selection, current_vo, current_processed

        # Hard failure: rewrite the segment
        new_text = self._rewrite_segment(
            segment_id=e.segment_id,
            processed=current_processed,
            brief=brief,
        )
        if new_text is None:
            # Rewriter also failed — fall back immediately
            selection = self.select_assets(...)   # same fallback as above
            sa = _find_segment_assets(selection, e.segment_id)
            sa.needs_review = True
            return selection, current_vo, current_processed

        current_processed = _replace_segment_text(current_processed, e.segment_id, new_text)
        current_vo = self._regenerate_voiceover(current_processed, brief)
        total_rewrites_this_run += 1
        continue    # retry full selection with new script

    # Selection succeeded. Check soft-failure gate (if enabled).
    if settings.rewrite_soft_threshold is not None:
        low_segs = _find_low_score_segments(
            selection, threshold=settings.rewrite_soft_threshold
        )
        uninit_rewrites = [s for s in low_segs if total_rewrites_this_run < MAX_REWRITE_ATTEMPTS]
        if uninit_rewrites and total_rewrites_this_run < MAX_REWRITE_ATTEMPTS:
            seg_id = uninit_rewrites[0]     # one at a time
            new_text = self._rewrite_segment(seg_id, current_processed, brief)
            if new_text is not None:
                current_processed = _replace_segment_text(current_processed, seg_id, new_text)
                current_vo = self._regenerate_voiceover(current_processed, brief)
                total_rewrites_this_run += 1
                continue
    break

# Annotate rewritten segments on SegmentAssets
_annotate_rewrites(selection, current_processed, processed)
return selection, current_vo, current_processed
```

`_rewrite_segment` is a private helper on `PipelineRunner` that instantiates `NarrationRewriter` with the existing `GeminiProvider` (same model as `ShotPlanner`), fetches the top-K candidates for the failing segment via `AssetSelector._fetch_candidates` (to build the `available_clips` menu), and calls `rewriter.rewrite(...)`.

`_regenerate_voiceover` calls `VoiceoverGenerator.generate` with the full updated script text (all segments joined in order, same voice/model parameters as the original call). This is ~30s per regeneration. The original `voiceover_result` is discarded; the updated one replaces it for the remainder of the run.

`_annotate_rewrites` compares `current_processed.segments` to the original `processed.segments` by `segment_id`; any segment whose `segment_text` changed is added to a `rewritten_segments: set[int]` (using the segment's positional index in the final `SelectionResult.segment_assets`) and `original_narration` is set on the corresponding `SegmentAssets`.

### Segment identity preservation

The rewritten segment keeps its `segment_id` (UUID from Phase 2a). Only `segment_text` and `visual_search_queries` (regenerated by `BriefProcessor` in the re-parse, or recomputed by `ShotPlanner`) change. `ShotPlan.shots_by_segment[segment_id]` is repopulated on the next `plan_brief` call because the inner loop re-keys by `segment_id`. No other segment's shot-plan entry is touched.

`_replace_segment_text` is a pure function that returns a new `ProcessedBrief` with the target segment's text replaced. It preserves `segment_id` and all other fields:

```python
def _replace_segment_text(
    processed: ProcessedBrief, segment_id: str, new_text: str
) -> ProcessedBrief:
    new_segments = [
        dataclasses.replace(s, segment_text=new_text) if s.segment_id == segment_id else s
        for s in processed.segments
    ]
    return dataclasses.replace(processed, segments=new_segments)
```

`visual_search_queries` on the replaced segment are intentionally left as-is (they were generated from the old narration text). The `ShotPlanner` regenerates per-shot `visual_queries` from the new narration text as part of the next `plan_brief` call, so the stale segment-level queries are never used for retrieval in the shot-plan path. If the segment falls back to `_select_for_segment` (no shots), the stale queries would be used — but a segment that triggers Phase 2d is always in the shot-plan path, so this edge case does not arise in practice. Documented in the implementation notes.

### Cost telemetry

`PipelineRunner` accumulates rewrite cost alongside judge cost:

```python
self.total_rewrite_cost_usd: float = 0.0
```

`_rewrite_segment` adds `narration_rewriter.total_cost_usd` after each call. The existing `AssetSelector.vision_judge.total_cost_usd` is already exposed. Both are logged at INFO when the run completes:

```python
logger.info(
    "Run complete: judge_cost=%.4f USD, rewrite_cost=%.4f USD, rewrites=%d",
    self.asset_selector.vision_judge.total_cost_usd if self.asset_selector.vision_judge else 0.0,
    self.total_rewrite_cost_usd,
    total_rewrites_this_run,
)
```

This is visible in the application log and is sufficient for Phase 2d telemetry. A structured `eval_trace` field (as described in the original alignment spec) is deferred to Phase 2e.

### Orchestration entry point

`_attempt_aligned_selection` is called by the existing generate flow in `src/ui/views/generate.py` (or wherever `plan_shots` and `select_assets` are currently called in sequence). The call site changes from:

```python
shot_plan = runner.plan_shots(processed, voiceover_result)
selection = runner.select_assets(segments, style_config, shot_plan=shot_plan)
```

to:

```python
selection, voiceover_result, processed = runner._attempt_aligned_selection(
    processed, voiceover_result, brief
)
```

The method is only called when `runner.tier == PipelineTier.ALIGNED`. Fast tier: unchanged, `plan_shots` and `select_assets` are not called.

## Data flow

```
PipelineRunner (ALIGNED tier)
  generate_voiceover(processed, brief)          → VoiceoverResult
  _attempt_aligned_selection(processed, vo, brief):
    plan_shots(processed, vo)                   → ShotPlan
    select_assets(segments, style, shot_plan)
      └─ ZeroClipsError(segment_id="abc")
    _rewrite_segment("abc", processed, brief)
      └─ _fetch_candidates(segment)             → top-K available_clips
      └─ NarrationRewriter.rewrite(...)         → "new narration text"
    _replace_segment_text(processed, "abc", "new narration text")
    _regenerate_voiceover(updated_processed)    → new VoiceoverResult
    plan_shots(updated_processed, new_vo)       → new ShotPlan
    select_assets(updated_segments, style, new_shot_plan)
      └─ success
    _annotate_rewrites(selection, updated, original)
      └─ sa.rewritten_segments = {2}
      └─ sa.original_narration = "old text"
  return selection, new_vo, updated_processed

UI Step 3 (Phase 2c):
  segment header shows "🔄 Rewritten" badge
  hover tooltip shows original vs rewritten narration
```

## Error handling

- **`ZeroClipsError` with `total_rewrites_this_run >= MAX_REWRITE_ATTEMPTS`:** fall back to `_select_for_segment` (no shot plan) for that segment and set `needs_review=True`. The pipeline completes; the user sees the warning badge from Phase 2c.
- **`NarrationRewriter.rewrite` returns `None`** (JSON parse failure or word-count rejection): same fallback as above — `needs_review=True`, no rewrite applied, original narration ships.
- **`_regenerate_voiceover` raises** (TTS API error): propagate up to the existing error handling in the generate flow. No partial state is committed. The user sees a generate error and can retry.
- **Soft threshold triggers but `_rewrite_segment` returns `None`:** skip the soft-failure rewrite for that segment and continue with the current selection. `needs_review=True` is set if the score remains below `judge_review_threshold` (Phase 2c's display threshold, a separate field).
- **Hook or CTA segment raises `ZeroClipsError`:** this is a library gap for the most constrained segments. The `_rewrite_segment` helper must refuse to rewrite hook or CTA segments (guard: `if seg.segment_type != "body": return None`). Fall back directly to `needs_review=True` without attempting a rewrite.

## Testing

### Unit tests

- `tests/pipeline/test_narration_rewriter.py::test_prompt_renders_all_inputs` — build the rewriter with a mock LLM, call `rewrite(...)`, assert the user prompt JSON contains `original_text`, `failed_queries`, `available_clips`, `brief_goal`, `target_duration`.
- `tests/pipeline/test_narration_rewriter.py::test_well_formed_response_parsed` — mock LLM returns valid JSON; assert `RewriteResult.rewritten_text` equals the returned value.
- `tests/pipeline/test_narration_rewriter.py::test_malformed_json_returns_none` — mock LLM returns `"not json"`; assert `rewrite(...)` returns `None`.
- `tests/pipeline/test_narration_rewriter.py::test_word_count_rejection` — mock LLM returns a text 30% longer than original; assert returns `None`.
- `tests/pipeline/test_narration_rewriter.py::test_missing_key_returns_none` — mock LLM returns `{"rationale": "..."}` with no `rewritten_text`; assert returns `None`.
- `tests/pipeline/test_asset_selector.py::test_zero_clips_error_carries_segment_id` — build a `_select_for_shot_plan` scenario where all shots return `None`; assert `ZeroClipsError.segment_id` matches the segment's UUID.
- `tests/ui/test_attempt_aligned_selection.py::test_max_attempts_guard` — mock `select_assets` to always raise `ZeroClipsError`; assert `_attempt_aligned_selection` exits after `MAX_REWRITE_ATTEMPTS` rewrites and returns a selection with `needs_review=True`.
- `tests/ui/test_attempt_aligned_selection.py::test_rewriter_none_falls_back_immediately` — mock `select_assets` to raise `ZeroClipsError` once and `_rewrite_segment` to return `None`; assert fallback fires on the first attempt without reaching `MAX_REWRITE_ATTEMPTS`.
- `tests/ui/test_attempt_aligned_selection.py::test_hook_segment_not_rewritten` — `ZeroClipsError` for a hook segment; assert `_rewrite_segment` returns `None` (guard fires) and `needs_review=True` is set.

### Integration tests

- `tests/pipeline/test_rewrite_loop_integration.py::test_rewrite_fires_on_zero_clips` — fake `AssetDatabase` returns clips for all segments except one; `_attempt_aligned_selection` detects `ZeroClipsError`, rewrites, regenerates TTS (mocked), re-selects; assert final `selection.segment_assets[i].rewritten_segments` contains the affected segment index and `original_narration` is set.
- `tests/pipeline/test_rewrite_loop_integration.py::test_rewrite_failure_sets_needs_review` — rewriter mock returns `None` on every call; assert all rewrite attempts exhaust and the affected `SegmentAssets.needs_review` is `True`.

### Regression guard

Full harness rerun after landing:

```
PYTHONPATH=. .venv/bin/python scripts/eval_alignment.py \
    --variant aligned_v1 \
    --out reports/phase2d-regression-2026-04-14
```

Acceptance: L2 overall ≥ 89 (no regression from Phase 2a's 89.1).

## Out of scope (explicit)

- **Partial TTS splicing.** Full voiceover regeneration is used in Phase 2d. Per-segment audio splice (ffmpeg concat with crossfade) is Phase 2e. Documented in `_regenerate_voiceover` as a `# TODO Phase 2e` comment.
- **Soft-threshold tuning.** `settings.rewrite_soft_threshold` exists and the code path is implemented, but the default is `None` (disabled). Choosing and validating a threshold is Phase 2e work.
- **UI diff view.** Phase 2c renders the `🔄 Rewritten` badge and `original_narration` tooltip. A full side-by-side diff widget is Phase 2e.
- **Automatic rollback on failed rewrite.** If the rewritten version also fails the judge, the segment ships with `needs_review=True` and the best-available clips. No rollback to original narration is attempted; the user decides in Step 3.
- **Rewrite caching across runs.** Every pipeline run is stateless; rewrites are not stored or reused. Caching is a Phase 2e optimization.
- **Multi-segment rewrites in one LLM call.** Each failing segment gets its own rewrite call. Batching is a Phase 2e optimization.
- **Rewriting based on style mismatch alone.** Only semantic/content failure (ZeroClipsError, or soft judge score below threshold) triggers a rewrite. Style coherence failures do not trigger rewrites.

## Success criteria

1. `ZeroClipsError` is raised (not plain `ValueError`) when the shot-plan path picks 0 clips; it carries `segment_id`.
2. `_attempt_aligned_selection` exists on `PipelineRunner`, is called only in ALIGNED tier, and is capped at `MAX_REWRITE_ATTEMPTS = 2` rewrites per run.
3. A brief where one segment has no library match sees a rewrite fire, `segment_text` changes, and final selection succeeds without `needs_review=True`.
4. If both rewrite attempts fail or the rewriter returns `None`, the segment ships with `needs_review=True` and the pipeline completes (no crash).
5. Hook and CTA segments are never rewritten (guard enforced, test-covered).
6. `SegmentAssets.rewritten_segments` (the Phase 2c field) is populated with the positional index of each rewritten segment; `original_narration` is set on those `SegmentAssets`.
7. `total_rewrite_cost_usd` is logged at INFO at run completion.
8. Fast tier is completely unchanged; all 640+ existing tests pass.
9. L2 overall ≥ 89 on the alignment harness after Phase 2d lands.
10. `settings.rewrite_soft_threshold = None` (disabled) by default; no soft-failure rewrite fires unless explicitly configured.
