# Script-Aware Assembly — Design

**Date:** 2026-04-21
**Status:** Draft
**Related:** ADR-013 (Dense-Caption Hybrid Retrieval), Phase 2d soft-rewrite (`rewrite_soft_threshold`), memory `project_option_d_script_aware_tier.md`

## Goal

Give the pipeline an optional, pre-TTS rewrite loop that detects script segments
the library can't serve well and rewrites them toward concepts the library
*can* show — before we pay the TTS cost.

Orthogonal to `PipelineTier` (composable with FAST or ALIGNED). Off by default.
Zero behavior change until opted in.

## Context

ADR-013 (dense-caption hybrid retrieval) closed most of the unprepared-brief
gap: Findies TryOn gained +15 L2 / +14 action on average vs. pre-captions.
The remaining gap is whether the ScriptWriter actually steers toward library
concepts vs. writing freely and hoping retrieval finds a match.

Phase 2d's `rewrite_soft_threshold` is the half-built version: it rewrites
after VisionJudge scoring, which is ALIGNED-only and pays TTS cost on every
rewrite attempt. Script-aware assembly is the pre-TTS complement: it reads the
retrieval signal *before* rendering a single second of audio.

## Non-goals

- Full inventory-aware ScriptWriter (original Option D Stage A/B/C framing).
  That would rewrite the initial script generation; this spec rewrites after.
- Replacing or changing Phase 2d's post-judge soft-rewrite.
- New DB columns, migrations, or embedding models.
- Cross-segment awareness in the rewriter.
- Multi-pass rewrite per segment (one attempt, then accept).
- Caching rewrites across briefs.
- Rewriting toward a *specific* library concept — the rewriter sees only
  top-K captions of what retrieval almost-matched.

## Architecture

The coordinator lives between `BriefProcessor.process()` and TTS in
`PipelineRunner`. Gated by a new setting `enable_script_aware_rewrite`
(default `False`). When off, the pipeline is byte-identical to today for
both FAST and ALIGNED.

```
process brief → segments (LLM-estimated durations)
        │
        ├── [NEW] pre-TTS retrieval (estimated durations, coverage-only pass)
        │        │
        │        ├── evaluate_coverage() per segment
        │        │     Phase A: max(per_asset_content_scores) < threshold
        │        │     Phase B: + LLM judge on borderline (threshold ± band)
        │        │
        │        └── weak segment? one rewrite attempt, re-retrieve that
        │                          segment only, record RewriteDecision
        │
        ├── TTS (once, on final rewritten script)
        ├── retrieval (real durations) — existing path, unchanged
        ├── ALIGNED-only: VisionJudge + Phase 2d soft-rewrite, unchanged
        └── render
```

### Why pre-TTS retrieval twice (rejected: single pass with estimates)

Pipeline today calls TTS before retrieval so `AssetSelector.select()` can use
real per-segment durations for `duration_fit` scoring. Putting rewrite
pre-TTS means the coverage check must run on estimated durations.

We accept a cheap pre-TTS retrieval pass for the *coverage decision* and
keep the existing post-TTS retrieval for the *final clip picks*. Two
embedding searches per brief is negligible; it preserves today's "clips fit
real duration" guarantee for rendered output.

### Composition with tiers

- **FAST + script-aware:** pre-TTS rewrite loop runs, TTS, final retrieval,
  render. Adds the rewrite loop but no judge/shot planner.
- **ALIGNED + script-aware:** pre-TTS rewrite runs first, then ALIGNED's
  `_attempt_aligned_selection` runs on the already-rewritten script. Two
  independent rewrite stages on one render. No feedback between them.

### Key invariant

With `enable_script_aware_rewrite=False` both FAST and ALIGNED produce
byte-identical `SelectionResult` output to pre-feature behavior (regression
test pins this).

## Data model

### New settings in `src/config.py`

```python
enable_script_aware_rewrite: bool = False          # master toggle
script_aware_content_threshold: float = 0.18       # Phase A floor on max(per_asset_content_scores); calibrated from smoke (SigLIP sims cluster 0.12-0.22, not 0.4-0.8)
script_aware_max_rewrites: int = 5                 # global budget per brief (counts successful rewrites only; failures and drift-noops do not consume budget)
script_aware_judge_model: str = "gemini-2.5-flash" # Phase B only
script_aware_judge_band: float = 0.04              # Phase B: borderline = threshold ± band; narrow because score range itself is narrow
script_aware_max_judge_calls: int = 20             # Phase B: cap on judge LLM calls per brief
enable_script_aware_judge: bool = False            # Phase B toggle, ships off
```

### New dataclasses (`src/pipeline/script_aware_rewrite.py`)

```python
@dataclass
class RewriteDecision:
    segment_id: str
    original_text: str
    rewritten_text: str | None        # None = no rewrite (met threshold)
    original_max_score: float
    final_max_score: float
    top_k_captions: list[str]         # what the rewriter saw
    judge_verdict: str | None = None  # Phase B: "strong" | "weak" | None
    needs_review: bool = False        # post-rewrite still below threshold

@dataclass
class ScriptAwareRewriteResult:
    decisions: list[RewriteDecision]
    total_rewrites: int
    total_cost_usd: float              # sum of rewriter LLM + judge costs
    flagged_segment_ids: set[str]      # segments whose final_max < threshold;
                                       # caller propagates to SegmentAssets.needs_review
                                       # after post-TTS retrieval
```

### Reuse of existing types

- `SegmentAssets.needs_review` (already exists, populated by Phase 2d) is
  also set by this loop when a segment stays below threshold post-rewrite.
- No new column on `ScriptSegment`.

### New module boundary

Single file `src/pipeline/script_aware_rewrite.py`:

- `evaluate_coverage(selection, threshold, judge=None) -> list[SegmentVerdict]`
  Pure function, no side effects. Phase B: accepts an optional judge callable.
- `ScriptAwareRewriter` class — encapsulates LLM client + prompt load,
  analogous to `BriefProcessor`. Exposes `rewrite(segment_text, segment_type,
  top_k_captions, style_config) -> (new_text, new_queries, cost_usd)`.
- `run_script_aware_loop(processed, selector, rewriter, config) ->
  (ProcessedBrief, ScriptAwareRewriteResult)` — the coordinator called from
  `PipelineRunner`.

### New prompt file `prompts/script_aware_rewrite.md`

Inputs: `{original_segment}`, `{segment_type}` (hook/body/cta),
`{top_k_captions}` (5 captions, one per line), `{style_guidance}`,
`{character_hint}` (if `brief.character_id` is set).

Returns JSON:
```json
{"segment_text": "...", "visual_search_queries": ["...", "..."]}
```

Hard rules in prompt:
- Preserve segment_type intent (hook = attention-grab, cta = call-to-action).
- Character hint, if present, must be kept — don't rewrite characters out.
- New `visual_search_queries` must differ from the originals (drift guard).

## Loop mechanics

### Phase A (v1, ships on)

```
1. selection = asset_selector.select(processed.segments, ...)  # pre-TTS pass
2. for each sa in selection.segment_assets:
       segment_max = max(sa.per_asset_content_scores) if sa.per_asset_content_scores else 0.0
3. weak = [sa for sa where segment_max < script_aware_content_threshold]
4. weak.sort(key=segment_max)  # worst first
5. for sa in weak[:max_rewrites]:
       top_k_captions = ADR-013 caption_text of the first 5 picked clips in
                        sa.assets (i.e. what retrieval thought was the
                        library's best-available match for this segment)
       new_text, new_queries, cost = rewriter.rewrite(...)
       if new_queries == sa.segment.visual_search_queries:
           # rewriter drift guard — treat as no-op
           record decision, no re-retrieval
           continue
       processed.segments[i].segment_text = new_text
       processed.segments[i].visual_search_queries = new_queries
       new_sa = asset_selector._select_for_segment(processed.segments[i], ...)
       selection.segment_assets[i] = new_sa
       final_max = max(new_sa.per_asset_content_scores)
       record RewriteDecision(...)
       if final_max < threshold:
           new_sa.needs_review = True
6. return processed, ScriptAwareRewriteResult
```

### Phase B (v2, ships off)

Change step 3 only. Coverage signal becomes three-valued:

- `segment_max < threshold - band` → **strong-weak**, rewrite without judge
- `threshold - band ≤ segment_max ≤ threshold + band` → **borderline**,
  call LLM judge: *"Given this narration and these 5 captions, does the
  library have a clip that genuinely matches? Respond strong or weak."*
  If verdict="weak", add to rewrite queue.
- `segment_max > threshold + band` → skip

Judge result recorded on `RewriteDecision.judge_verdict`.

### Important details

- **Per-segment re-retrieval** via `AssetSelector._select_for_segment`. No
  full re-select; no style anchor re-pick.
- **Style anchor preserved** across rewrites — it was chosen once at the
  start of the first `AssetSelector.select()`.
- **Character filter preserved** — re-retrieval uses the same
  `character_id` from the brief.
- **Rewriter drift guard** — if `new_queries == original_queries`, treat as
  no-op (no re-retrieval, no needs_review change).
- **Budget exhaustion** — segments beyond `max_rewrites` cap stay with
  their original pick and are recorded with `needs_review=True` on their
  `RewriteDecision`.
- **`needs_review` propagation.** The pre-TTS `SelectionResult` is discarded
  after the loop (post-TTS retrieval rebuilds it). To surface
  `needs_review=True` on the final output, `ScriptAwareRewriteResult`
  carries a `flagged_segment_ids: set[str]`. After the post-TTS
  `AssetSelector.select()`, `PipelineRunner` copies that flag onto the
  matching `SegmentAssets.needs_review`.
- **Observability** — per-segment log line:
  `segment_id | original_score | final_score | rewrote=Y/N | needs_review=Y/N`.
  Aggregate cost + rewrite count surface in the pipeline summary and in
  `ScriptAwareRewriteResult`.

## Testing strategy

### Unit tests (`tests/test_script_aware_rewrite.py`)

- `evaluate_coverage` at threshold boundary values (happy, edge, empty).
- `evaluate_coverage` with judge mock: borderline consults judge, extremes skip.
- `ScriptAwareRewriter.rewrite` with mocked LLM: JSON parse + drift guard.
- `run_script_aware_loop` happy path: 1 weak segment → rewrite → improved score.
- `run_script_aware_loop` rewrite didn't help: post-rewrite < threshold →
  `needs_review=True`, still returns.
- `run_script_aware_loop` rewriter drift no-op: identical queries → skip.
- `run_script_aware_loop` budget exhausted: 6 weak / `max_rewrites=5` → 5
  rewritten, 1 flagged.
- `run_script_aware_loop` disabled: coordinator never invoked; pipeline
  byte-identical (golden `SelectionResult` assertion).

### Integration tests (`tests/pipeline/test_runner_script_aware.py`)

- `PipelineRunner` with flag + FAST: loop runs, TTS called once on
  rewritten script, final retrieval runs.
- `PipelineRunner` with flag + ALIGNED: pre-TTS loop runs first, then
  `_attempt_aligned_selection` runs on rewritten script.
- Regression: flag off → FAST and ALIGNED produce byte-identical
  `SelectionResult` vs. baseline (pinned on a canned brief).

### UI tests (`tests/ui/test_generate_script_aware.py`)

- Checkbox renders in Step 1, defaults off.
- State persists via `_save_step1_form`.
- State flows into `_build_brief` → `PipelineRunner` config.

### Eval (real validation)

- Findies TryOn (unprepared library) + Amazon UGC (prepared library) via
  `eval/alignment/runner.py`, flag on vs. off, 2 runs per config.
- **Success criterion:** Findies TryOn L2 improves by ≥ +5 pts average
  without regressing Amazon below the ±5 noise floor.

### Phase gate between A and B

1. Ship Phase A behind the flag.
2. Smoke test locally with Findies brief, confirm rewrites fire on
   concepts the library genuinely lacks.
3. Run full eval (2 runs per brief). If Phase A alone hits the success
   criterion, Phase B becomes optional. If the failure mode is
   borderline-score segments that shouldn't have been rewritten, proceed
   to Phase B.

## UI

Step 1 in `src/ui/views/generate.py` gains a checkbox labeled
**"Script-aware assembly (rewrite weak segments before TTS)"** with helper
text explaining the tradeoff: higher brief cost, better library match.

Checkbox is **orthogonal to the tier radio** — it composes with FAST or
ALIGNED. Persists via `_save_step1_form` under key
`enable_script_aware_rewrite`. Pre-cleared to `False` on new briefs.

Phase B's judge toggle is **not** exposed in the UI — it's a config-file
toggle only (operator feature).

## Rollout

- **Default:** `enable_script_aware_rewrite=False`. No behavior change.
- **Kill switch:** setting to `False` reverts to current pipeline entirely.
- **DB changes:** none.
- **Dependencies:** none added (reuses Gemini client threaded through
  `BriefProcessor`).
- **ADR-014:** new ADR `docs/adr/014-script-aware-assembly.md` capturing
  context, decision, consequences, alternatives rejected. Outcomes section
  filled after eval.
- **ARCHITECTURE.md:** add bullet under brief_processor section describing
  the pre-TTS coordinator and its tier composition.

## Cost shape (informational)

**Phase A alone.** +1 embedding-retrieval pass per brief (sub-second).
+N Gemini Flash calls where N = weak segments (typically 0–3 on Findies,
0–1 on Amazon). Per-rewrite ~\$0.001. Worst case at `max_rewrites=5` ≈
\$0.005/brief. Latency adder: ~2–5 s.

**Phase B added.** +M Gemini Flash judge calls where M = borderline
segments. Per-judge ~\$0.001. Latency adder: +1–2 s per judged segment.

## Alternatives rejected

- **Third `PipelineTier.SCRIPT_AWARE` enum value.** User preference was
  composable orthogonal flag so FAST+script-aware and ALIGNED+script-aware
  are both reachable. Tier enum would force one-of-three.
- **LLM coverage judge as Phase A** (skip embedding threshold). Adds LLM
  cost on every segment before we know the feature helps. Embedding score
  is free; judge is layered on top when the cheap signal is ambiguous.
- **Full inventory-aware ScriptWriter** (original Option D). Larger
  rewrite of `BriefProcessor`; touches initial script generation path.
  Deferred; this spec is strictly additive.
- **Tag-histogram input to rewriter.** Loses the specific signal that
  captions were almost-right; adds prompt noise without clear benefit.
- **Multi-pass rewrite per segment.** Phase 2d already learned that
  second-pass rewrites converge on similar failure modes. One attempt then
  accept keeps cost bounded.
- **Per-segment TTS regeneration (option C for duration handling).**
  Introduces a new pattern (today TTS runs once on full script). Two
  retrieval passes is simpler and keeps Eleven V3 prosody consistent.

## Open questions

None blocking implementation. Phase B parameters (threshold, band) may
tune during eval.
