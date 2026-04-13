# Alignment Phase 1 — Results & gate decision

**Branch:** `feature/alignment-eval-harness`
**Last commit:** `ac6f1e1`
**Date:** 2026-04-13

## Gate: PARTIAL

| Metric | Baseline | aligned_v1 | Δ | Gate |
|---|---|---|---|---|
| recall@1 | 0.42 | 0.42 | 0 | — |
| recall@5 | 0.50 | 0.67 | +0.17 | — |
| **recall@12** | **0.58** | **0.83** | **+0.25** | ≥0.85 → **MISS by 0.02** |
| L2 overall | 74.0 | 73.5 | -0.5 | ≥89 → FAIL |
| L2 semantic | 76.1 | 73.3 | -2.8 | — |
| **L2 action** | **63.9** | **70.4** | **+6.5** | — |
| L2 beat | 86.3 | 82.9 | -3.4 | — |

## What this means

**ShotPlanner + per-shot retrieval is the right idea.** recall@12 jumped +25pp and action score jumped +6.5pp — both are direct consequences of LLM-decomposing each segment into shot-sized units with motion-aware queries. The primary theory from Phase 0 is validated.

**VisionJudge did not actually run during this measurement.** Gemini `gemini-3-flash-preview` was 503-ing continuously through the selection window (dozens of `503 Service Unavailable` responses visible in the run log). The `_select_for_shot` judge path catches all exceptions and silently falls back to scorer top-1. So every shot was picked by the SigLIP scorer alone. The VisionJudge code is plumbed correctly (keyframe cache populated 118 JPEGs under `/tmp/creative_pipeline_keyframe_cache/`, judge was called ~20 times) but every call returned 503.

This explains why:
- L2 overall is flat-to-slightly-down: ShotPlanner improves subject diversity, but without reranking some of the new shots are worse picks than the old segment-level bundle.
- Semantic (-2.8) and beat (-3.4) regressed: per-shot picks are more fragmented, and the fragmentation hurts when the judge isn't there to correct bad scorer picks.
- Action (+6.5) improved anyway: motion-aware shot queries help SigLIP rank motion clips higher, judge or no judge.

## Immediate next steps (Phase 1.5, not Phase 2)

1. **Add retry to VisionJudge.** Copy the exponential-retry loop from `eval/alignment/vision_client.py` into `src/pipeline/vision_judge.py::rank`. Retry on 503/UNAVAILABLE/RESOURCE_EXHAUSTED. This is ~15 lines.
2. **Rerun the harness** at a time Gemini is less congested. Report should show judge calls actually succeeding (look for `VisionJudge.rank failed` absence in the log).
3. **Expect:** recall@12 should stay around 0.83 (retrieval path unchanged). L2 overall should move toward baseline+10–15 *IF* the judge is adding signal. L2 semantic and beat should recover at least to baseline levels because the judge can now correct bad scorer picks.
4. **If recall@12 still misses 0.85**, inspect the two lines with rank=0 in the per-line hits (lines 0 and 1 from the report JSON — "laziest way to look chic" and "copy-paste style") and decide whether to widen shot queries in the prompt or relabel.

## Files changed in Phase 1 (commits)

- `5448d7e` feat(retrieval): widen default top-K to 24
- `8eb5a99` feat(shot-planner): Shot and ShotPlan dataclasses
- `29d5366` feat(shot-planner): LLM-driven decomposition of segments into shots
- `489481d` feat(asset-selector): per-shot retrieval path gated by ShotPlan
- `b463842` fix(asset-selector): shot_plan takes precedence over anchor_mode
- `579529c` feat(pipeline-runner): plan_shots stage between TTS and selection
- `7cc5b63` feat(vision-judge): Gemini reranker for per-shot top-K candidates
- `c0b004f` feat(asset-selector): rerank per-shot top-K via VisionJudge
- `4324735` feat(vision-judge): extract keyframe JPEGs on-demand via ffmpeg
- `ac6f1e1` feat(eval): aligned_v1 variant runs ShotPlanner+VisionJudge end-to-end

## Reports

- `reports/baseline-2026-04-13/` — baseline (Phase 0)
- `reports/baseline-k24-2026-04-13/` — K=24 regression check (Task 1)
- `reports/aligned-v1-2026-04-13/` — this run

## Known issues

- **VisionJudge has no retry loop.** Root cause of this run's L2 flat result. Fix before rerunning.
- **prompts/shot_planner.md must exist in main repo too** — the harness chdir's to main repo and the ShotPlanner reads the prompt by relative path. It's in the worktree committed; needs to be copied or symlinked in main repo when main absorbs this branch. The subagent copied it out-of-band during the Task 8 run.
- **Gemini 3 Flash Preview congestion is frequent.** Either cache judge responses (fast harness iteration) or add a second provider (Claude Sonnet vision) as a fallback.
- **Worktree run burns 60–90s of wall clock per ad** (ShotPlanner: 4 calls, judge: ~10 calls). Mostly Gemini latency.

## Not done (deferred to Phase 2)

- Narration rewrite loop when inventory can't serve a shot.
- Streamlit UI badges for shot plan + judge verdicts.
- `--aligned` CLI/UI toggle (tiered mode).
- ARCHITECTURE.md + ADR updates.
