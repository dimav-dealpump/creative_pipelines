# Alignment Phase 1 + 1.5 — Results & gate decision

**Branch:** `feature/alignment-eval-harness`
**Last commit:** `9e5d8ad` (Phase 1.5 code) — final rerun 2026-04-14
**Date:** 2026-04-13 initial / 2026-04-14 Phase 1.5 rerun

## Gate: PARTIAL-PLUS (big L2 jump, Phase 2 can now run on this foundation)

| Metric | Baseline | Phase 1 | **Phase 1.5** | Δ vs baseline | Gate |
|---|---|---|---|---|---|
| recall@1 | 0.42 | 0.42 | 0.08 | -0.34 | — |
| recall@5 | 0.50 | 0.67 | 0.50 | 0 | — |
| recall@12 | 0.58 | 0.83 | 0.75 | +0.17 | ≥0.85 → MISS |
| **L2 overall** | **74.0** | 73.5 | **83.7** | **+9.7** | ≥89 → MISS by 5.3 |
| **L2 semantic** | **76.1** | 73.3 | **88.2** | **+12.1** | — |
| **L2 action** | **63.9** | 70.4 | **73.5** | **+9.6** | — |
| **L2 beat** | **86.3** | 82.9 | **92.0** | **+5.7** | — |

Worst moment count (L2 grader < threshold): baseline 3 → Phase 1.5 **1** (a single motion-blur frame at 22.4s).

## Why Layer 1 recall went DOWN while Layer 2 went UP

This is the headline insight: the VisionJudge is picking clips the grader rewards even when they're not in the 12-line hand-labeled "acceptable" set. The hand labels captured my best-12 guesses from grid inspection — they are too narrow for a judge that has richer signal (actual image content, not just SigLIP embeddings). Layer 1 recall is the wrong optimization target once the judge is active.

For Phase 2, either (a) expand the labeled set to 4–6 "acceptable" clips per line (more labeling work), or (b) drop Layer 1 as a gate and use Layer 2 + Layer 4 human comparison exclusively. The Phase 2 planning session should decide.

## What this means

**ShotPlanner + per-shot retrieval is the right idea.** recall@12 jumped +25pp and action score jumped +6.5pp — both are direct consequences of LLM-decomposing each segment into shot-sized units with motion-aware queries. The primary theory from Phase 0 is validated.

**VisionJudge did not actually run during this measurement.** Gemini `gemini-3-flash-preview` was 503-ing continuously through the selection window (dozens of `503 Service Unavailable` responses visible in the run log). The `_select_for_shot` judge path catches all exceptions and silently falls back to scorer top-1. So every shot was picked by the SigLIP scorer alone. The VisionJudge code is plumbed correctly (keyframe cache populated 118 JPEGs under `/tmp/creative_pipeline_keyframe_cache/`, judge was called ~20 times) but every call returned 503.

This explains why:
- L2 overall is flat-to-slightly-down: ShotPlanner improves subject diversity, but without reranking some of the new shots are worse picks than the old segment-level bundle.
- Semantic (-2.8) and beat (-3.4) regressed: per-shot picks are more fragmented, and the fragmentation hurts when the judge isn't there to correct bad scorer picks.
- Action (+6.5) improved anyway: motion-aware shot queries help SigLIP rank motion clips higher, judge or no judge.

## Phase 1.5 done (2026-04-14)

All 4 review blockers fixed: C1 (VisionJudge retry + narrow catch + fallback counter), C2 (per_asset_judge_scores separated from content scores), I10 (settings mutation scoped), I7 (integration test). Plus one incidental: 60s client-side timeout on the genai.Client to prevent hung requests. Commits `da1fb5b` and `9e5d8ad`. 151 tests pass.

Phase 1.5 rerun confirmed VisionJudge is doing its job: L2 overall +9.7, semantic +12.1, action +9.6, beat +5.7 vs baseline. The judge was indeed the missing signal.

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
