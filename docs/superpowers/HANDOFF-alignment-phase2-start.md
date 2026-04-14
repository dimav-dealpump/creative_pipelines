# Alignment Phase 2 — Starting point

**Created:** 2026-04-14 (end of Phase 1.5)
**Branch:** `feature/alignment-eval-harness` — in worktree `.worktrees/alignment-eval-harness`
**Last commit:** `30912f9`
**Previous handoffs:** `HANDOFF-alignment-phase1.md`, `HANDOFF-alignment-phase1-results.md`
**Full spec:** `docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md`
**Phase 1 plan:** `docs/superpowers/plans/2026-04-13-alignment-phase1.md`

## How to resume

Tell the fresh Claude session something like *"continue alignment phase 2"*. The auto-memory entry `project_alignment_redesign.md` will surface this doc. Read it first, then the spec's "Phase 2" section at line ~340, then ask the user the open questions below before writing a plan.

## Where Phase 1+1.5 left the system

- **Full new pipeline path is wired and feature-flagged off** behind `settings.enable_shot_planner` and `settings.enable_vision_judge`. Production UI and existing tests are unaffected.
- **ShotPlanner** (`src/pipeline/shot_planner.py`) runs between TTS and selection. Takes `ScriptSegment` + word timestamps, emits ~2–3 shots per segment with motion-aware visual queries. LLM: Gemini 3 Flash Preview via `GeminiProvider`.
- **VisionJudge** (`src/pipeline/vision_judge.py`) reranks top-K SigLIP candidates per shot using Gemini vision + actual keyframe JPEGs. Has exponential retry (2/4/8/16/32s) on transient Gemini errors, 60s client-side timeout, narrow exception catch at the call site.
- **Keyframe cache** (`src/pipeline/keyframe_cache.py`) extracts JPEGs on-demand via ffmpeg from the source video at the scoring anchor timestamp. Caches under `/tmp/creative_pipeline_keyframe_cache/` — persistent across runs, no TTL.
- **Per-shot retrieval path** in `AssetSelector._select_all_shot_plan` takes precedence over every `anchor_mode` when a `ShotPlan` is passed. Dedup is cross-segment within a selection.
- **Eval harness** supports `--variant baseline | aligned_v1`. Reports under `reports/{variant}-{date}/`.
- **Test count:** 151 passing.

## Phase 1+1.5 final numbers (Amazon UGC brief, 12-line labeled set, 53 tagged clips)

| Metric | Baseline | Phase 1 (judge broken) | Phase 1.5 (judge live) | Δ |
|---|---|---|---|---|
| recall@12 | 0.58 | 0.83 | 0.75 | +0.17 |
| L2 overall | 74.0 | 73.5 | **83.7** | **+9.7** |
| L2 semantic | 76.1 | 73.3 | **88.2** | **+12.1** |
| L2 action | 63.9 | 70.4 | **73.5** | **+9.6** |
| L2 beat | 86.3 | 82.9 | **92.0** | **+5.7** |
| Worst moments | 3 | 3 | **1** | |

**User confirmed side-by-side looks "much better" on 2026-04-14.** Video at `reports/aligned-v1-phase15-2026-04-14/reference_comparison/aligned_v1_vs_reference.mp4`, also copied to `output/aligned_v1_vs_reference.mp4`.

## Open questions for the user before writing the Phase 2 plan

1. **Labeled set signal vs Layer 2 signal.** Layer 1 recall@12 went DOWN (0.83 → 0.75) in Phase 1.5 while L2 jumped because the judge picks clips the grader rewards even when they're not in the 12-line hand-labeled "acceptable" set. The labels are too narrow. Options:
   - (a) Re-label with 4–6 acceptable clips per line (manual work, tighter ground truth)
   - (b) Drop Layer 1 as a gate — use L2 + Layer 4 human side-by-side exclusively
   - (c) Keep Layer 1 as a smoke test only, not a gate
   - Recommend (c): Layer 1 is a cheap regression detector; stop using it for optimization.

2. **Iterate the judge prompt or move on?** L2 overall is 83.7 vs 89 gate. The gap is concentrated in one worst-moment ("heavy motion blur ... fails to depict outfit template" at 22.4s). Two paths:
   - Tune `JUDGE_SYSTEM_PROMPT` in `vision_judge.py` to penalize blurred/abstract frames harder, rerun.
   - Accept 83.7 as "good enough to ship the spike" and move to Phase 2 user-visible work.

3. **Phase 2 scope:** the original spec lists narration rewrite, UI badges, tiered mode, ADRs. Which subset to do, in what order?
   - **A. Narration rewrite loop** — when no shot can be served adequately, ask LLM to rewrite that narration line to match what's in the library, regenerate TTS for the segment. Full-TTS regen per spec; partial splice deferred. This is the *hardest* Phase 2 item.
   - **B. UI: shot plan + judge verdicts on Step 3 clip cards, "rewritten" badge, `needs_review` indicator.**
   - **C. Tiered mode toggle** — UI toggle and `--aligned` CLI flag. How many tiers? (`fast` / `aligned`, or `fast` / `aligned` / `premium`?)
   - **D. Keep existing scene replacement UI functional in the new path.** User flagged this in the original brief. The new shot-plan retrieval path doesn't emit `alternatives[]` or per-shot replacement candidates, so the step 3 "replace this clip" workflow may be broken when `enable_shot_planner=True`.
   - **E. Docs:** update `docs/ARCHITECTURE.md` + new `docs/adr/010-shot-list-vision-judge-alignment.md`.

4. **Test-on-other-briefs.** Current numbers are on ONE brief (Amazon UGC) against 53 tagged clips. Before Phase 2 locks this in, should we measure against 1–2 other briefs? Non-trivial because it needs a new labeled set each.

5. **Default-on in production?** Feature flags are off. Does the user want to default `enable_shot_planner=True` for new briefs once Phase 2 lands, or keep opt-in behind the tiered-mode toggle?

## Tech debt from the Phase 1 review (not blocking Phase 2 but should be scoped)

Full review in the session at `260cbeea` — here's the punch list:

**Must fix before this work goes to main:**
- **C3 [deferred from Phase 1]:** `ShotPlan` is keyed by integer segment position, not identity. Breaks silently on any segment reorder/replace. Phase 2 will bring segments in and out (rewrite loop, UI replace), so this WILL bite. Fix: add stable `segment_id: UUID` field to `ScriptSegment`, key `ShotPlan.shots_by_segment` by that.
- **I1:** ShotPlanner coverage validation has uncovered cases: non-monotonic starts, negative durations, empty visual_queries, missing keys, `segment_duration<=0` silent empty plan. Add validation.
- **I2:** `_select_all_shot_plan` hardcodes `style_anchor=None, anchor_mode="none"`, silently discarding `reference_clip`/`first_clip`/`average` style info. Production UI integration regresses styling. Either plumb `style_anchor` through `_select_for_shot` or fail-fast with a clear error when both shot_plan and a non-none anchor_mode are passed.

**Nice to fix during Phase 2:**
- **I4:** Two Gemini wrappers (`src/pipeline/vision_judge.py` and `eval/alignment/vision_client.py`) with divergent retry policies. Extract a shared `GeminiClient.generate_with_retry` helper.
- **I5:** Keyframe cache key is `(asset_id, timestamp)` with no source-file mtime. If an asset UUID is reused with a different underlying video, cache poisoning is permanent until `/tmp` is cleared. Add `st_mtime_ns` into the cache filename.
- **I8:** `ShotPlanner.total_cost_usd` and `VisionJudge.total_cost_usd` are tracked but not aggregated into harness `report.json`. The reports show `$0.00` which is wrong.
- **I10 (partial fix done):** Settings mutation in `_build_aligned_v1_runner` is now scoped. But `settings` is still a process-global — any test or subprocess that mutates it in parallel will race.
- **N6:** `VisionJudge.__init__` hardcodes `model="gemini-3-flash-preview"`. Should read from settings for symmetry with `GeminiProvider`.
- **N7:** `COVERAGE_TOLERANCE_SEC = 0.05` is 50ms = 1.2 frames at 24fps. Tighten to 20ms or document why 50ms.
- **N8:** `make_shot_plan_retrieval_fn` does unbounded embed calls (3 shots × 3 queries × 4 segments × 12 lines = 432 embeds per eval run). Cache `embed_text` or batch.

## Key files the next session needs to read

**Code (new in Phase 1):**
- `src/pipeline/shot_planner.py` — Shot, ShotPlan, ShotPlanner
- `src/pipeline/vision_judge.py` — VisionJudge, JudgeCandidate, JudgeVerdict
- `src/pipeline/keyframe_cache.py` — extract_keyframe helper
- `src/pipeline/asset_selector.py::_select_all_shot_plan` / `_select_for_shot_plan` / `_select_for_shot`
- `src/ui/pipeline_runner.py::plan_shots`
- `src/config.py` — the 5 new settings
- `scripts/eval_alignment.py::_build_aligned_v1_runner`
- `eval/alignment/runner.py` — variant_label plumbing
- `eval/alignment/layer1_retrieval.py::make_shot_plan_retrieval_fn`

**Spec & plan:**
- `docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md` — read "Phase 2" section and "Approach 2" details
- `docs/superpowers/plans/2026-04-13-alignment-phase1.md` — reference for plan style
- `docs/superpowers/HANDOFF-alignment-phase1-results.md` — Phase 1+1.5 final numbers

**Reports:**
- `reports/baseline-2026-04-13/` — starting point
- `reports/aligned-v1-phase15-2026-04-14/` — Phase 1.5 rerun with judge operational (this is the "good" run)

**Labeled set:** `eval/alignment/labeled_set.yaml` — 12 lines, 3–5 UUIDs each. Flagged as too narrow.

## Working environment notes

- **Worktree:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness`
- **Branch:** `feature/alignment-eval-harness` — 15 Phase 1 commits + 3 Phase 1.5 commits ahead of `main`
- **Python:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python` — do NOT run `poetry install`, Python 3.14 breaks torch wheels
- **DB:** docker compose project `creative_pipeline`, container `creative_pipeline-db-1` exposes `localhost:5432`. Start with `docker compose -f /Users/Dmytro/PycharmProjects/creative_pipeline/docker-compose.yml -p creative_pipeline up -d db`
- **.env:** symlinked from main repo into the worktree. Has `GEMINI_API_KEY`, `ELEVENLABS_API_KEY`, `LLM_MODEL=gemini-3-flash-preview`
- **Run harness:** `PYTHONPATH=. .venv/bin/python scripts/eval_alignment.py --variant aligned_v1 --out reports/<name>`. Chdir's to main repo internally; pass worktree-relative out paths, they get pre-resolved.
- **Prompts:** `prompts/shot_planner.md` MUST exist in both the worktree AND the main repo root because the harness chdirs. Currently only in worktree — copy it over or symlink before next harness run.
- **Gemini 3 Flash Preview is flaky.** ~30% 503 rate at peak, mostly smooth off-peak. Retry + 60s timeout handle it but runs take 10–15 minutes.

## Recommended first moves for the next session

1. **Ask the 5 open questions above.** Don't start writing a plan until the user picks.
2. **Watch the side-by-side** at `output/aligned_v1_vs_reference.mp4` with the user if they haven't already — human "same league" judgment is the ultimate Phase 1 gate.
3. **Decide on the labeled-set direction** before any more measurements.
4. **Fix C3 first** in Phase 2 — it's load-bearing for everything that manipulates segments.
5. **Then pick ONE of A/B/C** from question 3 and plan it as a focused Phase 2a. Don't try to land all four subsystems in one plan.
