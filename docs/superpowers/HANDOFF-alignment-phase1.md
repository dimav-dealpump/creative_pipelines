# Alignment Redesign — Phase 1 Handoff

**Last updated:** 2026-04-13
**Branch:** `feature/alignment-eval-harness` (worktree at `.worktrees/alignment-eval-harness`)
**Status:** Phase 0 complete. Phase 1 plan not yet written.

## Context in 90 seconds

The project has a visible mismatch between voiceover narration and what's on screen in generated ads. Reference is `assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4`; current outputs (`output/test_amazon_ugc_v2.mp4`, `output/cut_rhythm_1s.mp4`) don't match its alignment quality.

The design spec at `docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md` proposes splitting Stage 1 into `ScriptWriter → ShotPlanner → Retrieval → VisionJudge → AlignmentLoop`, with a bounded narration rewrite when inventory can't serve a line. Phase 0 was building an eval harness and recording a baseline. Phases 1–3 are the actual architecture changes.

## Phase 0 — done

- Plan: `docs/superpowers/plans/2026-04-13-alignment-eval-harness.md`
- New package: `eval/alignment/` — types, Layer 1 retrieval recall, Gemini vision client (disk-cached + retries), Layer 2 grader, Layer 4 reference side-by-side, runner, CLI.
- CLI: `scripts/eval_alignment.py` (chdir's to main repo so the pipeline finds `assets/`). Requires `GEMINI_API_KEY` in `.env`, docker db port exposed (5432).
- 23 eval tests passing.
- Baseline recorded at `reports/baseline-2026-04-13/report.{json,md}`.
- Baseline section appended to the design spec.

### Baseline numbers (on 12-line hand-labeled Amazon UGC set, tag-scoped retrieval pool of 53 clips)

| Metric | Value |
|---|---|
| Layer 1 recall@1 | 0.42 |
| Layer 1 recall@5 | 0.50 |
| **Layer 1 recall@12** | **0.58** |
| Layer 2 overall | 74.0 |
| Layer 2 semantic | 76.1 |
| **Layer 2 action** | **63.9** |
| Layer 2 beat | 86.3 |

## Critical finding — shifts Phase 1 priorities

**Retrieval is the ceiling, not reranking.** recall@12 = 0.58 is well below the 0.8 "Phase 1 viable" threshold the spec assumed. A vision-LLM reranker can only pick from top-K; if top-12 misses the acceptable clip 42% of the time, the reranker has nothing to work with. This inverts the spec's original ordering.

Also: action (63.9) ≪ beat (86.3) confirms motion/action mismatch is the dominant failure mode.

## Phase 1 direction (proposed — NOT YET PLANNED)

Original spec ordering was: **ShotPlanner → Judge-reranker → RewriteLoop**. Given the baseline, reorder to:

1. **Query decomposition & rewriting first.** LLM expands each narration line into 2–4 explicit *visual* descriptions (subject+action+setting), embeds each separately, unions top-K. Goal: push recall@12 from 0.58 → 0.85+ before anything else. Cheap to try, biggest leverage.
2. **Hybrid query aggregation.** Try multi-vector search: embed all expansions, average or max-pool similarity. Compare to single-query baseline on Layer 1.
3. **Then add the vision judge reranker** — only once retrieval is feeding it enough acceptable candidates.
4. **Rewrite loop last** — the spec's step-furthest from retrieval, only needed for segments the inventory genuinely can't serve.

Also worth trying early (low cost):
- Motion-aware query phrasing ("hands scrolling phone rapidly" beats "phone").
- Multi-keyframe scoring (already in place via `search_two_stage`) — verify it's actually helping vs single-frame.

## Files the next session needs

- **Spec:** `docs/superpowers/specs/2026-04-13-voiceover-video-alignment-design.md` — read "Baseline measurement" section at the bottom for the freshest state.
- **Phase 0 plan (done):** `docs/superpowers/plans/2026-04-13-alignment-eval-harness.md`
- **Baseline report:** `reports/baseline-2026-04-13/report.md`
- **Labeled set:** `eval/alignment/labeled_set.yaml` (12 lines, UUIDs)
- **Brief:** `eval/alignment/amazon_ugc_brief.yaml`
- **Pipeline wrapper:** `scripts/eval_alignment.py::_build_pipeline_runner` — follow this shape when adding a new variant (Approach-1 etc.) so the harness can run it alongside baseline.

## How to run the harness

```bash
cd /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness
# .env must be symlinked or copied (last session symlinked it)
PYTHONPATH=. poetry run python scripts/eval_alignment.py            # full run
PYTHONPATH=. poetry run python scripts/eval_alignment.py --skip-layer2  # fast
```

Caches in `eval/alignment/cache/` (gitignored) — rerunning with identical inputs is free after first call.

## Known quirks to remember

- **Python 3.14 venv** (torch wheels missing → can't `poetry install` cleanly, but existing venv runs fine).
- **Gemini `gemini-2.5-flash` is 503-ing** persistently — use `gemini-3-flash-preview` (already defaulted).
- **5 DB asset rows had `/app/...` paths** — patched in-place via `docker exec ... psql UPDATE`. If ingest re-runs add more, re-run the normalization.
- **Worktree's `assets/` is empty** — CLI chdirs to main repo before running the pipeline. Don't symlink `assets/` into the worktree; it breaks `.gitkeep` tracking.
- **Docker compose's `creative_pipeline-db-1` now exposes 5432** on the host via a `docker-compose.yml` edit on main. Don't run `docker compose up` from the worktree — it creates a duplicate project with an empty volume.
- **Eval `types.py` uses `str` for asset IDs** (UUIDs), not `int` as the plan originally specified.

## Next step when you pick this up

Either:
- Start the brainstorm/plan for Phase 1 using the reordered priorities above (query decomposition first), or
- Do a narrative review of `reports/baseline-2026-04-13/reference_comparison/baseline_vs_reference.mp4` against the reference to sanity-check whether the eval signal matches human judgment before committing to the Phase 1 plan.
