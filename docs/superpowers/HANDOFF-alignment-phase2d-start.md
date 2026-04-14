# Alignment Phase 2d — Starting point

**Created:** 2026-04-14 (end of session after Phase 2a/2b/2c + tech review)
**Branch:** `feature/alignment-eval-harness` — worktree `.worktrees/alignment-eval-harness`
**Last commit:** `09f6b2f` (Phase 2c Task 9, ARCHITECTURE.md docs)
**Ahead of main:** 50+ commits
**Test suite:** 707 passing, 48 skipped

## How to resume

Tell a fresh Claude session: *"continue alignment phase 2d"*. Auto-memory (`project_alignment_redesign.md` + `project_alignment_phase2_roadmap.md`) will flag this doc. Read it first, then the spec + plan:

- **Spec (authoritative):** `docs/superpowers/specs/2026-04-14-alignment-phase2d-design.md`
- **Plan (ready to execute):** `docs/superpowers/plans/2026-04-14-alignment-phase2d.md` — 9 tasks, 884 lines, commit `87aac50`

## Where Phase 2a + 2b + 2c left the system

**Phase 2a** (L2 overall 74.0 → 89.1, first time above gate):
- `ScriptSegment.segment_id: str` UUID default
- `ShotPlan.shots_by_segment: dict[str, list[Shot]]` keyed by segment_id
- ShotPlanner input validation (I1)
- `_select_all_shot_plan` plumbs style_anchor (I2)
- `SegmentAssets.shots: list[Shot] | None` provenance field
- `_select_for_shot` returns alternatives + `_select_for_shot_plan` populates them (D)
- `replace_clip_in_selection` recomputes trim from originating Shot (D)

**Phase 2b** (tiered toggle, production-ready):
- `PipelineTier(str, Enum)` — FAST (default) / ALIGNED
- `Settings.enable_shot_planner` / `enable_vision_judge` are computed `@property`
- `PipelineRunner(tier=...)` constructor arg + INFO log + `self.tier`
- Streamlit sidebar "Quality Tier" radio + cost disclosure
- `@st.cache_resource get_runner(tier: str)` — one cached runner per tier
- **Breaking:** `ENABLE_SHOT_PLANNER` / `ENABLE_VISION_JUDGE` env vars retired — use `PIPELINE_TIER=aligned`

**Tech review fixes** (C1 + C2 + I4):
- C1 (`75e70d8`): `segment_id` propagated through `segment_timelines` for shot-plan lookup
- C2 (`545fa3f`): `_prepare_clips` ports the cut-rhythm/shot-plan branch from `Stage2Pipeline`
- I4 (`cc4bdaf`): shared `src/pipeline/gemini_retry.py` helper — 5 attempts, 2/4/8/16/32s, catches ServerError/ClientError 429/httpx.ReadTimeout. Applied to `VisionJudge` and `GeminiProvider.call` (fixes ShotPlanner flakiness)

**Phase 2c** (UI badges + judge verdicts, 707 tests):
- `settings.judge_review_threshold: float = 0.65`
- `_judge_score_badge(score, threshold) -> (label, color)` — 4-tier (green/orange/red/gray)
- `render_clip_card` kwargs: `shot`, `judge_score`, `judge_review_threshold`
- 🎬 Shot narration excerpt caption (aligned tier only, 60-char ellipsized)
- Colored judge badge in scores line
- ⚠️ needs-review warning when score < threshold
- `SegmentAssets.rewritten_segments: set[int] | None` field (Phase 2d will populate)
- 🔄 Rewritten segment header badge
- `VisionJudge.score_single(asset, narration, queries, database)` — reuses batch `JUDGE_SYSTEM_PROMPT` verbatim
- `replace_clip_in_selection` re-runs judge when `tier == ALIGNED` and `sa.shots[clip_index]` set (adds ~5s Gemini call per replace)

## Open Phase 2d questions (all decided before planning)

- **Wall-clock budget guard:** NO guard. Accept worst-case +120s (2 rewrites × 60s each).
- **`_fetch_candidates` exposure:** inline the call — don't expose as public.
- **Soft-threshold rewrite:** `settings.rewrite_soft_threshold: float | None = None` (default OFF).
- **Full voiceover regen** on every rewrite (no splicing — splice deferred to Phase 2e).
- **Hook/CTA protection:** only `segment_type == "body"` segments can be rewritten.

## Phase 2d plan outline (9 tasks from `docs/superpowers/plans/2026-04-14-alignment-phase2d.md`)

1. `ZeroClipsError` typed exception — replace `ValueError("picked 0 clips...")` raise
2. `SegmentAssets.original_narration: str | None` + `needs_review: bool = False` fields
3. `prompts/narration_rewriter.md` — new system prompt
4. `NarrationRewriter` class in new file `src/pipeline/narration_rewriter.py` — uses `LLMProvider.call` (has I4 retry)
5. `VoiceoverGenerator.regenerate_full_script` — verify exists or extract from `generate_voiceover`
6. `PipelineRunner._attempt_aligned_selection` — the main loop. Catches `ZeroClipsError` → rewrites → regens TTS → retries. `MAX_REWRITE_ATTEMPTS = 2`. Respects `segment_type`.
7. Wire `_attempt_aligned_selection` into top-level run when `self.tier == ALIGNED`
8. Soft-threshold pass (settings-gated)
9. Docs — ARCHITECTURE.md + ADR update

Expected test count after 2d: ~722 (707 + ~15 new).

## Known unvalidated state (not blocking)

- **Harness re-validation blocked:** Gemini 3 Flash Preview had a severe outage at end of session. 4+ retry attempts failed (503, malformed JSON, httpx.ReadTimeout). I4's retry helper is in place now; a fresh run tomorrow will likely succeed.
- **Video artifact `output/aligned_v2a_vs_reference.mp4`** is from the pre-fix (pre-C1/C2) run. Regenerate by running the harness once after Gemini recovers.
- **Phase 2a regression report** at `reports/phase2a-regression-2026-04-14/report.md` has the valid L2=89.1 timeline metadata, but was measured before C2 (`_prepare_clips` trim fix). L2 is grader-timeline-based so the number is still valid; only rendered-video fidelity changed.

## Tech debt still deferred (not blocking 2d)

From the tech review (`docs/superpowers/reviews/2026-04-14-phase2a-2b-tech-review.md`):
- **I1** Winner `style_score` hardcoded 0.0; alternatives get real scores — asymmetry in `src/pipeline/asset_selector.py:590, 596`
- **I2** `anchor_mode == "average"` silent fallthrough in `_select_all_shot_plan`
- **I3** No per-segment fallback when shot-plan path raises — a single bad segment kills the whole aligned run (relevant to 2d — the rewrite loop addresses this)

From the original tech debt punch list:
- **I5** keyframe cache key missing `st_mtime_ns`
- **I8** `total_cost_usd` not aggregated into harness `report.json`
- **N6** `VisionJudge.__init__` hardcodes model
- **N8** `embed_text` in shot-plan retrieval unbounded (~432 calls/run)

## Environment notes

- **Worktree:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness`
- **Branch:** `feature/alignment-eval-harness` — 50+ commits ahead of main
- **Python:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python` — do NOT `poetry install` (Python 3.14, torch wheel incompat)
- **DB:** docker compose `-p creative_pipeline`, `creative_pipeline-db-1` on localhost:5432
- **Test runner:** `PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -q`
- **Baseline before 2d:** 707 passing
- **Harness:** `PYTHONPATH=. ... python scripts/eval_alignment.py --variant aligned_v1 --out reports/...` (runs against main repo assets; chdirs internally)
- **Prompts directory:** `prompts/shot_planner.md` exists in BOTH worktree and main repo (the harness chdirs). Phase 2d adds `prompts/narration_rewriter.md` — same dual-location requirement.
- **pytest-xdist** installed in venv but NOT a win (measured: serial 94s, xdist 94s). Keep default serial runs.

## Recommended first moves for the next session

1. Read this doc, the Phase 2d spec, and the Phase 2d plan.
2. Quickly verify branch state: `git log --oneline main..HEAD | head` — last commit should be `09f6b2f`.
3. Run the test suite once: 707 passing, 48 skipped.
4. Check if Gemini is healthy — one dry-run of `_build_aligned_v1_runner()` import is enough. If yes, run the harness once after Phase 2d lands to re-measure L2. If no, defer and note that unit+integration tests cover the new code.
5. Execute Phase 2d plan via subagent-driven-development: one task per subagent, two-stage review for anything involving `_attempt_aligned_selection` (Task 6 — it's the riskiest).
