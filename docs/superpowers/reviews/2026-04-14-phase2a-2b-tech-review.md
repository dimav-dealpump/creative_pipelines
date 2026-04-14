# Phase 2a + 2b Tech Review

**Date:** 2026-04-14
**Reviewer:** senior-code-reviewer (agent)
**Branch:** `feature/alignment-eval-harness`
**HEAD:** `5ddcf3f`
**Range:** `main..HEAD` (Phase 2a = `73c5144..29dbecd`; Phase 2b = `4c4a891..5ddcf3f`)

## Verdict

**ACCEPT WITH CONCERNS** — do not merge to `main` until C1 and C2 are resolved or explicitly accepted as pre-existing.

The happy path is solid: 665 tests pass, the pydantic property refactor is clean, the dry-run of `_build_aligned_v1_runner` succeeds, and the harness rerun (L2 89.1) reproduces above the gate. The spec↔impl alignment on Phase 2a's four items (C3, I1, I2, D) is good at the level of the types and the files touched. However two issues materially undermine the stated goal of Phase 2a — "make the aligned path safe to run in production":

1. A stale call site in `scripts/eval_alignment.py` silently broke the Layer 1 shot-plan retrieval fn when C3 re-keyed `ShotPlan` by segment_id.
2. The UI-driven render path (`PipelineRunner._prepare_clips`) does not read `clip_trim_specs` at all, which means shot-plan durations — both at initial selection and after `replace_clip_in_selection` — are silently ignored when rendering through the Streamlit flow. The shot-plan branch writes a trim it believes will be honored; the UI render path honors only `clip_duration_overrides` and `needs_trimming`. This is pre-existing divergence from `Stage2Pipeline._prepare_clips`, but Phase 2a's D (replace-clip) work now actively writes into this ignored field, which makes the bug concretely user-visible in Aligned tier.

Phase 2b (tiered toggle) is clean. The `@property` refactor, `PipelineRunner(tier=...)` plumbing, and the `@st.cache_resource` keying by tier string are all implemented as specified and verified behaviorally (see I5 notes). No hidden write sites, no `Settings(enable_shot_planner=True)` regressions, env-var retirement is silent as promised.

## Summary

Phase 2a executes its four-part scope end-to-end at the library level (C3 re-key, I1 validation, I2 anchor plumbing, D alternatives + provenance) with matching tests and docs. Phase 2b cleanly centralizes tier selection through a single enum with computed properties and a constructor arg — a good refactor that removes a latent global-mutation footgun. The two blockers above are both lacunae at integration seams between phases/modules that the unit tests could not reach because they stub out the render path or use direct asset_selector calls. Fixing C1 is a one-line change; C2 requires either teaching `PipelineRunner._prepare_clips` about `clip_trim_specs` (ideally by delegating to `Stage2Pipeline._prepare_clips`) or documenting it as known debt with a tracking task.

## Critical findings

### C1. Stale integer key passed to `shot_plan.shots_for_segment` after C3 re-key

**File:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness/scripts/eval_alignment.py:261`

```
seg_shots = shot_plan.shots_for_segment(seg_idx)
```

`seg_idx` is an `int` from `enumerate(segment_timelines)`. After commit `f529702`, `ShotPlan.shots_for_segment` takes a `segment_id: str` and returns `self.shots_by_segment.get(segment_id, [])`. Passing an int silently returns `[]` for every segment, so the Layer 1 `shots_for_line` mapping for `aligned_v1` is empty on every line and the shot-plan retrieval fn degrades to "no shots, fall back to segment queries" without warning.

Why it slipped past the harness rerun: Layer 1 is smoke-test-only per the Phase 2 roadmap. L2 = 89.1 is measured on the rendered video + grader timelines, which are built directly from `selection.segment_assets` (lines 197–218) — those use `seg.segment_id` correctly in the selection path. So the harness's headline metric was unaffected, but the Layer 1 retrieval metric reported against `aligned_v1` is not measuring the shot-plan path at all.

The fix is trivially a one-liner: look up the `ScriptSegment` by position into `processed.segments`, or change the outer loop to iterate `(seg, timeline)` pairs and use `seg.segment_id`. Flagging as critical because the aligned variant's Layer 1 results in the Phase 2a regression report are now known to be meaningless — anyone who acts on them (e.g., to tune `retrieval_top_k`) will be reasoning about a fallback path, not the shot-plan path.

### C2. `PipelineRunner._prepare_clips` ignores `clip_trim_specs` — shot-plan trims are silently dropped in the UI/harness render path

**File:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness/src/ui/pipeline_runner.py:558-683`

`_select_for_shot_plan` at `src/pipeline/asset_selector.py:450-465` sets `needs_trimming=False` and writes per-clip `TrimSpec`s into `sa.clip_trim_specs`. The comment at `src/pipeline/asset_selector.py:740` ("trimming expressed via clip_trim_specs") reflects the intended contract. `Stage2Pipeline._prepare_clips` at `src/pipeline/stage2.py:224-274` honors that contract — it detects `clip_trim_specs`, computes per-clip `-ss`/`-t`, and re-encodes.

`PipelineRunner._prepare_clips` (the UI/harness copy) does not. It consults only:

- `clip_duration_overrides` (empty for shot-plan selections)
- `needs_trimming` (False for shot-plan selections)

Therefore the shot-plan branch, in the UI flow and in `scripts/eval_alignment.py:_build_aligned_v1_runner` (which calls `runner.prepare_and_render`), renders the **full natural duration** of every picked asset, not the shot's duration. The rendered video will be whatever length the sum of natural durations adds up to — potentially minutes longer than the voiceover — and clips will play in full rather than at their shot window.

How the harness still produced L2 = 89.1: the grader in `scripts/eval_alignment.py:197-218` (aligned_v1 path) and `:96-115` (baseline path) builds its own `segment_timelines` from `sa.clip_trim_specs` when present (`if sa.clip_trim_specs and i < len(sa.clip_trim_specs)`). So the grader sees the shot-plan-intended timeline, but the actual rendered .mp4 does not correspond to that timeline. Layer 2 runs against the rendered video, so either (a) the renderer is somehow saved by the voiceover muxing step clipping overshoot, (b) natural durations in the corpus happened to be close to shot durations, or (c) the L2 grader is tolerant enough. In any case the 89.1 number is not a clean measurement of the shot-plan trim semantics.

Phase 2a's D work (`replace_clip_in_selection`, `src/ui/pipeline_runner.py:244-268`) now writes into this ignored field when a user swaps a clip in Aligned tier. The UI will look like it accepted the swap, scores will update, but the next render will still produce the natural-duration clip. This is a concrete regression from the stated Phase 2a goal ("scene replacement in the UI works in Aligned tier").

Root cause: `PipelineRunner` has its own `_prepare_clips` that diverged from `Stage2Pipeline._prepare_clips` when cut-rhythm shipped (commit `d2b2e6f` merged `clip_trim_specs` handling into stage2 only). Neither cut-rhythm nor Phase 1 updated the UI runner's copy. Phase 2a inherited this gap and did not surface it.

Remediation options, in preference order:
1. Delete `PipelineRunner._prepare_clips` and call `Stage2Pipeline._prepare_clips` directly. The two were near-duplicates to begin with; the UI copy is now stale on both cut-rhythm and shot-plan.
2. Port the `clip_trim_specs` branch from `stage2.py:224-274` into the UI copy (duplication debt but minimal risk).
3. Accept as pre-existing debt, downgrade to Important, and open a tracking issue. Only defensible if Aligned tier is not actually released to Streamlit users in Phase 2b — which contradicts the phase goal.

I recommend option 1 or 2 before merging Phase 2a + 2b.

## Important findings

### I1. `_select_for_shot` hardcodes winner `style_score = 0.0`; alternatives receive real style scores — asymmetry in UI

**File:** `src/pipeline/asset_selector.py:590, 596`

The winner's `style_score` is returned as `0.0` in both the judge path (`return winner_asset, scorer_composite, 0.0, ...`) and the non-judge path (`return best, best_score, 0.0, ...`). Meanwhile Phase 2a's `_build_alts` (lines 526-533) computes real `keyframe_style_score` values for each alternative. Result: `sa.per_asset_style_scores[i]` is `0.0` for every shot-plan clip, but `sa.per_alternative_style_scores[i][j]` holds true values in roughly `[0, 1]`. The step-3 "Replace clip" panel will appear to always improve the style score regardless of the swap's actual quality.

The 0.0 hardcode predates Phase 2a (commit `489481d`, Task 7) with a comment "shot-level style scoring is deferred". Phase 2a did not address this, and by adding real alternative scores it created the asymmetry. Either (a) compute the winner's style score using the same `keyframe_style_score` call the alts use, or (b) also hardcode alt style scores to 0.0 until the deferred work lands. Option (a) is one extra call per shot.

Also note: `_select_for_shot_plan` at `asset_selector.py:456` computes `avg_style_score = sum(per_style) / len(per_style)` which is 0.0 for every shot-plan segment. The step-3 style-coherence display will be misleading in Aligned tier.

### I2. `anchor_mode == "average"` silently unsupported in `_select_all_shot_plan`

**File:** `src/pipeline/asset_selector.py:289-393`

The docstring claims "average: not yet supported with shot plan — proceeds without anchor", and line 384 forces `effective_mode = "none"` if the mode is not in `{"first_clip", "reference_clip"}`. Phase 2a's spec (section "`_select_all_shot_plan`") stated the function "Mirrors the logic from the existing anchor-mode dispatchers (`_select_all_first_clip`, `_select_all_reference_clip`, `_select_all_average`)".

Today, if a Streamlit user selects "average" in the Anchor Mode radio (`src/ui/app.py:125`) AND "Aligned" in the Quality Tier radio, style anchoring is silently disabled and `SelectionResult.anchor_mode == "none"`. No warning, no log line. This is the same class of bug (I2) that Phase 2a set out to fix for `first_clip` and `reference_clip`. It's a coverage gap, not a new bug, but the phase doc implies "done" and the gap should at least log a warning ("average anchor mode not supported in shot-plan path; proceeding without anchor"). Emit at WARN in `_select_all_shot_plan` when `anchor_mode == "average"`.

### I3. `_select_all_shot_plan` does not emit a per-segment `SegmentAssets` for segments whose shot-plan path raised — contract mismatch with `_select_one`

**File:** `src/pipeline/asset_selector.py:320-337`

`_select_for_shot_plan` raises `ValueError("ShotPlan path picked 0 clips...")` at `asset_selector.py:445-447` if every shot in a segment fails to retrieve. That exception propagates up through `_select_one` and out of `_select_all_shot_plan` with no fallback. Phase 1's pipeline runner has a try/except around `plan_shots` that falls back to the non-aligned path if planning fails (spec "Error handling" section), but there is no equivalent fallback for the selection step. A single bad segment takes down the whole aligned run.

Compare to `_select_all_first_clip` / the fallback `_select_for_segment` path which tolerates per-segment retrieval hiccups. Suggested fix: catch the pathological shot-plan exception in `_select_one` and fall back to `_select_for_segment` for just that segment, with a WARN log.

Not merge-blocking because (a) Phase 1's harness rerun did not hit this, (b) the spec does not explicitly promise per-segment fallback. But it's a meaningfully narrower error envelope than the non-aligned path.

### I4. `_select_all_shot_plan` `effective_mode` loses style-embedding signal for downstream comparison

**File:** `src/pipeline/asset_selector.py:384-393`

The returned `SelectionResult.anchor_mode` is forced to `"none"` unless the input was `first_clip` or `reference_clip`. But `style_anchor_embedding=style_anchor` is still set on the returned object. Downstream code that branches on `anchor_mode` will think no anchor was used even though the embedding is present. Low-severity: no current caller branches on `anchor_mode` in a way that would trip over this, but it's an inconsistent contract.

### I5. Cache-by-tier flip leaves the old `_ManagedRunner` alive until GC (non-blocking, documenting for the 5-question I asked)

**File:** `src/ui/app.py:36-39`

`@st.cache_resource` does not evict the Fast runner when the user picks Aligned. Both `_ManagedRunner("fast")` and `_ManagedRunner("aligned")` remain in the cache. `__del__` is only called when Streamlit evicts the cache (process restart, cache full, or explicit `.clear()`). The VisionJudge client (google genai) inside the Aligned runner persists. This is the intended behavior per the Phase 2b spec ("switching back reuses the previously cached Fast runner") — it is not a leak, but it does mean two DB pools and one live genai client are in memory per process. Fine for the low-volume Streamlit use case; document for operators so they understand `ps | grep streamlit` memory growth.

No double-init of the genai client: each tier gets exactly one construction, verified by inspection of `PipelineRunner.__init__` at `src/ui/pipeline_runner.py:136-146`.

### I6. `replace_clip_in_selection` reads `settings` implicitly via attribute access — not a Phase 2b regression, but worth a note

**File:** `src/ui/pipeline_runner.py:212-318`

`replace_clip_in_selection` does not look at `self.tier`. It branches on `sa.shots[clip_index] is not None`. This is the right call (provenance is a property of the data, not the runner), and it means the function is correct even if a selection built in Aligned tier is reused after a tier flip to Fast (data-driven, not runner-driven). Good. But worth double-checking that every write site setting `sa.shots` does so if and only if the clip was shot-plan-selected — `_select_for_shot_plan` at `asset_selector.py:464` is the only writer today. `_select_for_segment` and friends leave `sa.shots = None`. Confirmed by inspection.

## Nits

### N1. `src/ui/pipeline_runner.py:125` forward-ref `"PipelineTier | None"` is unnecessary

`PipelineTier` is importable at module top; the string annotation + local `from src.config import PipelineTier as _Tier` inside `__init__` is a holdover from avoiding circular imports. `src/config.py` does not depend on `pipeline_runner`, so just import at the top and drop the string. Minor tidy.

### N2. `src/ui/pipeline_runner.py:262-268` pads `clip_trim_specs` with a `TrimSpec(start=0, duration=trim_dur, ...)` when the list is short

If `replace_clip_in_selection` is called on a shot-plan clip where `len(clip_trim_specs) < clip_index`, the padding fills earlier slots with `(0, trim_dur, None)` — that is, it fills them with the **replacement's** duration, not the original shots'. In practice this only triggers if a prior slot was left unset by `_select_for_shot_plan` (shouldn't happen — `trim_specs.append` runs for every picked clip at `asset_selector.py:441`). Defensive code; should either raise ("unexpected trim_specs/assets length mismatch") or log at WARN to surface the invariant break.

### N3. `PipelineRunner.plan_shots` is not gated on tier

Spec (Phase 2b, section "`PipelineRunner.__init__`"): "`plan_shots` already gates on `settings.enable_shot_planner`. After this change, the method should gate on `self.tier == PipelineTier.ALIGNED` instead of reading the global setting."

`src/ui/pipeline_runner.py:174-198` has no gate at all. Before Phase 2b, `plan_shots` already was callable regardless of the flag (the gate lived at the call site). After Phase 2b, same. Not a bug (callers must opt in by calling `plan_shots` at all), but the spec's promise is not kept literally. Either add `if self.tier != PipelineTier.ALIGNED: return ShotPlan()` with a WARN, or update the spec.

### N4. No test asserts the Streamlit sidebar actually invalidates `get_runner` when the tier radio flips

The new test `tests/ui/test_pipeline_runner_tier.py::test_runner_stores_tier` asserts the constructor arg works, but there is no smoke test that simulates `st.session_state["pipeline_tier"] = "aligned"` → `get_runner(tier="aligned")` → new runner. Given `@st.cache_resource` is a Streamlit-side concern the test infrastructure does not simulate, this is hard to test; leave as-is but document.

### N5. Telemetry smoke test uses caplog at INFO, but `logging.basicConfig` at module import time can mask it

**File:** `tests/ui/test_pipeline_runner_tier.py` (commit `2f3fb15`)

`src/ui/app.py:21` calls `logging.basicConfig(level=logging.INFO)` at module import. If any test accidentally imports `src.ui.app` before the caplog fixture attaches, subsequent caplog handlers may miss the line depending on root-logger config. Current test passes (verified by `pytest -q`), but this is fragile to test-import order.

## Spec coverage matrix

| Spec requirement | Commit | Test | Status |
|---|---|---|---|
| **Phase 2a** | | | |
| `ScriptSegment.segment_id: str` uuid4 default | `73c5144` | `tests/pipeline/test_brief_processor.py` | OK |
| `ShotPlan.shots_by_segment: dict[str, list[Shot]]` | `f529702` | `tests/pipeline/test_shot_planner.py:28` | OK (but see C1: `scripts/eval_alignment.py:261` not migrated) |
| `ShotPlanner` input validation: negative duration, non-monotonic, empty queries, missing keys, zero seg duration | `6a7be2a` | `tests/pipeline/test_shot_planner.py` (5 tests) | OK |
| `_select_all_shot_plan` plumbs style_anchor for first_clip / reference_clip / average | `5fcf9cd` | `tests/pipeline/test_asset_selector_per_shot.py` | **PARTIAL** — "average" is silently unsupported (I2) |
| `SegmentAssets.shots: list[Shot] \| None` | `f795c6c` | `tests/pipeline/test_asset_selector_per_shot.py` | OK |
| `_select_for_shot` returns runner-up alternatives; `_select_for_shot_plan` populates per-clip alternatives + `sa.shots` | `671daa3` | `tests/pipeline/test_asset_selector_per_shot.py::test_shot_plan_populates_alternatives` + `test_shot_plan_stores_shots_on_segment_assets` | OK at data level; winner style_score is 0.0, alts are real (I1) |
| `replace_clip_in_selection` branches on `sa.shots[i]` to recompute trim spec | `31dc7c5` | `tests/ui/test_pipeline_runner_replace.py` (2 tests) | OK at function level; **C2 — the written trim_spec is ignored by the downstream `_prepare_clips`** |
| Integration assertions in `tests/pipeline/test_aligned_v1_integration.py` | `29dbecd` | ibid | OK |
| Harness rerun L2 ≥ 83 | `93a2bf3` | `reports/phase2a-regression-2026-04-14/` | OK at metric level (89.1), but see C2 for the caveat that the rendered artifact is not what the grader timeline claims |
| Docs: ADR-010, ARCHITECTURE.md | `2734c33` | — | OK |
| **Phase 2b** | | | |
| `PipelineTier(str, Enum)` with FAST / ALIGNED | `4c4a891` | `tests/config/test_pipeline_tier.py::test_tier_enum_values` | OK |
| `enable_shot_planner`/`enable_vision_judge` as computed `@property` on `Settings`, drop-in | `4c4a891` | `tests/config/test_pipeline_tier.py` (4 tests) | OK; verified by hand: kwarg rejected with `extra_forbidden`, attribute-write rejected with "no setter", `ENABLE_SHOT_PLANNER` env var ignored as promised |
| `PipelineRunner(tier=...)` constructor arg, stores `self.tier`, logs INFO | `f6eb614` | `tests/ui/test_pipeline_runner_tier.py::test_runner_stores_tier` + caplog smoke | OK; minor: `plan_shots` not gated on `self.tier` (N3) |
| `scripts/eval_alignment.py` uses `PipelineRunner(tier=PipelineTier.ALIGNED)` | `b780ff9` | dry-run import verified `_build_aligned_v1_runner()` returns a callable | OK |
| Streamlit sidebar Quality Tier radio + cost disclosure | `a1db3d3` | — (no UI test) | OK by inspection |
| `@st.cache_resource get_runner(tier: str)` keyed by tier | `a1db3d3` | — | OK by inspection; see I5 for the documented memory residency |
| All 640+ existing tests pass without modification | — | `pytest -q` → 665 passed, 48 skipped | OK |
| ARCHITECTURE.md one-line note | `5ddcf3f` | — | OK |

## Out-of-scope observations

1. **`PipelineRunner._prepare_clips` vs `Stage2Pipeline._prepare_clips` divergence** (root of C2). Pre-existing debt from the cut-rhythm merge. The two copies are 90% identical but the UI copy is missing two features (cut-rhythm `clip_trim_specs` branch and shot-plan support). Either delete the UI copy or mark it authoritatively as "UI-only simplified path, does not support aligned tier" in the docstring.

2. **`_select_for_shot` winner `style_score=0.0` hardcode** is an explicit TODO from Phase 1 Task 7 that is now due for clean-up — Phase 2a's alternatives path made the gap visible (I1).

3. **Layer 1 smoke test status.** Given that `aligned_v1` Layer 1 was silently running in fallback mode due to C1, the "L1 smoke test only" disclaimer becomes "L1 smoke test is not testing anything meaningful for the aligned variant." Either fix C1 and re-label L1 as a real signal, or strike L1 from the aligned variant reports.

4. **`SelectionResult.style_anchor_embedding`** carries the actual anchor for downstream consumers even when `anchor_mode="none"` (I4). Harmless but inconsistent.

5. **`PipelineRunner.__init__` does not validate `tier`** — passing a non-`PipelineTier` value (e.g., the string `"aligned"` instead of `PipelineTier.ALIGNED`) will fail at `effective_tier.value` with AttributeError. The Streamlit caller and the eval harness both pass the enum, so this is not currently reachable; consider a defensive `PipelineTier(tier)` coercion if a CLI is added in Phase 2c or later.

6. **`_ManagedRunner.__init__` stores `self._tier` but base `PipelineRunner.__init__` stores `self.tier`** (`src/ui/app.py:29` vs `src/ui/pipeline_runner.py:131`). Two attributes for the same datum. Remove `self._tier = tier` from the subclass.

7. **`tests/ui/test_pipeline_runner_replace.py::test_replace_clip_shot_plan_recomputes_trim_from_shot_duration`** asserts the `TrimSpec` is recomputed correctly in memory, which is exactly the right level — but it does not chain through to `_prepare_clips` and therefore could not catch C2. Adding a render-level assertion (mock `_trim_clip_to_duration` and assert it was called with the shot duration, not the natural duration) would have.

## Appendix: verifications performed

- `pytest tests/ -q -x` → 665 passed, 48 skipped, 109.78s. Clean.
- `python -c "from src.config import Settings, PipelineTier; ..."` → computed properties behave correctly; kwarg rejected with `extra_forbidden`; attribute-write rejected with "no setter"; `ENABLE_SHOT_PLANNER=true` env var ignored (pipeline_tier stays FAST).
- `python -c "from eval_alignment import _build_aligned_v1_runner; _build_aligned_v1_runner()"` → returns a callable without error. Dry-run only; no Gemini calls executed.
- Grep `settings\.enable_` across `src/` → only two hits, both the property definitions in `src/config.py`. No lingering write sites.
- Grep `shots_for_segment\(` across repo → one stale call site in `scripts/eval_alignment.py:261` (see C1).
- `git log --oneline main..HEAD` → 30 commits, all accounted for in the phase roadmap.
