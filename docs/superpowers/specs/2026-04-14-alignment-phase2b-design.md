# Alignment Phase 2b — Tiered quality toggle (Fast / Aligned)

**Date:** 2026-04-14
**Branch:** `feature/alignment-eval-harness`
**Prior work:** Phase 1 shot-plan retrieval, Phase 1.5 VisionJudge fixes, Phase 2a segment identity + scene replacement (L2 overall 74.0 → 83.7)
**Full Phase 2 roadmap:** memory `project_alignment_redesign.md`

## Goal

Expose a user-visible quality tier selector in the Streamlit sidebar and carry the selected tier through `PipelineRunner` construction so that selecting "Aligned" enables both `enable_shot_planner` and `enable_vision_judge` for that run. Selecting "Fast" (the default) preserves today's production behavior unchanged.

No code paths, defaults, or existing tests change in the Fast tier. All 640+ passing tests must continue to pass.

## Background

Phase 1 + 1.5 + 2a delivered a complete aligned pipeline path behind two feature flags (`settings.enable_shot_planner`, `settings.enable_vision_judge`), both defaulting to `False`. Phase 2a confirmed the aligned path is production-safe (scene replacement works, style anchors are plumbed, segment identity is stable). The Phase 2 roadmap decision for Phase 2b is opt-in via tiered toggle: keep both defaults `False`, surface a UI toggle that flips both flags together for a single run, and do not migrate existing briefs.

The current `PipelineRunner.__init__` reads `settings.enable_vision_judge` and `settings.enable_shot_planner` at construction time (lines 129, 175 of `src/ui/pipeline_runner.py`). The global `settings` object is process-wide. Today both flags are `False` and nothing changes them. Phase 2b must introduce per-run tier selection without mutating the global `settings` object, to keep multi-user safety and test isolation.

There is no production CLI entry point today — all user interaction is through Streamlit. The only CLI that touches these flags is `scripts/eval_alignment.py` (the eval harness), which already has its own `--variant` mechanism and is out of scope for this phase. The tier toggle is therefore UI-only for Phase 2b.

## Architecture

Two layered changes:

1. **Tier enum in `src/config.py`.** A `PipelineTier` enum with two members. `Settings` gains a `pipeline_tier` field that defaults to `PipelineTier.FAST`. `enable_shot_planner` and `enable_vision_judge` become computed properties derived from `pipeline_tier`, replacing the existing plain `bool` fields. Every existing call site in `src/` that reads `settings.enable_shot_planner` or `settings.enable_vision_judge` continues to work without change.

2. **Tier argument on `PipelineRunner`.** `PipelineRunner.__init__` accepts an optional `tier: PipelineTier | None = None` parameter. When `None`, it reads `settings.pipeline_tier` as today. When passed explicitly, it overrides. The Streamlit app passes the tier from session state at runner construction. Because `get_runner()` in `src/ui/app.py` is `@st.cache_resource`, a tier change invalidates the cache and forces a new runner — this is the correct behavior (the new runner wires VisionJudge or not based on tier).

The Streamlit sidebar gains a radio selector placed in the existing "Pipeline Settings" section (after Anchor Mode, before Tags). Selecting a tier updates session state and clears the cached runner, triggering a rerun with the new tier active.

## Components

### `PipelineTier` enum (`src/config.py`)

Add above the `Settings` class:

```python
from enum import Enum

class PipelineTier(str, Enum):
    FAST = "fast"
    ALIGNED = "aligned"
```

Using `str, Enum` makes the value JSON-serializable and usable directly as a Pydantic field without a custom validator.

### `Settings` changes (`src/config.py`)

Replace the two plain `bool` fields with a tier field and computed properties:

```python
class Settings(BaseSettings):
    ...
    pipeline_tier: PipelineTier = PipelineTier.FAST
    vision_judge_top_k: int = 12
    vision_judge_on_error: Literal["fail", "fallback"] = "fallback"
    shot_planner_target_seconds: float = 1.5

    @property
    def enable_shot_planner(self) -> bool:
        return self.pipeline_tier == PipelineTier.ALIGNED

    @property
    def enable_vision_judge(self) -> bool:
        return self.pipeline_tier == PipelineTier.ALIGNED
```

The existing environment variable `ENABLE_SHOT_PLANNER` and `ENABLE_VISION_JUDGE` are retired. Any `.env` files or deploy configs that set them will silently have no effect — this is acceptable because those env vars were only set for development experiments, never in production. A warning note in the commit message is sufficient.

Backwards compatibility: every call site that reads `settings.enable_shot_planner` or `settings.enable_vision_judge` continues to work identically (they are still attributes on the settings object, just computed instead of stored).

### `PipelineRunner.__init__` (`src/ui/pipeline_runner.py`)

Change the constructor signature:

```python
def __init__(self, tier: PipelineTier | None = None) -> None:
    from src.config import PipelineTier as _Tier
    effective_tier = tier if tier is not None else settings.pipeline_tier
    _enable_shot_planner = effective_tier == _Tier.ALIGNED
    _enable_vision_judge = effective_tier == _Tier.ALIGNED

    logger.info("PipelineRunner starting with tier=%s", effective_tier.value)

    self.tier = effective_tier
    ...
    if _enable_vision_judge:
        from google import genai
        ...
        vision_judge = VisionJudge(genai_client=genai_client)
    else:
        vision_judge = None
    ...
```

The two local booleans replace the `settings.enable_*` reads that were previously inline. The `self.tier` attribute is stored so the UI can display which tier is active and tests can assert on it.

`plan_shots` already gates on `settings.enable_shot_planner`. After this change, the method should gate on `self.tier == PipelineTier.ALIGNED` instead of reading the global setting. This keeps per-instance tier self-contained.

### `get_runner()` and tier invalidation (`src/ui/app.py`)

`get_runner()` is `@st.cache_resource`. To support tier switching, convert it to accept `tier` as a cache key:

```python
@st.cache_resource
def get_runner(tier: str = PipelineTier.FAST.value) -> _ManagedRunner:
    """Create a PipelineRunner for the given tier (cached per tier value)."""
    from src.config import PipelineTier
    return _ManagedRunner(tier=PipelineTier(tier))
```

Passing `tier` as a `str` (the enum's `.value`) rather than the enum itself keeps `st.cache_resource` hashing simple and deterministic. The call site reads the tier from session state:

```python
selected_tier = st.session_state.get("pipeline_tier", PipelineTier.FAST.value)
st.session_state["pipeline_runner"] = get_runner(tier=selected_tier)
```

Because `st.cache_resource` caches per unique argument combination, `get_runner("fast")` and `get_runner("aligned")` are two independent cached objects. Switching from Fast to Aligned constructs a new runner (with VisionJudge initialized); switching back reuses the previously cached Fast runner. This avoids reconstructing the Fast runner (with its DB connection and embedding service) on every toggle.

The existing `if st.session_state.get("pipeline_runner") is None` initialization guard in `app.py` is replaced by always calling `get_runner(tier=selected_tier)` — because `st.cache_resource` is idempotent, this is safe and ensures the runner always matches the current tier.

### Sidebar tier selector (`src/ui/app.py`)

Add the selector in the "Pipeline Settings" sidebar section, after Anchor Mode and before the Tags input:

```python
_TIER_OPTIONS = {
    "Fast (default)": PipelineTier.FAST.value,
    "Aligned (higher quality, slower)": PipelineTier.ALIGNED.value,
}
_tier_label = st.sidebar.radio(
    "Quality Tier",
    list(_TIER_OPTIONS.keys()),
    index=0,
    key="pipeline_tier_label",
    help="Aligned mode adds ~60–90s per ad via shot planning and vision-based clip reranking.",
)
selected_tier = _TIER_OPTIONS[_tier_label]
st.session_state["pipeline_tier"] = selected_tier
```

When "Aligned" is selected, display a cost disclosure immediately below the radio:

```python
if selected_tier == PipelineTier.ALIGNED.value:
    st.sidebar.info(
        "Aligned mode makes ~5–15 Gemini vision calls per ad. "
        "Estimated cost: **$0.02–0.05 per ad**."
    )
```

The cost disclosure is **required**, not optional. Users must see the cost implication before the runner is constructed with VisionJudge enabled. The `st.sidebar.info` box appears inline below the tier radio, so it is visible before the user proceeds to Step 1.

### Session state key (`src/ui/state.py`)

The tier value is stored in session state under `"pipeline_tier"` (string, the enum's `.value`). `init_state` in `src/ui/state.py` should initialize this key to `PipelineTier.FAST.value` so it is always present:

```python
state.setdefault("pipeline_tier", PipelineTier.FAST.value)
```

This prevents `st.session_state.get("pipeline_tier", ...)` fallbacks from drifting.

### `_save_step1_form` / `_save_step2_form` (`src/ui/views/generate.py`)

No changes. The tier is a sidebar setting, not a per-brief form field. It does not belong in `_form` or `_form_segments`. It persists in session state for the life of the browser session.

### Telemetry

`PipelineRunner.__init__` logs the effective tier at INFO level as shown above:

```python
logger.info("PipelineRunner starting with tier=%s", effective_tier.value)
```

This appears in the application log on every runner construction event, making it easy to grep for which tier was used in a given session. No additional telemetry infrastructure is required.

## Data flow

```
User selects "Aligned" in sidebar radio
  → st.session_state["pipeline_tier"] = "aligned"
  → app.py calls get_runner(tier="aligned")
  → st.cache_resource returns cached _ManagedRunner("aligned") or constructs new one
    → PipelineRunner.__init__(tier=PipelineTier.ALIGNED)
      → _enable_vision_judge = True → VisionJudge constructed
      → logger.info("PipelineRunner starting with tier=aligned")
  → st.session_state["pipeline_runner"] = runner
  → UI proceeds with aligned runner; plan_shots runs; VisionJudge reranks

User switches back to "Fast (default)"
  → st.session_state["pipeline_tier"] = "fast"
  → get_runner(tier="fast") → returns previously cached fast runner (no reconstruction)
  → Aligned runner remains alive in cache until Streamlit process restarts
```

## Error handling

- **Gemini unavailable at VisionJudge construction time** (bad API key, network error): the exception propagates out of `get_runner()`. Streamlit will show an unhandled exception in the UI. This is acceptable — the user will see a clear error and can switch back to Fast. A follow-up could wrap the construction in a try/except that falls back to Fast with a sidebar warning, but that is out of scope for Phase 2b.
- **`pipeline_tier` session state missing** (fresh session before `init_state` runs): `st.session_state.get("pipeline_tier", PipelineTier.FAST.value)` defaults to Fast. No crash.
- **`PipelineTier` constructed from an unknown string** (stale browser session after a code deploy that changes the enum): `PipelineTier("unknown")` raises `ValueError`. The `get_runner()` call fails. `init_state` running on the next full reload will reset the key to `FAST`. This is an edge case that resolves on page refresh.
- **Existing `ENABLE_SHOT_PLANNER=true` in `.env`**: has no effect after this change — pydantic-settings will not map it to any field. Log a startup warning if this can be detected (optional; not required for Phase 2b).

## Testing

### New unit tests

- `tests/config/test_pipeline_tier.py::test_tier_enum_values` — `PipelineTier.FAST.value == "fast"`, `PipelineTier.ALIGNED.value == "aligned"`, round-trip `PipelineTier("fast") == PipelineTier.FAST`
- `tests/config/test_pipeline_tier.py::test_settings_fast_tier_disables_flags` — `Settings(pipeline_tier=PipelineTier.FAST)` has `enable_shot_planner == False` and `enable_vision_judge == False`
- `tests/config/test_pipeline_tier.py::test_settings_aligned_tier_enables_flags` — `Settings(pipeline_tier=PipelineTier.ALIGNED)` has both `True`
- `tests/config/test_pipeline_tier.py::test_settings_default_is_fast` — `Settings()` defaults to `PipelineTier.FAST`
- `tests/ui/test_pipeline_runner_tier.py::test_runner_stores_tier` — `PipelineRunner(tier=PipelineTier.FAST)` sets `self.tier == PipelineTier.FAST`
- `tests/ui/test_pipeline_runner_tier.py::test_runner_fast_tier_skips_vision_judge` — mock `VisionJudge`; assert it is not constructed when `tier=PipelineTier.FAST`
- `tests/ui/test_pipeline_runner_tier.py::test_runner_aligned_tier_constructs_vision_judge` — mock `VisionJudge` and Gemini client; assert VisionJudge is constructed when `tier=PipelineTier.ALIGNED`
- `tests/ui/test_pipeline_runner_tier.py::test_runner_none_tier_reads_settings` — `Settings(pipeline_tier=PipelineTier.FAST)` injected; `PipelineRunner(tier=None)` resolves to Fast

### Regression guard

All 640+ existing tests must pass without modification. The computed properties on `Settings` are drop-in replacements for the previous `bool` fields — no test that reads `settings.enable_shot_planner` or `settings.enable_vision_judge` should require updating. Tests that construct `Settings(enable_shot_planner=True)` directly will break because that field no longer exists as a settable parameter; those tests (if any) must be updated to use `Settings(pipeline_tier=PipelineTier.ALIGNED)`.

Run to verify: `PYTHONPATH=. .venv/bin/pytest tests/ -x -q`

### ARCHITECTURE.md follow-up

After this spec is implemented, `docs/ARCHITECTURE.md` should receive a one-line note in the pipeline settings section: "Quality tier is selected via the Streamlit sidebar (`PipelineTier.FAST` or `PipelineTier.ALIGNED`); Aligned enables shot planning and vision-based reranking for higher quality at ~60–90s extra latency." This is a follow-up task for the implementing session, not part of the spec deliverable.

## Out of scope (explicitly)

Per Phase 2 roadmap in memory, deferred to later sub-phases:

- Re-measuring quality metrics (already done in Phase 1.5 + 2a; L2 83.7 is the accepted bar)
- Narration rewrite loop → **Phase 2d**
- Step-3 UI badges for shot plan / judge verdicts / "rewritten" badge → **Phase 2c**
- Re-running VisionJudge on single-clip replacement → **Phase 2c**
- Per-segment tier selection (whole-run only; the toggle is run-level)
- A third `premium` tier (two tiers are sufficient for Phase 2b)
- Production CLI `--tier` flag (no production CLI exists today; eval harness already has `--variant`)
- Changing the default tier (stays `PipelineTier.FAST`)
- Automatic migration of existing briefs to the aligned path
- Judge prompt tuning → deferred
- `docs/ARCHITECTURE.md` update → follow-up in implementing session, blocked from this spec's subagent scope

## Success criteria

1. `PipelineTier` enum exists in `src/config.py` with `FAST` and `ALIGNED` members
2. `Settings.enable_shot_planner` and `Settings.enable_vision_judge` are computed properties derived from `pipeline_tier`; `Settings()` still returns `False` for both by default
3. `PipelineRunner.__init__` accepts `tier: PipelineTier | None` and logs the effective tier at INFO on construction
4. Selecting "Aligned" in the Streamlit sidebar constructs a runner with VisionJudge initialized and `self.tier == PipelineTier.ALIGNED`
5. Selecting "Fast (default)" preserves current production behavior (VisionJudge is None, shot planner is not invoked)
6. Cost disclosure (`$0.02–0.05 per ad`) is visible in the sidebar whenever "Aligned" is selected, before the user starts a run
7. `get_runner(tier=...)` is `@st.cache_resource`-keyed by tier string; switching tiers does not destroy the other tier's cached runner
8. All 640+ existing tests pass without modification (except any tests that set `enable_shot_planner=True` directly on `Settings`, which must be updated to use `pipeline_tier=PipelineTier.ALIGNED`)
9. New unit tests (tier enum round-trip, computed properties, runner constructor, runner tier mutation) all pass
10. `ARCHITECTURE.md` one-line note is added in the implementing session (tracked as follow-up, not a gate for this spec)
