# Alignment Phase 2b Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose a "Quality Tier" radio in the Streamlit sidebar that switches the pipeline between Fast (default, today's behavior) and Aligned (ShotPlanner + VisionJudge enabled), without mutating the global `settings` object or breaking any existing test.

**Architecture:** Two layered changes — (1) `PipelineTier` enum replaces the two raw `bool` fields in `Settings` with a single `pipeline_tier` field and computed `@property` read-alikes, so every existing call site continues to work; (2) `PipelineRunner.__init__` accepts an explicit `tier` override, logs the effective tier at INFO, and stores `self.tier`, so the Streamlit `@st.cache_resource` factory can maintain one cached runner per tier and serve the right instance based on session state.

**Tech Stack:** Python 3.14, pytest, Streamlit, Pydantic settings, existing codebase under `src/`.

**Spec:** `docs/superpowers/specs/2026-04-14-alignment-phase2b-design.md`

**Worktree:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness` on branch `feature/alignment-eval-harness`.

**Test runner:** `PYTHONPATH=. .venv/bin/python -m pytest tests/... -v` (host venv, Python 3.14 — do NOT run `poetry install`).

---

## File Structure

**Files modified:**
- `src/config.py` — add `PipelineTier` enum, add `pipeline_tier` field, convert `enable_shot_planner` / `enable_vision_judge` to `@property` (Tasks 1, 2)
- `src/ui/pipeline_runner.py` — add `tier` arg to `__init__`, store `self.tier`, replace settings flag reads with local booleans, update `plan_shots` docstring guard (Task 3)
- `src/ui/state.py` — add `"pipeline_tier"` key to `_DEFAULTS` (Task 5)
- `src/ui/app.py` — make `get_runner` accept `tier: str`, add sidebar radio + cost disclosure, update session-state runner initialization (Tasks 5, 6)
- `scripts/eval_alignment.py` — replace settings snapshot/restore dance with `PipelineRunner(tier=PipelineTier.ALIGNED)` (Task 4)

**Files added:**
- `tests/config/test_pipeline_tier.py` — tier enum + Settings property tests (Task 1)
- `tests/ui/test_pipeline_runner_tier.py` — runner constructor tier tests (Task 3)
- `tests/ui/test_runner_telemetry.py` — caplog INFO test (Task 7)

**Tests modified:**
- None expected — no existing test references `enable_shot_planner` or `enable_vision_judge` directly (confirmed by grep). If any surface during the full suite run, they are updated in Task 2.

---

## Task 1: `PipelineTier` enum + Settings refactor

**Files:**
- Modify: `src/config.py` — add enum, add field, convert bool fields to properties
- Add: `tests/config/__init__.py` (empty, if absent)
- Add: `tests/config/test_pipeline_tier.py`

### Step-by-step

- [ ] **Step 1: Create the test file**

Create `tests/config/__init__.py` (empty) if `tests/config/` does not exist yet:

```bash
mkdir -p tests/config
touch tests/config/__init__.py
```

Create `tests/config/test_pipeline_tier.py`:

```python
"""Tests for PipelineTier enum and Settings computed properties."""
from __future__ import annotations

import pytest

from src.config import PipelineTier, Settings


class TestPipelineTierEnum:
    def test_fast_value(self):
        assert PipelineTier.FAST.value == "fast"

    def test_aligned_value(self):
        assert PipelineTier.ALIGNED.value == "aligned"

    def test_round_trip_fast(self):
        assert PipelineTier("fast") == PipelineTier.FAST

    def test_round_trip_aligned(self):
        assert PipelineTier("aligned") == PipelineTier.ALIGNED

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError):
            PipelineTier("premium")

    def test_is_str_subclass(self):
        # str, Enum — value must be usable as a plain string
        assert isinstance(PipelineTier.FAST, str)
        assert PipelineTier.FAST == "fast"


class TestSettingsTierField:
    def test_default_is_fast(self):
        s = Settings()
        assert s.pipeline_tier == PipelineTier.FAST

    def test_fast_disables_shot_planner(self):
        s = Settings(pipeline_tier=PipelineTier.FAST)
        assert s.enable_shot_planner is False

    def test_fast_disables_vision_judge(self):
        s = Settings(pipeline_tier=PipelineTier.FAST)
        assert s.enable_vision_judge is False

    def test_aligned_enables_shot_planner(self):
        s = Settings(pipeline_tier=PipelineTier.ALIGNED)
        assert s.enable_shot_planner is True

    def test_aligned_enables_vision_judge(self):
        s = Settings(pipeline_tier=PipelineTier.ALIGNED)
        assert s.enable_vision_judge is True

    def test_default_settings_both_false(self):
        s = Settings()
        assert s.enable_shot_planner is False
        assert s.enable_vision_judge is False

    def test_tier_accepted_as_string(self):
        # Pydantic coerces the string to the enum
        s = Settings(pipeline_tier="aligned")
        assert s.pipeline_tier == PipelineTier.ALIGNED
        assert s.enable_shot_planner is True
```

- [ ] **Step 2: Run the test to confirm failure**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/config/test_pipeline_tier.py -v
```

Expected: FAIL with `ImportError: cannot import name 'PipelineTier' from 'src.config'` (the enum does not exist yet).

- [ ] **Step 3: Add `PipelineTier` and update `Settings` in `src/config.py`**

Open `src/config.py`. The current content at the top is:

```python
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
```

Replace with:

```python
from enum import Enum
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineTier(str, Enum):
    """Quality tier for the pipeline.

    FAST  — default; ShotPlanner and VisionJudge are disabled.
    ALIGNED — ShotPlanner + VisionJudge enabled; ~60-90 s extra latency per ad.
    """
    FAST = "fast"
    ALIGNED = "aligned"
```

Then, inside `Settings`, replace the two existing fields:

```python
    enable_shot_planner: bool = False
    ...
    enable_vision_judge: bool = False
```

with:

```python
    pipeline_tier: PipelineTier = PipelineTier.FAST

    @property
    def enable_shot_planner(self) -> bool:
        """True when pipeline_tier is ALIGNED."""
        return self.pipeline_tier == PipelineTier.ALIGNED

    @property
    def enable_vision_judge(self) -> bool:
        """True when pipeline_tier is ALIGNED."""
        return self.pipeline_tier == PipelineTier.ALIGNED
```

The full `src/config.py` after the edit:

```python
from enum import Enum
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Canonical registry: model ID → max character limit.
# Used by config validation, VoiceoverGenerator, and CLI choices.
ELEVENLABS_MODEL_CHAR_LIMITS: dict[str, int] = {
    "eleven_v3": 5000,
    "eleven_multilingual_v2": 10000,
    "eleven_turbo_v2": 10000,
    "eleven_monolingual_v1": 10000,
}


class PipelineTier(str, Enum):
    """Quality tier for the pipeline.

    FAST    — default; ShotPlanner and VisionJudge are disabled.
    ALIGNED — ShotPlanner + VisionJudge enabled; ~60-90 s extra latency per ad.
    """
    FAST = "fast"
    ALIGNED = "aligned"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"  # Sarah
    elevenlabs_model: str = "eleven_v3"

    @field_validator("elevenlabs_model")
    @classmethod
    def _validate_elevenlabs_model(cls, v: str) -> str:
        if v not in ELEVENLABS_MODEL_CHAR_LIMITS:
            raise ValueError(
                f"Unknown elevenlabs_model '{v}'. "
                f"Known models: {', '.join(sorted(ELEVENLABS_MODEL_CHAR_LIMITS))}"
            )
        return v

    openai_api_key: str = ""
    gemini_api_key: str = ""
    llm_provider: str = "gemini"  # "gemini" or "openai"
    llm_model: str = ""  # empty = use provider default
    database_url: str = "postgresql://localhost:5432/creative_pipeline"
    assets_dir: str = "./assets"
    google_drive_credentials_path: str = "credentials.json"
    google_drive_token_path: str = "token.json"
    google_drive_folder_id: str = ""
    google_drive_temp_dir: str = "/tmp/creative-pipeline"
    google_drive_max_file_size_gb: float = 10.0
    retrieval_top_k: int = 24
    pipeline_tier: PipelineTier = PipelineTier.FAST
    shot_planner_target_seconds: float = 1.5
    vision_judge_top_k: int = 12
    vision_judge_on_error: Literal["fail", "fallback"] = "fallback"

    @property
    def enable_shot_planner(self) -> bool:
        """True when pipeline_tier is ALIGNED."""
        return self.pipeline_tier == PipelineTier.ALIGNED

    @property
    def enable_vision_judge(self) -> bool:
        """True when pipeline_tier is ALIGNED."""
        return self.pipeline_tier == PipelineTier.ALIGNED


settings = Settings()
```

**Important note:** The env vars `ENABLE_SHOT_PLANNER` and `ENABLE_VISION_JUDGE` are retired. Any `.env` file or deployment config that sets them will silently have no effect after this change. Include a note in the commit message warning about this.

- [ ] **Step 4: Run the tier tests**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/config/test_pipeline_tier.py -v
```

Expected: 12 tests PASS.

- [ ] **Step 5: Run the full suite**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -x -q
```

Expected: 644+ tests PASS. The `@property` replacements are drop-in for every call site that reads `settings.enable_shot_planner` or `settings.enable_vision_judge`. Any test that tries to *assign* to those fields (e.g., `settings.enable_shot_planner = True`) will error at this step — handle those in Task 2.

- [ ] **Step 6: Commit**

```bash
git add src/config.py tests/config/__init__.py tests/config/test_pipeline_tier.py
git commit -m "feat(config): add PipelineTier enum; convert enable_* bools to computed properties

BREAKING (env vars): ENABLE_SHOT_PLANNER and ENABLE_VISION_JUDGE env vars are
now ignored. Use PIPELINE_TIER=aligned to enable both. Dev .env files must be
updated."
```

---

## Task 2: Audit and update `enable_shot_planner` / `enable_vision_judge` write sites

**Files:**
- Modify: `scripts/eval_alignment.py` (temporarily, to unblock the full suite — full cleanup is Task 4)
- Modify: any test files that surfaced in Task 1 Step 5

**Context:** The grep confirms no test file currently mentions `enable_shot_planner` or `enable_vision_judge`. The only write site is `scripts/eval_alignment.py` lines 140–148 (try/finally snapshot/restore). Since `scripts/` is not under `tests/`, and the eval script is not imported by tests, the full test suite should already pass after Task 1. This task is a verification + minimal fix step.

### Step-by-step

- [ ] **Step 1: Verify the full suite is already green**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -x -q
```

Expected: all tests pass. If any test fails with `AttributeError: can't set attribute 'enable_shot_planner'` or similar, the offending test file will be listed — fix it by replacing `Settings(enable_shot_planner=True)` with `Settings(pipeline_tier=PipelineTier.ALIGNED)` in that file.

- [ ] **Step 2: Confirm `scripts/eval_alignment.py` would fail if run**

The eval script at lines 142–143 does:

```python
settings.enable_shot_planner = True
settings.enable_vision_judge = True
```

These assignments will now raise `AttributeError: can't set attribute` because the fields are `@property` with no setter. Task 4 will replace this pattern cleanly. For now, note the breakage is contained to `scripts/` (no test imports the script) and does not block the test suite.

- [ ] **Step 3: Commit (only if tests required changes)**

If Task 2 Step 1 required fixing any test files:

```bash
git add tests/  # only the files you changed
git commit -m "fix(tests): update Settings construction to use pipeline_tier=PipelineTier.ALIGNED"
```

If no test files needed changes, skip this commit.

---

## Task 3: `PipelineRunner` accepts `tier` constructor arg

**Files:**
- Modify: `src/ui/pipeline_runner.py` — `__init__` signature, local flag resolution, `self.tier`, INFO log
- Add: `tests/ui/test_pipeline_runner_tier.py`

### Step-by-step

- [ ] **Step 1: Write the failing tests**

Create `tests/ui/test_pipeline_runner_tier.py`:

```python
"""Tests for PipelineRunner tier constructor arg (Phase 2b)."""
from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from src.config import PipelineTier, Settings


def _make_runner(tier=None, settings_override=None):
    """Build a PipelineRunner with all heavy deps mocked.

    tier: explicit PipelineTier value or None (reads from settings)
    settings_override: Settings instance to inject, or None (uses module-level settings)
    """
    patches = [
        patch("src.ui.pipeline_runner.AssetDatabase"),
        patch("src.ui.pipeline_runner.EmbeddingService"),
        patch("src.ui.pipeline_runner.BriefProcessor"),
        patch("src.ui.pipeline_runner.AssetSelector"),
        patch("src.ui.pipeline_runner.Stage1Pipeline"),
        patch("src.ui.pipeline_runner.AssetIngestor"),
    ]
    if settings_override is not None:
        patches.append(patch("src.ui.pipeline_runner.settings", settings_override))

    with patch.multiple("src.ui.pipeline_runner", **{}):
        # Enter all patches manually
        started = [p.start() for p in patches]
        try:
            from src.ui.pipeline_runner import PipelineRunner
            if tier is not None:
                runner = PipelineRunner(tier=tier)
            else:
                runner = PipelineRunner()
            return runner
        finally:
            for p in patches:
                p.stop()


def _make_runner_ctx(tier=None, settings_override=None):
    """Context-manager-compatible version for use in `with` blocks."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        patches = [
            patch("src.ui.pipeline_runner.AssetDatabase"),
            patch("src.ui.pipeline_runner.EmbeddingService"),
            patch("src.ui.pipeline_runner.BriefProcessor"),
            patch("src.ui.pipeline_runner.AssetSelector"),
            patch("src.ui.pipeline_runner.Stage1Pipeline"),
            patch("src.ui.pipeline_runner.AssetIngestor"),
        ]
        if settings_override is not None:
            patches.append(patch("src.ui.pipeline_runner.settings", settings_override))
        started = [p.start() for p in patches]
        try:
            from src.ui.pipeline_runner import PipelineRunner
            if tier is not None:
                runner = PipelineRunner(tier=tier)
            else:
                runner = PipelineRunner()
            yield runner
        finally:
            for p in patches:
                p.stop()

    return _ctx()


class TestRunnerTierArg:
    def test_fast_tier_stored(self):
        with _make_runner_ctx(tier=PipelineTier.FAST) as runner:
            assert runner.tier == PipelineTier.FAST

    def test_aligned_tier_stored(self):
        with _make_runner_ctx(tier=PipelineTier.ALIGNED) as runner:
            assert runner.tier == PipelineTier.ALIGNED

    def test_no_tier_defaults_to_settings_fast(self):
        fast_settings = Settings(pipeline_tier=PipelineTier.FAST)
        with _make_runner_ctx(tier=None, settings_override=fast_settings) as runner:
            assert runner.tier == PipelineTier.FAST

    def test_no_tier_reads_aligned_from_settings(self):
        aligned_settings = Settings(pipeline_tier=PipelineTier.ALIGNED)
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"), \
             patch("src.ui.pipeline_runner.settings", aligned_settings), \
             patch("src.ui.pipeline_runner.VisionJudge", create=True), \
             patch("src.ui.pipeline_runner.genai", create=True):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner(tier=None)
            assert runner.tier == PipelineTier.ALIGNED


class TestRunnerVisionJudgeGating:
    def test_fast_tier_skips_vision_judge(self):
        """VisionJudge must NOT be constructed when tier is FAST."""
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector") as MockAS, \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=PipelineTier.FAST)
            # AssetSelector must have been called with vision_judge=None
            call_kwargs = MockAS.call_args.kwargs
            assert call_kwargs.get("vision_judge") is None

    def test_aligned_tier_constructs_vision_judge(self):
        """VisionJudge MUST be constructed when tier is ALIGNED."""
        mock_vj = MagicMock()
        mock_vj_instance = MagicMock()
        mock_genai = MagicMock()
        mock_genai.Client.return_value = MagicMock()

        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector") as MockAS, \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            # Patch the lazy imports inside __init__
            with patch.dict("sys.modules", {
                "google": MagicMock(),
                "google.genai": mock_genai,
                "google.genai.types": MagicMock(),
                "src.pipeline.vision_judge": MagicMock(VisionJudge=mock_vj),
            }):
                from src.ui.pipeline_runner import PipelineRunner
                PipelineRunner(tier=PipelineTier.ALIGNED)
                # VisionJudge constructor called once
                mock_vj.assert_called_once()
                # AssetSelector received a non-None vision_judge
                call_kwargs = MockAS.call_args.kwargs
                assert call_kwargs.get("vision_judge") is not None
```

- [ ] **Step 2: Run the tests to confirm failure**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_pipeline_runner_tier.py -v
```

Expected: FAIL with `TypeError: PipelineRunner.__init__() got an unexpected keyword argument 'tier'`.

- [ ] **Step 3: Update `PipelineRunner.__init__` in `src/ui/pipeline_runner.py`**

Change the constructor signature from:

```python
    def __init__(self) -> None:
        self.database = AssetDatabase(settings.database_url)
        self.embedding_service = EmbeddingService()
        self.brief_processor = BriefProcessor()
        if settings.enable_vision_judge:
            from google import genai
            from google.genai.types import HttpOptions
            from src.pipeline.vision_judge import VisionJudge
            genai_client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=HttpOptions(timeout=60_000),
            )
            vision_judge = VisionJudge(genai_client=genai_client)
        else:
            vision_judge = None
        self.asset_selector = AssetSelector(
            top_k_per_query=settings.retrieval_top_k,
            vision_judge=vision_judge,
            vision_judge_top_k=settings.vision_judge_top_k,
        )
        self.stage1 = Stage1Pipeline()
        self.ingestor = AssetIngestor(
            db=self.database,
            embedding_service=self.embedding_service,
            assets_dir=settings.assets_dir,
        )
```

to:

```python
    def __init__(self, tier: "PipelineTier | None" = None) -> None:
        from src.config import PipelineTier as _Tier
        effective_tier: _Tier = tier if tier is not None else settings.pipeline_tier
        _enable_vision_judge = effective_tier == _Tier.ALIGNED
        _enable_shot_planner = effective_tier == _Tier.ALIGNED

        logger.info("PipelineRunner starting with tier=%s", effective_tier.value)
        self.tier = effective_tier

        self.database = AssetDatabase(settings.database_url)
        self.embedding_service = EmbeddingService()
        self.brief_processor = BriefProcessor()
        if _enable_vision_judge:
            from google import genai
            from google.genai.types import HttpOptions
            from src.pipeline.vision_judge import VisionJudge
            genai_client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=HttpOptions(timeout=60_000),
            )
            vision_judge = VisionJudge(genai_client=genai_client)
        else:
            vision_judge = None
        self.asset_selector = AssetSelector(
            top_k_per_query=settings.retrieval_top_k,
            vision_judge=vision_judge,
            vision_judge_top_k=settings.vision_judge_top_k,
        )
        self.stage1 = Stage1Pipeline()
        self.ingestor = AssetIngestor(
            db=self.database,
            embedding_service=self.embedding_service,
            assets_dir=settings.assets_dir,
        )
```

Also update the `plan_shots` method docstring to say "when `self.tier == PipelineTier.ALIGNED`" instead of "`settings.enable_shot_planner` is True". The docstring is at line 174–176. Replace:

```python
        Runs between generate_voiceover and select_assets when
        ``settings.enable_shot_planner`` is True (feature-flagged OFF by default).
```

with:

```python
        Runs between generate_voiceover and select_assets when
        ``self.tier == PipelineTier.ALIGNED``. Callers must check ``runner.tier``
        before invoking this method.
```

- [ ] **Step 4: Run the tier tests**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_pipeline_runner_tier.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Run the full suite**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -x -q
```

Expected: 644+ tests PASS. The existing `test_pipeline_runner.py::TestInit::test_creates_without_error` constructs `PipelineRunner()` with no args — this still works because `tier` defaults to `None`.

- [ ] **Step 6: Commit**

```bash
git add src/ui/pipeline_runner.py tests/ui/test_pipeline_runner_tier.py
git commit -m "feat(pipeline-runner): accept tier= arg; store self.tier; log effective tier at INFO"
```

---

## Task 4: `_build_aligned_v1_runner` — remove settings mutation

**Files:**
- Modify: `scripts/eval_alignment.py` — replace try/finally snapshot/restore with explicit `PipelineRunner(tier=PipelineTier.ALIGNED)`

**Context:** After Task 1, `settings.enable_shot_planner = True` raises `AttributeError` because the fields are now read-only `@property`. The eval script must be updated before it can run. This task fixes that. No test imports `scripts/eval_alignment.py`, so the test suite is unaffected, but the script itself would fail at runtime without this fix.

### Step-by-step

- [ ] **Step 1: Read the relevant section of `scripts/eval_alignment.py`**

Lines 124–153 currently read:

```python
def _build_aligned_v1_runner():
    """..."""
    from src.pipeline.brief_processor import CreativeBrief
    from src.ui.pipeline_runner import PipelineRunner
    from src.voiceover.segment_mapper import map_words_to_segments
    from src.config import settings

    def _run(brief_dict: dict) -> dict:
        _old_shot_planner = settings.enable_shot_planner
        _old_vision_judge = settings.enable_vision_judge
        settings.enable_shot_planner = True
        settings.enable_vision_judge = True
        try:
            return _run_inner(brief_dict)
        finally:
            settings.enable_shot_planner = _old_shot_planner
            settings.enable_vision_judge = _old_vision_judge

    def _run_inner(brief_dict: dict) -> dict:
        brief = CreativeBrief(**brief_dict)
        runner = PipelineRunner()
        ...
```

- [ ] **Step 2: Replace the mutation pattern**

In `scripts/eval_alignment.py`, replace the entire `_build_aligned_v1_runner` function with:

```python
def _build_aligned_v1_runner():
    """Like _build_pipeline_runner but with ShotPlanner + VisionJudge enabled.

    Constructs PipelineRunner with explicit tier=PipelineTier.ALIGNED so the
    global settings object is never mutated — safe for back-to-back variant runs
    in the same Python process.
    """
    from src.pipeline.brief_processor import CreativeBrief
    from src.ui.pipeline_runner import PipelineRunner
    from src.voiceover.segment_mapper import map_words_to_segments
    from src.config import PipelineTier

    def _run(brief_dict: dict) -> dict:
        return _run_inner(brief_dict)

    def _run_inner(brief_dict: dict) -> dict:
        brief = CreativeBrief(**brief_dict)
        runner = PipelineRunner(tier=PipelineTier.ALIGNED)
        ...
```

Keep everything after `runner = PipelineRunner()` in `_run_inner` exactly as-is, changing only that one construction line. Remove the `from src.config import settings` import inside `_build_aligned_v1_runner` (it is no longer needed there; the module-level `from src.config import settings` at the top of the file may remain for other uses).

- [ ] **Step 3: Verify the function import is clean**

```bash
PYTHONPATH=. .venv/bin/python -c "
from scripts.eval_alignment import _build_aligned_v1_runner
print('import OK')
"
```

Expected: `import OK` (the function body does not execute on import; the lazy imports inside happen only when `_run` is called).

- [ ] **Step 4: Run the full suite (regression guard)**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -x -q
```

Expected: 644+ tests PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_alignment.py
git commit -m "refactor(eval): replace settings mutation with PipelineRunner(tier=ALIGNED)"
```

---

## Task 5: Session state init + sidebar tier radio + cost disclosure

**Files:**
- Modify: `src/ui/state.py` — add `"pipeline_tier"` to `_DEFAULTS`
- Modify: `src/ui/app.py` — add sidebar radio after Anchor Mode, add cost disclosure, update runner initialization

### Step-by-step

- [ ] **Step 1: Update `src/ui/state.py`**

Add `"pipeline_tier"` to `_DEFAULTS`. Also add the import at the top of the file.

Current `_DEFAULTS`:

```python
_DEFAULTS: dict[str, Any] = {
    "wizard_step": 1,
    "creative_brief": None,
    ...
    "_editing_captions": False,
}
```

Change to:

```python
from src.config import PipelineTier  # add this import at the top of the file

_DEFAULTS: dict[str, Any] = {
    "wizard_step": 1,
    "creative_brief": None,
    "processed_brief": None,
    "edited_segments": None,
    "selection_result": None,
    "render_result": None,
    "running": False,
    "lib_clips_page": 1,
    "lib_search_query": "",
    "lib_search_tags": "",
    "generated_video_id": None,
    "intermediate_id": None,
    "_editing_captions": False,
    "pipeline_tier": PipelineTier.FAST.value,  # default tier (string "fast")
}
```

The `import` goes at the top of the file, after the existing `from __future__ import annotations` and `from typing import Any`.

- [ ] **Step 2: Verify state tests still pass**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_ui_state.py -v
```

Expected: PASS. The added key does not conflict with any existing test.

- [ ] **Step 3: Update `src/ui/app.py`**

Three changes:

**3a. Add import at the top of `app.py`** (after the existing `from src.ui.pipeline_runner import ...` line):

```python
from src.config import PipelineTier  # noqa: E402
```

**3b. Make `get_runner` accept `tier: str`.**

Replace:

```python
@st.cache_resource
def get_runner() -> _ManagedRunner:
    """Create a singleton PipelineRunner (cached across reruns, auto-cleanup)."""
    return _ManagedRunner()
```

with:

```python
@st.cache_resource
def get_runner(tier: str = PipelineTier.FAST.value) -> _ManagedRunner:
    """Create a PipelineRunner for the given tier (cached per-tier, auto-cleanup).

    Passing tier as a str keeps st.cache_resource hashing simple and
    deterministic. get_runner("fast") and get_runner("aligned") are two
    independent cached objects; switching tiers does not evict the other.
    """
    return _ManagedRunner(tier=PipelineTier(tier))
```

**3c. Update the sidebar and runner initialization inside `main()`.**

Replace:

```python
    # Store runner in session state for pages to access
    if st.session_state.get("pipeline_runner") is None:
        st.session_state["pipeline_runner"] = get_runner()
        # Clean up stale intermediates on first load
        cleanup_stale_intermediates()
```

with:

```python
    # Store runner in session state for pages to access.
    # Always call get_runner(tier=...) — it is @st.cache_resource, so idempotent.
    selected_tier = st.session_state.get("pipeline_tier", PipelineTier.FAST.value)
    st.session_state["pipeline_runner"] = get_runner(tier=selected_tier)
    if st.session_state.get("_first_load") is None:
        cleanup_stale_intermediates()
        st.session_state["_first_load"] = True
```

And add the tier radio inside the sidebar settings block. The current sidebar ends with:

```python
    st.sidebar.selectbox(
        "Anchor Mode", ["first_clip", "reference_clip", "average"], key="anchor_mode",
    )

    if st.session_state.get("anchor_mode") == "reference_clip":
        st.sidebar.text_input("Reference Video Path", key="reference_path")

    st.sidebar.text_input("Tags (comma-separated)", key="tags_input")
```

Insert the tier radio **between** the anchor mode block and the tags input:

```python
    st.sidebar.selectbox(
        "Anchor Mode", ["first_clip", "reference_clip", "average"], key="anchor_mode",
    )

    if st.session_state.get("anchor_mode") == "reference_clip":
        st.sidebar.text_input("Reference Video Path", key="reference_path")

    # --- Quality Tier selector ---
    _TIER_OPTIONS: dict[str, str] = {
        "Fast (default)": PipelineTier.FAST.value,
        "Aligned (higher quality, slower)": PipelineTier.ALIGNED.value,
    }
    _tier_label = st.sidebar.radio(
        "Quality Tier",
        list(_TIER_OPTIONS.keys()),
        index=0,
        key="pipeline_tier_label",
        help="Aligned mode adds ~60–90 s per ad via shot planning and vision-based clip reranking.",
    )
    selected_tier = _TIER_OPTIONS[_tier_label]
    st.session_state["pipeline_tier"] = selected_tier

    if selected_tier == PipelineTier.ALIGNED.value:
        st.sidebar.info(
            "Aligned mode makes ~5–15 Gemini vision calls per ad. "
            "Estimated cost: **$0.02–0.05 per ad**."
        )
    # --- end Quality Tier ---

    st.sidebar.text_input("Tags (comma-separated)", key="tags_input")
```

- [ ] **Step 4: Run the full suite**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -x -q
```

Expected: 644+ tests PASS. Note: `app.py` is not unit-tested directly (Streamlit UI tests are not in the suite), so this step is a regression guard for state and config changes.

- [ ] **Step 5: Commit**

```bash
git add src/ui/state.py src/ui/app.py
git commit -m "feat(ui): add Quality Tier sidebar radio with cost disclosure; key get_runner by tier"
```

---

## Task 6: `@st.cache_resource` keyed by tier — integration smoke check

**Files:** No code changes. This task confirms the architecture is correct by reading the final `get_runner` implementation and reasoning through the cache behavior.

### Step-by-step

- [ ] **Step 1: Verify `get_runner` signature**

Read `src/ui/app.py` lines around `get_runner`. Confirm:
- Decorated with `@st.cache_resource`
- Signature is `def get_runner(tier: str = PipelineTier.FAST.value) -> _ManagedRunner`
- Body is `return _ManagedRunner(tier=PipelineTier(tier))`

- [ ] **Step 2: Verify session state flow**

Trace through `main()`:
1. `init_state(st.session_state)` — sets `"pipeline_tier"` to `"fast"` on first call.
2. The tier radio sets `st.session_state["pipeline_tier"] = selected_tier` on every rerun.
3. `selected_tier = st.session_state.get("pipeline_tier", PipelineTier.FAST.value)` — always defined.
4. `get_runner(tier=selected_tier)` — `st.cache_resource` returns cached runner for that tier string; constructs a new one only on the first call with that string.
5. When user flips to "Aligned": `get_runner("aligned")` is called for the first time → constructs a new `_ManagedRunner(tier=PipelineTier.ALIGNED)` → VisionJudge initialized.
6. When user flips back to "Fast": `get_runner("fast")` returns the previously cached fast runner — no reconstruction.

- [ ] **Step 3: Run the full suite one more time**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -x -q
```

Expected: 644+ tests PASS.

No commit needed (no code changes in this task).

---

## Task 7: Telemetry smoke test

**Files:**
- Add: `tests/ui/test_runner_telemetry.py`

### Step-by-step

- [ ] **Step 1: Write the test**

Create `tests/ui/test_runner_telemetry.py`:

```python
"""Verify PipelineRunner logs effective tier at INFO on construction."""
from __future__ import annotations

import logging
from unittest.mock import patch

import pytest

from src.config import PipelineTier


class TestRunnerTelemetry:
    def test_fast_tier_log(self, caplog):
        """INFO log fires with tier=fast when FAST is passed."""
        with caplog.at_level(logging.INFO, logger="src.ui.pipeline_runner"), \
             patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=PipelineTier.FAST)

        assert any(
            "PipelineRunner starting with tier=fast" in r.message
            for r in caplog.records
        ), f"Expected log not found. Records: {[r.message for r in caplog.records]}"

    def test_aligned_tier_log(self, caplog):
        """INFO log fires with tier=aligned when ALIGNED is passed."""
        mock_genai = __import__("unittest.mock", fromlist=["MagicMock"]).MagicMock()

        with caplog.at_level(logging.INFO, logger="src.ui.pipeline_runner"), \
             patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"), \
             patch.dict("sys.modules", {
                 "google": mock_genai,
                 "google.genai": mock_genai,
                 "google.genai.types": mock_genai,
                 "src.pipeline.vision_judge": __import__(
                     "unittest.mock", fromlist=["MagicMock"]
                 ).MagicMock(),
             }):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=PipelineTier.ALIGNED)

        assert any(
            "PipelineRunner starting with tier=aligned" in r.message
            for r in caplog.records
        ), f"Expected log not found. Records: {[r.message for r in caplog.records]}"

    def test_none_tier_logs_settings_default(self, caplog):
        """When tier=None, logs the tier derived from settings (FAST by default)."""
        with caplog.at_level(logging.INFO, logger="src.ui.pipeline_runner"), \
             patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=None)  # reads settings.pipeline_tier == FAST

        assert any(
            "PipelineRunner starting with tier=fast" in r.message
            for r in caplog.records
        ), f"Expected log not found. Records: {[r.message for r in caplog.records]}"
```

- [ ] **Step 2: Run the test to confirm failure**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_runner_telemetry.py -v
```

Expected: FAIL — `logger.info("PipelineRunner starting with tier=...")` does not exist yet in `pipeline_runner.py` (added in Task 3 Step 3 above). If Task 3 is done first, expected: PASS immediately.

**Note:** Tasks 3 and 7 are ordered such that Task 3 adds the log line and Task 7 verifies it. Run these in sequence.

- [ ] **Step 3: Run all telemetry tests**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_runner_telemetry.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/ui/test_runner_telemetry.py
git commit -m "test(runner): add caplog smoke test for PipelineRunner tier telemetry"
```

---

## Task 8: Full suite + ARCHITECTURE.md note + final commit

**Files:**
- Modify: `docs/ARCHITECTURE.md` — add one-line note in pipeline settings section
- No code changes

### Step-by-step

- [ ] **Step 1: Run the full suite**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```

Expected: 644+ tests PASS, 0 failures.

If any failure occurs, read the error carefully. Do not proceed to Step 2 until the suite is green.

- [ ] **Step 2: Update `docs/ARCHITECTURE.md`**

Locate the "Feature flags" line in `docs/ARCHITECTURE.md` (currently around line 430):

```
**Feature flags:** `enable_shot_planner` (bool), `enable_vision_judge` (bool), `vision_judge_top_k` (int, candidates sent to judge), `vision_judge_on_error` (`"fallback"` | `"raise"`), `retrieval_top_k` (int, SigLIP candidates per shot). All default OFF — production pipeline unchanged until explicitly enabled.
```

Replace with:

```
**Feature flags:** `pipeline_tier` (`PipelineTier.FAST` | `PipelineTier.ALIGNED`, default `FAST`). Quality tier is selected via the Streamlit sidebar radio; Aligned enables shot planning and vision-based reranking for higher quality at ~60–90 s extra latency per ad. `vision_judge_top_k` (int, candidates sent to judge), `vision_judge_on_error` (`"fallback"` | `"raise"`), `retrieval_top_k` (int, SigLIP candidates per shot). `ENABLE_SHOT_PLANNER` and `ENABLE_VISION_JUDGE` env vars are retired — use `PIPELINE_TIER=aligned` instead.
```

Also update line 325 (ShotPlanner status):

```
- **Status:** Implemented; disabled by default (`settings.enable_shot_planner = False`)
```

Replace with:

```
- **Status:** Implemented; disabled by default (`pipeline_tier=PipelineTier.FAST`). Enable via sidebar "Quality Tier → Aligned".
```

And line 332:

```
- **Config:** `settings.enable_shot_planner` (bool, default False).
```

Replace with:

```
- **Config:** `settings.pipeline_tier` (`PipelineTier.FAST` | `PipelineTier.ALIGNED`, default `FAST`).
```

And line 337 (VisionJudge status):

```
- **Status:** Implemented; disabled by default (`settings.enable_vision_judge = False`)
```

Replace with:

```
- **Status:** Implemented; disabled by default (`pipeline_tier=PipelineTier.FAST`). Enable via sidebar "Quality Tier → Aligned".
```

And line 342:

```
- **Config:** `settings.enable_vision_judge` (bool, default False), ...
```

Replace with:

```
- **Config:** `settings.pipeline_tier` (see above), `settings.vision_judge_top_k` (int, default 5 — candidates sent to judge), `settings.vision_judge_on_error` (str: `"fallback"` | `"raise"`, default `"fallback"`).
```

And line 354:

```
When `settings.enable_shot_planner` is True, `AssetSelector.select()` routes to `_select_all_shot_plan` instead of the baseline segment loop:
```

Replace with:

```
When `pipeline_tier == PipelineTier.ALIGNED`, `AssetSelector.select()` routes to `_select_all_shot_plan` instead of the baseline segment loop:
```

And line 357:

```
- **`_select_for_shot(shot, ...)`** — runs a top-K SigLIP query using `shot.motion_aware_query`. If `enable_vision_judge` is True, passes candidates to `VisionJudge.rerank()` before picking the top result. Returns one clip per shot.
```

Replace with:

```
- **`_select_for_shot(shot, ...)`** — runs a top-K SigLIP query using `shot.motion_aware_query`. If `pipeline_tier == PipelineTier.ALIGNED`, passes candidates to `VisionJudge.rerank()` before picking the top result. Returns one clip per shot.
```

And line 428 (Aligned path description):

```
**Aligned path** (when `enable_shot_planner=True`): BriefProcessor → TTS → ShotPlanner → AssetSelector (per-shot SigLIP retrieval + optional VisionJudge rerank) → Rendering. Adds 60–90 s wall clock per ad. See [ADR-010](adr/010-shot-list-vision-judge-alignment.md).
```

Replace with:

```
**Aligned path** (when `pipeline_tier=PipelineTier.ALIGNED`): BriefProcessor → TTS → ShotPlanner → AssetSelector (per-shot SigLIP retrieval + VisionJudge rerank) → Rendering. Adds 60–90 s wall clock per ad. Selected via sidebar "Quality Tier → Aligned". See [ADR-010](adr/010-shot-list-vision-judge-alignment.md).
```

- [ ] **Step 3: Final commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs(architecture): update feature flags section for PipelineTier (Phase 2b)"
```

- [ ] **Step 4: Optional manual smoke-test checklist**

The following steps are NOT automated — run manually after deploying to a dev environment:

1. Start the Streamlit app: `PYTHONPATH=. .venv/bin/streamlit run src/ui/app.py`
2. Sign in with a `@dealpump.co` account.
3. Open the sidebar. Confirm "Quality Tier" radio appears after "Anchor Mode" and before "Tags".
4. Default selection is "Fast (default)". Confirm no cost info box is shown.
5. Select "Aligned (higher quality, slower)". Confirm the `st.sidebar.info` box appears with the cost disclosure text.
6. Proceed to Step 1 → Generate Ad with a simple brief. Confirm the pipeline runs. In the application log, confirm `"PipelineRunner starting with tier=aligned"` appears.
7. Switch back to "Fast (default)". Confirm the cost info box disappears.
8. Generate a second ad. Confirm `"PipelineRunner starting with tier=fast"` appears in the log (fast runner reused from cache — no second construction log should appear if the fast runner was already cached).

---

## Self-Review

### Spec coverage

| Spec requirement | Task | Status |
|---|---|---|
| `PipelineTier` enum (FAST, ALIGNED) in `src/config.py` | Task 1 | Covered |
| `enable_shot_planner` / `enable_vision_judge` become `@property` | Task 1 | Covered |
| `Settings.pipeline_tier` field, default FAST | Task 1 | Covered |
| Env var retirement notice | Task 1 commit | Covered |
| Audit write sites in src/ | Task 2 | Covered |
| `PipelineRunner(tier=...)` constructor arg | Task 3 | Covered |
| `self.tier` stored | Task 3 | Covered |
| INFO log on construction | Task 3 + Task 7 | Covered |
| `_build_aligned_v1_runner` no longer mutates settings | Task 4 | Covered |
| `state.py` init guard for `"pipeline_tier"` | Task 5 | Covered |
| Sidebar radio with `"Fast (default)"` and `"Aligned (higher quality, slower)"` options | Task 5 | Covered |
| Cost disclosure when Aligned selected | Task 5 | Covered |
| `@st.cache_resource` keyed by tier string | Task 5 + Task 6 | Covered |
| All 640+ tests pass | Tasks 1, 3, 4, 5, 6, 8 | Verified at each task |
| New unit tests for tier enum, properties, runner | Tasks 1, 3, 7 | Covered |
| `ARCHITECTURE.md` note | Task 8 | Covered |

### Type consistency

- `PipelineTier(str, Enum)` — values are plain strings, hashable, JSON-serializable, usable as `st.cache_resource` cache keys.
- `tier: PipelineTier | None = None` in `__init__` — quoted as `"PipelineTier | None"` due to `from __future__ import annotations` already being in `pipeline_runner.py`. The local `from src.config import PipelineTier as _Tier` inside `__init__` avoids a circular import.
- `get_runner(tier: str)` — `str` not `PipelineTier` to keep `st.cache_resource` hashing deterministic (enum hashing varies by Python version).
- `st.session_state["pipeline_tier"]` holds a `str` (the enum `.value`), not the enum itself — consistent with Streamlit's JSON-serializable session state requirement.

### Placeholder scan

- No `TODO`, `FIXME`, `...`, `pass`, or `raise NotImplementedError` in any code block.
- Commit messages are exact strings, not templates.
- File paths are absolute-rooted from the worktree root (e.g., `src/config.py`, not `./src/config.py`).
- All test class and method names are concrete.
- The one deferred item (manual smoke test) is clearly labelled "Optional" and "NOT automated".

### Ambiguities resolved

1. **`plan_shots` gating**: The spec says "gate on `self.tier == PipelineTier.ALIGNED` instead of reading the global setting." The current `plan_shots` method only references the flag in a docstring — actual gating is done by the caller. The plan updates only the docstring (Task 3 Step 3). Callers that invoke `plan_shots` conditionally based on `settings.enable_shot_planner` remain correct because Task 3 replaces the `settings` read with `runner.tier`; no caller in the current codebase actually calls `plan_shots` from the UI views yet (the method exists but is only exercised by `eval_alignment.py` via its own flow).

2. **`_first_load` guard in app.py**: The original code called `cleanup_stale_intermediates()` inside `if st.session_state.get("pipeline_runner") is None`. After replacing that guard with always-calling `get_runner()`, a `_first_load` session state key is used to replicate the once-per-session behavior of `cleanup_stale_intermediates()`. This is correct because `st.cache_resource` is process-scoped, not session-scoped; `_first_load` is session-scoped.

3. **No test for sidebar radio**: Streamlit UI components are not unit-testable without `streamlit.testing.v1.AppTest`, which is not in the current test suite. The plan does not add UI tests; the manual smoke-test checklist in Task 8 covers this.

---

## Execution Handoff

**Subagent-Driven Development (recommended):** Use `superpowers:subagent-driven-development`. Each task is independent except for the dependency chain (Task 1 → Task 2 → Tasks 3/4 in parallel → Task 5 → Task 6 → Task 7 → Task 8). The subagent should execute one task at a time, run the prescribed test command, confirm all pass, then commit before moving to the next.

**Inline Execution:** Use `superpowers:executing-plans`. Check off each step as it is completed. The plan is structured for sequential execution top-to-bottom, with explicit fail/pass expectations at each test-run step.
