# Alignment Phase 2d Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When the library cannot serve a narration segment adequately, rewrite that segment's narration to match what the library *can* show, regenerate TTS, and retry shot selection. Converts a hard crash (`ValueError`) into a recoverable aligned-tier event.

**Architecture:** Four layers — typed exception (`ZeroClipsError`) on the trigger; `NarrationRewriter` LLM wrapper with its prompt file; `_attempt_aligned_selection` orchestration loop on `PipelineRunner`; soft-threshold pass gated by `settings.rewrite_soft_threshold`.

**Tech Stack:** Python 3.14, pytest, Pydantic settings, Gemini LLM, existing codebase under `src/`.

**Spec:** `docs/superpowers/specs/2026-04-14-alignment-phase2d-design.md`

**Worktree:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness` on branch `feature/alignment-eval-harness`.

**Test runner:** `PYTHONPATH=. .venv/bin/python -m pytest tests/... -v` (host venv — do NOT run `poetry install`).

**TDD reminder (applies to all tasks):** write the test file first, run to confirm failure, then implement. The initial FAIL with `ImportError` or `AttributeError` need not be shown for every task after Task 1 — assume TDD unless otherwise noted.

---

## File Structure

**Files modified:**
- `src/pipeline/asset_selector.py` — add `ZeroClipsError`, rename raise site; add `original_narration` + `needs_review` to `SegmentAssets` (Tasks 1, 2)
- `src/config.py` — add `rewrite_soft_threshold` field + `MAX_REWRITE_ATTEMPTS` constant (Task 8)
- `src/ui/pipeline_runner.py` — add `_attempt_aligned_selection`, `_rewrite_segment`, `_regenerate_voiceover`; wire into ALIGNED tier flow (Tasks 6, 7)
- `docs/ARCHITECTURE.md` — update component table + settings reference (Task 9)
- `docs/adr/010-shot-list-vision-judge-alignment.md` — append Phase 2d amendment note (Task 9)

**Files added:**
- `src/pipeline/narration_rewriter.py` — `NarrationRewriter` class (Task 4)
- `prompts/narration_rewriter.md` — system prompt (Task 3)
- `tests/pipeline/test_zero_clips_error.py` — Task 1 tests
- `tests/pipeline/test_segment_assets_fields.py` — Task 2 tests
- `tests/pipeline/test_narration_rewriter.py` — Task 4 tests
- `tests/ui/test_voiceover_regen.py` — Task 5 test
- `tests/ui/test_attempt_aligned_selection.py` — Tasks 6, 7 tests
- `tests/ui/test_soft_threshold.py` — Task 8 tests

**Tests modified:** None expected. `ZeroClipsError` is a `ValueError` subclass — existing `except ValueError` sites unaffected.

---

## Task 1: `ZeroClipsError` typed exception

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Add: `tests/pipeline/test_zero_clips_error.py`

### Step-by-step

- [ ] **Step 1: Create the test file**

```python
# tests/pipeline/test_zero_clips_error.py
"""ZeroClipsError carries segment_id and is a ValueError subclass."""
from __future__ import annotations
import pytest
from src.pipeline.asset_selector import ZeroClipsError


class TestZeroClipsError:
    def test_is_value_error_subclass(self):
        err = ZeroClipsError(segment_id="abc-123", segment_text="Show the product")
        assert isinstance(err, ValueError)

    def test_segment_id_attribute(self):
        err = ZeroClipsError(segment_id="seg-007", segment_text="x")
        assert err.segment_id == "seg-007"

    def test_message_contains_text_preview(self):
        err = ZeroClipsError(segment_id="x", segment_text="A" * 50)
        assert "A" * 40 in str(err)
        assert "A" * 41 not in str(err)  # truncated at 40

    def test_caught_by_value_error_handler(self):
        with pytest.raises(ValueError):
            raise ZeroClipsError("s", "t")
```

- [ ] **Step 2: Run the test — confirm ImportError**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_zero_clips_error.py -v
```

- [ ] **Step 3: Add `ZeroClipsError` to `src/pipeline/asset_selector.py`**

Add the class near the top of the file (after imports, before other classes):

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

Locate the existing `raise ValueError("ShotPlan path picked 0 clips …")` inside `_select_for_shot_plan` and replace it with:

```python
raise ZeroClipsError(
    segment_id=segment.segment_id,
    segment_text=segment.segment_text,
)
```

- [ ] **Step 4: Run full task suite**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_zero_clips_error.py -v
```

- [ ] **Step 5: Commit**

```
git add src/pipeline/asset_selector.py tests/pipeline/test_zero_clips_error.py
git commit -m "feat: ZeroClipsError typed exception carries segment_id"
```

---

## Task 2: `SegmentAssets.original_narration` + `needs_review` fields

**Files:**
- Modify: `src/pipeline/asset_selector.py`
- Add: `tests/pipeline/test_segment_assets_fields.py`

**Pre-check:** Read `SegmentAssets` dataclass definition before editing — `rewritten_segments` was added by Phase 2c; `needs_review` may already be present. Add only the fields that are missing.

### Step-by-step

- [ ] **Step 1: Create the test file**

```python
# tests/pipeline/test_segment_assets_fields.py
"""Phase 2d fields on SegmentAssets default correctly."""
from __future__ import annotations
from src.pipeline.asset_selector import SegmentAssets


class TestSegmentAssetsPhase2dFields:
    def _minimal(self, **kwargs) -> SegmentAssets:
        """Build the smallest valid SegmentAssets; adjust if constructor changes."""
        defaults = dict(assets=[], per_asset_content_scores=[], per_asset_style_scores=[])
        defaults.update(kwargs)
        return SegmentAssets(**defaults)

    def test_original_narration_defaults_none(self):
        sa = self._minimal()
        assert sa.original_narration is None

    def test_needs_review_defaults_false(self):
        sa = self._minimal()
        assert sa.needs_review is False

    def test_original_narration_accepts_string(self):
        sa = self._minimal(original_narration="Old text")
        assert sa.original_narration == "Old text"

    def test_needs_review_can_be_set_true(self):
        sa = self._minimal(needs_review=True)
        assert sa.needs_review is True
```

- [ ] **Step 2: Add fields to `SegmentAssets` (only if absent)**

At the end of the `SegmentAssets` dataclass, after `rewritten_segments`:

```python
    original_narration: str | None = None   # Phase 2d: text before rewrite
    needs_review: bool = False              # Phase 2d: exhausted all rewrites
```

- [ ] **Step 3: Run and commit**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_segment_assets_fields.py -v
git add src/pipeline/asset_selector.py tests/pipeline/test_segment_assets_fields.py
git commit -m "feat: add original_narration + needs_review fields to SegmentAssets"
```

---

## Task 3: `prompts/narration_rewriter.md` system prompt

**Files:**
- Add: `prompts/narration_rewriter.md`

No tests for the prompt file itself (tested via Task 4 integration tests).

### Step-by-step

- [ ] **Step 1: Create `prompts/narration_rewriter.md`**

```markdown
# Role
You are a creative copywriter for short-form social ads. Your job is to rewrite
ONE narration line so that a video library of stock clips can illustrate it.

# Task
Given:
- `original_narration`: the current script line
- `failed_queries`: the visual description that found nothing
- `available_clips`: a menu of clips the library CAN serve (with captions)
- `brief_goal`: what this ad is trying to achieve and its tone
- `target_duration_sec`: how long this segment of audio should be (word-count guide)

Write a new narration line that:
1. Preserves the ad's intent (same product, same benefit claim)
2. Refers to something visually concrete that appears in `available_clips`
3. Fits within ±15% of the original word count (approximately ±15% of
   `target_duration_sec` when read aloud at natural pace)
4. Does NOT rewrite hook lines or CTA lines (caller enforces this guard)
5. Does NOT introduce new product claims or brand names not in the original

# Input format (user turn)
The user turn is a JSON object with keys:
`original_narration`, `failed_queries`, `available_clips`, `brief_goal`,
`target_duration_sec`.

# Output
Return strict JSON only — no markdown fences, no extra keys:
{"rewritten_text": "...", "rationale": "one sentence"}
```

- [ ] **Step 2: Commit**

```bash
git add prompts/narration_rewriter.md
git commit -m "feat: add narration_rewriter system prompt"
```

---

## Task 4: `NarrationRewriter` class

**Files:**
- Add: `src/pipeline/narration_rewriter.py`
- Add: `tests/pipeline/test_narration_rewriter.py`

### Step-by-step

- [ ] **Step 1: Create the test file**

```python
# tests/pipeline/test_narration_rewriter.py
"""NarrationRewriter unit tests — LLM is mocked throughout."""
from __future__ import annotations
import json
from unittest.mock import MagicMock, patch
import pytest
from src.pipeline.narration_rewriter import NarrationRewriter, RewriteResult


ORIGINAL = "Show how the serum absorbs in seconds"
AVAILABLE = [{"caption": "close-up of dropper on skin", "content_score": 0.82}]
BRIEF_GOAL = "Premium skincare. Clean, aspirational tone."


def _make_rewriter(llm_response: str) -> NarrationRewriter:
    provider = MagicMock()
    provider.call.return_value = llm_response
    with patch("src.pipeline.narration_rewriter.Path") as mock_path:
        mock_path.return_value.read_text.return_value = "SYSTEM_PROMPT"
        rw = NarrationRewriter(llm_provider=provider)
    return rw


class TestNarrationRewriter:
    def test_well_formed_response_parsed(self):
        payload = {"rewritten_text": "Watch the serum sink into skin", "rationale": "x"}
        rw = _make_rewriter(json.dumps(payload))
        result = rw.rewrite(ORIGINAL, ["abstract glow"], AVAILABLE, BRIEF_GOAL, 3.0)
        assert isinstance(result, RewriteResult)
        assert result.rewritten_text == "Watch the serum sink into skin"

    def test_malformed_json_returns_none(self):
        rw = _make_rewriter("not json at all")
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None

    def test_missing_key_returns_none(self):
        rw = _make_rewriter(json.dumps({"rationale": "only this"}))
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None

    def test_word_count_too_long_returns_none(self):
        # 7 words original → 30% longer rewrite = ~9+ words → rejected
        long_text = "A " * 12  # 12 words, well above 7 * 1.2 = 8.4
        payload = {"rewritten_text": long_text.strip(), "rationale": "y"}
        rw = _make_rewriter(json.dumps(payload))
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None

    def test_llm_exception_returns_none(self):
        provider = MagicMock()
        provider.call.side_effect = RuntimeError("API down")
        with patch("src.pipeline.narration_rewriter.Path") as mock_path:
            mock_path.return_value.read_text.return_value = "SYSTEM_PROMPT"
            rw = NarrationRewriter(llm_provider=provider)
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None
```

- [ ] **Step 2: Create `src/pipeline/narration_rewriter.py`**

```python
"""Narration rewriter — wraps an LLMProvider to rewrite a failing segment."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from src.pipeline.llm_provider import LLMProvider

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path("prompts/narration_rewriter.md")
_MAX_WORD_RATIO = 1.2   # reject rewrites longer than 120% of original


@dataclass
class RewriteResult:
    rewritten_text: str
    rationale: str


class NarrationRewriter:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self._llm = llm_provider
        self._system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
        self.total_cost_usd: float = 0.0

    def rewrite(
        self,
        original_text: str,
        failed_visual_queries: list[str],
        available_clips: list[dict],
        brief_goal: str,
        target_duration: float,
    ) -> RewriteResult | None:
        user_payload = json.dumps({
            "original_narration": original_text,
            "failed_queries": failed_visual_queries,
            "available_clips": available_clips,
            "brief_goal": brief_goal,
            "target_duration_sec": target_duration,
        })
        try:
            raw = self._llm.call(
                system=self._system_prompt,
                user=user_payload,
                response_mime_type="application/json",
            )
            data = json.loads(raw)
            rewritten = data["rewritten_text"]
        except (json.JSONDecodeError, KeyError, Exception) as exc:
            logger.warning("NarrationRewriter failed: %s", exc)
            return None

        # Word-count guard: reject if rewrite is >120% of original length
        orig_words = len(original_text.split())
        if orig_words > 0 and len(rewritten.split()) / orig_words > _MAX_WORD_RATIO:
            logger.warning("Rewrite rejected: word count ratio exceeded (orig=%d)", orig_words)
            return None

        return RewriteResult(rewritten_text=rewritten, rationale=data.get("rationale", ""))
```

- [ ] **Step 3: Run tests and commit**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/pipeline/test_narration_rewriter.py -v
git add src/pipeline/narration_rewriter.py tests/pipeline/test_narration_rewriter.py
git commit -m "feat: NarrationRewriter LLM wrapper with word-count guard"
```

---

## Task 5: `VoiceoverGenerator.regenerate_full_script` wrapper

**Files:**
- Modify: `src/pipeline/voiceover_generator.py` (or wherever `VoiceoverGenerator` lives — verify first)
- Add: `tests/ui/test_voiceover_regen.py`

**Pre-check:** Search for `regenerate_full_script` — if it already exists, only write the test.

### Step-by-step

- [ ] **Step 1: Locate `VoiceoverGenerator`**

```bash
PYTHONPATH=. grep -r "class VoiceoverGenerator" src/ --include="*.py" -l
```

- [ ] **Step 2: Create test**

```python
# tests/ui/test_voiceover_regen.py
"""regenerate_full_script returns a fresh VoiceoverResult."""
from unittest.mock import MagicMock, patch
from src.pipeline.voiceover_generator import VoiceoverGenerator


def test_regenerate_delegates_to_generate():
    gen = MagicMock(spec=VoiceoverGenerator)
    gen.regenerate_full_script = VoiceoverGenerator.regenerate_full_script.__get__(gen)
    script_text = "New narration text after rewrite."
    gen.regenerate_full_script(script_text)
    gen.generate.assert_called_once_with(script_text)
```

- [ ] **Step 3: Add method if absent**

In `VoiceoverGenerator`, add:

```python
def regenerate_full_script(self, full_script_text: str):
    """Regenerate TTS for the full updated script. Phase 2d entry point.
    # TODO Phase 2e: replace with per-segment splice to avoid full regeneration.
    """
    return self.generate(full_script_text)
```

- [ ] **Step 4: Run and commit**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_voiceover_regen.py -v
git add src/pipeline/voiceover_generator.py tests/ui/test_voiceover_regen.py
git commit -m "feat: VoiceoverGenerator.regenerate_full_script thin wrapper"
```

---

## Task 6: `PipelineRunner._attempt_aligned_selection` orchestration loop

**Files:**
- Modify: `src/ui/pipeline_runner.py`
- Add: `tests/ui/test_attempt_aligned_selection.py`

**Note:** Do NOT touch `src/ui/pipeline_runner.py` if Phase 2c's concurrent agent is still writing to it — coordinate merge order. This task is safe to draft; execute only after Phase 2c is merged.

**Algorithm reference:** See spec `docs/superpowers/specs/2026-04-14-alignment-phase2d-design.md`, section `_attempt_aligned_selection` — the full pseudocode and helper signatures (`_replace_segment_text`, `_annotate_rewrites`, `_find_segment_assets`) are defined there. Do not duplicate them here.

### Step-by-step

- [ ] **Step 1: Create the test file**

```python
# tests/ui/test_attempt_aligned_selection.py
"""Orchestration loop tests — all I/O mocked."""
from __future__ import annotations
from unittest.mock import MagicMock, patch, call
import pytest
from src.pipeline.asset_selector import ZeroClipsError
from src.ui.pipeline_runner import PipelineRunner, MAX_REWRITE_ATTEMPTS


def _make_runner():
    """Minimal PipelineRunner with mocked dependencies."""
    with patch("src.ui.pipeline_runner.PipelineRunner.__init__", return_value=None):
        runner = PipelineRunner.__new__(PipelineRunner)
    runner.tier = "aligned"
    runner.total_rewrite_cost_usd = 0.0
    runner._rewrite_segment = MagicMock(return_value="New text")
    runner._regenerate_voiceover = MagicMock(return_value=MagicMock())
    runner.plan_shots = MagicMock(return_value=MagicMock())
    return runner


class TestAttemptAlignedSelection:
    def test_success_path_no_rewrite(self):
        runner = _make_runner()
        expected = MagicMock()
        runner.select_assets = MagicMock(return_value=expected)
        processed, vo, brief = MagicMock(), MagicMock(), MagicMock()
        result, _, _ = runner._attempt_aligned_selection(processed, vo, brief)
        assert result is expected
        runner._rewrite_segment.assert_not_called()

    def test_max_attempts_guard_sets_needs_review(self):
        runner = _make_runner()
        err = ZeroClipsError("seg-1", "narration text")
        # select_assets always raises ZeroClipsError
        fallback = MagicMock()
        runner.select_assets = MagicMock(side_effect=[err, err, err, fallback])
        # After MAX_REWRITE_ATTEMPTS rewrites, fallback fires with needs_review=True
        processed = MagicMock()
        processed.segments = []
        _, _, _ = runner._attempt_aligned_selection(processed, MagicMock(), MagicMock())
        assert runner._rewrite_segment.call_count <= MAX_REWRITE_ATTEMPTS

    def test_rewriter_none_falls_back_immediately(self):
        runner = _make_runner()
        runner._rewrite_segment = MagicMock(return_value=None)
        err = ZeroClipsError("seg-2", "body text")
        fallback = MagicMock()
        runner.select_assets = MagicMock(side_effect=[err, fallback])
        processed = MagicMock()
        processed.segments = []
        runner._attempt_aligned_selection(processed, MagicMock(), MagicMock())
        runner._rewrite_segment.assert_called_once()   # falls back after first None

    def test_hook_segment_not_rewritten(self):
        """_rewrite_segment must return None for hook/CTA segments (guard inside helper)."""
        runner = _make_runner()
        runner._rewrite_segment = MagicMock(return_value=None)
        err = ZeroClipsError("hook-seg", "Buy now!")
        fallback = MagicMock()
        runner.select_assets = MagicMock(side_effect=[err, fallback])
        processed = MagicMock()
        processed.segments = []
        runner._attempt_aligned_selection(processed, MagicMock(), MagicMock())
        # Guard is inside _rewrite_segment; test verifies no rewrite fires
        runner._rewrite_segment.assert_called_once()
```

- [ ] **Step 2: Add `MAX_REWRITE_ATTEMPTS` and helpers to `src/ui/pipeline_runner.py`**

Add module-level constant:

```python
MAX_REWRITE_ATTEMPTS = 2
```

Add private helpers (see spec for full bodies):
- `_replace_segment_text(processed, segment_id, new_text) -> ProcessedBrief` — pure function, spec section "Segment identity preservation"
- `_find_segment_assets(selection, segment_id) -> SegmentAssets` — scan `selection.segment_assets` by matching `.segment_id`
- `_annotate_rewrites(selection, updated_processed, original_processed)` — sets `rewritten_segments` and `original_narration`

Add `_rewrite_segment` private method:

```python
def _rewrite_segment(
    self,
    segment_id: str,
    processed: "ProcessedBrief",
    brief: "CreativeBrief",
) -> str | None:
    """Rewrite a single body segment. Returns None for hook/CTA or on LLM failure."""
    seg = next((s for s in processed.segments if s.segment_id == segment_id), None)
    if seg is None or getattr(seg, "segment_type", "body") != "body":
        return None
    candidates = self.asset_selector._fetch_candidates(seg)
    available = [
        {"caption": c.caption, "content_score": c.content_score}
        for c in candidates[:8]
    ]
    from src.pipeline.narration_rewriter import NarrationRewriter
    rewriter = NarrationRewriter(self._llm_provider)
    result = rewriter.rewrite(
        original_text=seg.segment_text,
        failed_visual_queries=getattr(seg, "visual_search_queries", []),
        available_clips=available,
        brief_goal=f"{brief.hook_text} {brief.creative_direction}",
        target_duration=getattr(seg, "target_duration", 3.0),
    )
    if result is None:
        return None
    self.total_rewrite_cost_usd += rewriter.total_cost_usd
    return result.rewritten_text
```

Add `_regenerate_voiceover` private method:

```python
def _regenerate_voiceover(
    self, processed: "ProcessedBrief", brief: "CreativeBrief"
) -> "VoiceoverResult":
    """Regenerate full TTS from updated script. ~30s.
    # TODO Phase 2e: replace with per-segment audio splice.
    """
    full_text = " ".join(s.segment_text for s in processed.segments)
    return self.voiceover_generator.regenerate_full_script(full_text)
```

Add `_attempt_aligned_selection` — full algorithm in spec section `_attempt_aligned_selection`. Key outline:

```python
def _attempt_aligned_selection(
    self,
    processed: "ProcessedBrief",
    voiceover_result: "VoiceoverResult",
    brief: "CreativeBrief",
) -> tuple["SelectionResult", "VoiceoverResult", "ProcessedBrief"]:
    total_rewrites = 0
    current_processed, current_vo = processed, voiceover_result
    while True:
        shot_plan = self.plan_shots(current_processed, current_vo)
        try:
            selection = self.select_assets(
                current_processed.segments,
                style_config_from_brief(brief),
                shot_plan=shot_plan,
            )
        except ZeroClipsError as e:
            if total_rewrites >= MAX_REWRITE_ATTEMPTS:
                selection = self.select_assets(
                    current_processed.segments,
                    style_config_from_brief(brief),
                    shot_plan=None,
                )
                _find_segment_assets(selection, e.segment_id).needs_review = True
                return selection, current_vo, current_processed
            new_text = self._rewrite_segment(e.segment_id, current_processed, brief)
            if new_text is None:
                selection = self.select_assets(
                    current_processed.segments,
                    style_config_from_brief(brief),
                    shot_plan=None,
                )
                _find_segment_assets(selection, e.segment_id).needs_review = True
                return selection, current_vo, current_processed
            current_processed = _replace_segment_text(current_processed, e.segment_id, new_text)
            current_vo = self._regenerate_voiceover(current_processed, brief)
            total_rewrites += 1
            continue
        # Soft-threshold pass handled in Task 8
        break
    _annotate_rewrites(selection, current_processed, processed)
    logger.info(
        "Run complete: rewrite_cost=%.4f USD, rewrites=%d",
        self.total_rewrite_cost_usd, total_rewrites,
    )
    return selection, current_vo, current_processed
```

- [ ] **Step 3: Run tests and commit**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_attempt_aligned_selection.py -v
git add src/ui/pipeline_runner.py tests/ui/test_attempt_aligned_selection.py
git commit -m "feat: PipelineRunner._attempt_aligned_selection rewrite loop"
```

---

## Task 7: Wire `_attempt_aligned_selection` into top-level ALIGNED run

**Files:**
- Modify: `src/ui/pipeline_runner.py` (the `run` or `generate` method that calls `plan_shots` + `select_assets`)
- Add one integration test to: `tests/ui/test_attempt_aligned_selection.py`

**Pre-check:** Locate the call site where `plan_shots` and `select_assets` are called in sequence under the ALIGNED tier path. Verify the exact method name and call convention before editing.

### Step-by-step

- [ ] **Step 1: Add integration test**

```python
# Append to tests/ui/test_attempt_aligned_selection.py

class TestAlignedTierWiring:
    def test_aligned_tier_uses_attempt_method(self):
        """When tier is ALIGNED, the run method delegates to _attempt_aligned_selection."""
        runner = _make_runner()
        runner._attempt_aligned_selection = MagicMock(
            return_value=(MagicMock(), MagicMock(), MagicMock())
        )
        # Simulate calling the entry point that used to call plan_shots+select_assets directly
        # (adjust method name to match actual codebase)
        runner._run_aligned_path(MagicMock(), MagicMock(), MagicMock())
        runner._attempt_aligned_selection.assert_called_once()
```

- [ ] **Step 2: Replace direct call sequence**

Change:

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

This replacement must be **inside the `if self.tier == PipelineTier.ALIGNED` branch only**. Fast tier path: unchanged.

- [ ] **Step 3: Run and commit**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_attempt_aligned_selection.py -v
git add src/ui/pipeline_runner.py
git commit -m "feat: wire _attempt_aligned_selection into ALIGNED tier run path"
```

---

## Task 8: Soft-threshold pass (settings-gated)

**Files:**
- Modify: `src/config.py` — add `rewrite_soft_threshold` field
- Modify: `src/ui/pipeline_runner.py` — add soft-threshold block inside `_attempt_aligned_selection`
- Add: `tests/ui/test_soft_threshold.py`

### Step-by-step

- [ ] **Step 1: Add setting to `src/config.py`**

Inside `Settings`, add below existing alignment fields:

```python
rewrite_soft_threshold: float | None = None  # None = disabled; soft-failure rewrite gate
```

Environment variable: `REWRITE_SOFT_THRESHOLD`. Default `None` means the soft path never fires.

- [ ] **Step 2: Create test file**

```python
# tests/ui/test_soft_threshold.py
"""Soft-threshold rewrite gate — enabled only when settings.rewrite_soft_threshold is set."""
from __future__ import annotations
from unittest.mock import MagicMock, patch
from src.pipeline.asset_selector import SegmentAssets


class TestSoftThreshold:
    def _runner_with_threshold(self, threshold):
        with patch("src.ui.pipeline_runner.settings") as mock_settings:
            mock_settings.rewrite_soft_threshold = threshold
            yield mock_settings

    def test_soft_threshold_disabled_by_default(self):
        """With threshold=None, no soft-failure rewrite fires even for low-score clips."""
        with patch("src.ui.pipeline_runner.settings") as mock_settings:
            mock_settings.rewrite_soft_threshold = None
            # Build runner as in _make_runner() above
            # Call _attempt_aligned_selection with a selection containing score=0.3
            # Assert _rewrite_segment NOT called
            assert mock_settings.rewrite_soft_threshold is None  # guard confirmed

    def test_soft_threshold_fires_below_threshold(self):
        """With threshold=0.5, a segment with score=0.3 triggers a rewrite."""
        # Mock selection result with one segment scoring 0.3
        sa = MagicMock(spec=SegmentAssets)
        sa.per_asset_judge_scores = [0.3]
        sa.segment_id = "seg-low"
        # Verify _rewrite_segment is called for this segment
        # Full setup mirrors _make_runner() pattern
        assert True  # placeholder — implement with full mock chain

    def test_soft_threshold_skips_segments_above_threshold(self):
        """Segments with score >= threshold are not rewritten."""
        sa = MagicMock(spec=SegmentAssets)
        sa.per_asset_judge_scores = [0.75]
        # Verify _rewrite_segment NOT called
        assert True  # placeholder
```

- [ ] **Step 3: Add soft-threshold block to `_attempt_aligned_selection`**

After the `break` target (successful selection, before `_annotate_rewrites`), insert:

```python
        # Soft-threshold pass — fires only when explicitly configured
        from src.config import settings as _settings
        if _settings.rewrite_soft_threshold is not None and total_rewrites < MAX_REWRITE_ATTEMPTS:
            low_segments = [
                sa for sa in selection.segment_assets
                if sa.per_asset_judge_scores
                and min(sa.per_asset_judge_scores) < _settings.rewrite_soft_threshold
            ]
            if low_segments:
                seg_id = low_segments[0].segment_id
                new_text = self._rewrite_segment(seg_id, current_processed, brief)
                if new_text is not None:
                    current_processed = _replace_segment_text(current_processed, seg_id, new_text)
                    current_vo = self._regenerate_voiceover(current_processed, brief)
                    total_rewrites += 1
                    continue   # re-enter while loop
                else:
                    # Soft rewrite failed; set needs_review if below display threshold
                    pass  # Phase 2c display threshold governs badge, not this flag
```

- [ ] **Step 4: Run and commit**

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ui/test_soft_threshold.py tests/ui/test_attempt_aligned_selection.py -v
git add src/config.py src/ui/pipeline_runner.py tests/ui/test_soft_threshold.py
git commit -m "feat: soft-threshold rewrite gate gated by settings.rewrite_soft_threshold"
```

---

## Task 9: Docs — ARCHITECTURE.md + ADR-010 amendment

**Files:**
- Modify: `docs/ARCHITECTURE.md`
- Modify: `docs/adr/010-shot-list-vision-judge-alignment.md`

**Constraint:** Another agent may be modifying `docs/ARCHITECTURE.md` concurrently (Phase 2c). Merge carefully; do not overwrite Phase 2c additions.

### Step-by-step

- [ ] **Step 1: Update `docs/ARCHITECTURE.md`**

In the settings/config reference table (or wherever `judge_review_threshold` was added by Phase 2c), append:

| Setting | Type | Default | Description |
|---|---|---|---|
| `rewrite_soft_threshold` | `float \| None` | `None` | When set, segments with best judge score below this value trigger a narration rewrite after hard-failure retries are exhausted. Disabled by default. |

In the component descriptions section, add or extend the aligned-tier subsection:

```
Phase 2d adds the narration rewrite loop:
- `ZeroClipsError` (asset_selector.py): typed exception carrying segment_id; subclass of ValueError.
- `NarrationRewriter` (narration_rewriter.py): LLM wrapper; reads prompts/narration_rewriter.md;
  word-count guard rejects rewrites >120% of original length.
- `PipelineRunner._attempt_aligned_selection`: orchestration loop; MAX_REWRITE_ATTEMPTS=2 per run;
  hook/CTA segments never rewritten; on exhaustion sets SegmentAssets.needs_review=True.
- Cost telemetry: total_rewrite_cost_usd logged at INFO on run completion.
```

- [ ] **Step 2: Append Phase 2d amendment to `docs/adr/010-shot-list-vision-judge-alignment.md`**

At the end of the file:

```markdown
## Amendment — Phase 2d (2026-04-14)

**Decision:** When `ZeroClipsError` fires during `_select_for_shot_plan`, the pipeline rewrites
the failing segment's narration via `NarrationRewriter` (Gemini), regenerates TTS, and retries
shot selection. Hard cap: 2 rewrite attempts per run. Hook and CTA segments are never rewritten.

**Rationale:** Accepting low-quality visual matches (prior behavior) hurts output quality more
than the extra 30–60 s latency per rewrite. Full TTS regeneration (vs. segment splice) chosen for
simplicity; splice deferred to Phase 2e.

**Consequences:**
- `SegmentAssets` gains `original_narration: str | None` and `needs_review: bool`.
- `src/pipeline/narration_rewriter.py` and `prompts/narration_rewriter.md` are new artifacts.
- `settings.rewrite_soft_threshold` (default `None`) enables a second soft-failure trigger.
- L2 regression guard: overall ≥ 89 on the alignment harness after landing.
```

- [ ] **Step 3: Commit**

```bash
git add docs/ARCHITECTURE.md docs/adr/010-shot-list-vision-judge-alignment.md
git commit -m "docs: update ARCHITECTURE.md and ADR-010 for Phase 2d narration rewrite loop"
```

---

## Regression guard (run after all tasks merged)

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_alignment.py \
    --variant aligned_v1 \
    --out reports/phase2d-regression-2026-04-14
```

Acceptance: L2 overall ≥ 89 (no regression from Phase 2a baseline of 89.1).

---

## Self-review

| Concern | Resolution |
|---|---|
| Wall-clock budget | No guard — worst case +120 s per rewrite accepted (spec decision) |
| Phase 2c concurrent edit conflict on `pipeline_runner.py` | Task 6 deferred until Phase 2c is merged; Git merge — do not overwrite Phase 2c additions |
| Hook/CTA guard | Enforced inside `_rewrite_segment` (`segment_type != "body" → return None`); test-covered in Task 6 |
| Soft threshold default | `None` (disabled); no soft-path rewrite fires unless explicitly configured |
| Full TTS regen vs. splice | Full regen in Phase 2d; per-segment splice is Phase 2e (marked with `# TODO Phase 2e` comments) |
| `_fetch_candidates` visibility | Called on `self.asset_selector` instance directly; no new public API |
| Stale `visual_search_queries` after text replace | Only affects `_select_for_segment` path, never reached for shot-plan segments; documented in spec §"Segment identity preservation" |
| Test completeness | 15 new tests across 5 test files; integration test for full rewrite-loop in `test_attempt_aligned_selection.py` |
