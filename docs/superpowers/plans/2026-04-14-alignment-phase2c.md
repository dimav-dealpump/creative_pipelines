# Alignment Phase 2c Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make alignment decisions visible in the Streamlit Step 3 UI — shot narration excerpts, judge score badges (green/orange/red/gray), `⚠️` needs-review warnings, a `🔄 Rewritten` segment badge, and a live judge re-score when the user replaces a clip on the Aligned tier.

**Architecture:** Almost entirely `src/ui/views/step3_helpers.py`. The only out-of-UI changes are one new `Settings` field (`judge_review_threshold`), one new `SegmentAssets` field (`rewritten_segments`), one new `VisionJudge` method (`score_single`), and a gated branch in `replace_clip_in_selection`.

**Tech Stack:** Python 3.14, pytest, Streamlit, Pydantic settings, existing codebase under `src/`.

**Spec:** `docs/superpowers/specs/2026-04-14-alignment-phase2c-design.md`

**Worktree:** `/Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness` on branch `feature/alignment-eval-harness`.

**Test runner:** `PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/... -v` (host venv at main repo root — do NOT use the worktree's `.venv` or run `poetry install`).

**Current suite baseline:** 678 passing.

---

## Context — open question resolution

**`VisionJudge.score_single` prompt:** reuse the batch `JUDGE_SYSTEM_PROMPT` verbatim for the single-clip case. No separate prompt is created. If badge distribution on real briefs reveals tuning is needed, revisit in Phase 2e. This decision eliminates divergence risk and keeps the scorer's output scale consistent with batch verdicts.

---

## File Structure

**Files modified:**
- `src/config.py` — add `judge_review_threshold: float = 0.65` field (Task 1)
- `src/pipeline/asset_selector.py` — add `rewritten_segments: set[int] | None = None` field to `SegmentAssets` (Task 6)
- `src/pipeline/vision_judge.py` — add `score_single` method to `VisionJudge` (Task 7)
- `src/ui/views/step3_helpers.py` — add `_judge_score_badge` helper, extend `render_clip_card` signature, add shot excerpt + badge + warning rendering, wire `render_segment_clips`, add rewritten badge (Tasks 2, 3, 4, 5, 6)
- `src/ui/pipeline_runner.py` — store `self._vision_judge` in `__init__`; add judge re-score branch in `replace_clip_in_selection` (Task 8)

**Files added:**
- `tests/config/test_judge_threshold.py` — threshold field tests (Task 1)
- `tests/ui/test_step3_badge_helper.py` — pure-function unit tests for `_judge_score_badge` (Task 2)
- `tests/ui/test_step3_rendering.py` — integration tests for shot excerpt, badge, warning, rewritten badge rendering (Tasks 3, 4, 5, 6)
- `tests/ui/test_pipeline_runner_judge_rescore.py` — tests for judge re-score on replacement (Task 8)

**Files not touched:**
- `docs/superpowers/specs/2026-04-14-alignment-phase2c-design.md` — authoritative spec; read-only
- `docs/superpowers/plans/2026-04-14-alignment-phase2d.md` — parallel planner in flight
- `docs/ARCHITECTURE.md` — implementer's final task (Task 9)
- `docs/adr/*` — implementer's final task (Task 9)

---

## Task 1: `Settings.judge_review_threshold` field

**Files:**
- Modify: `src/config.py` — add one field
- Add: `tests/config/test_judge_threshold.py`

**New tests added:** 4  
**Suite after task:** 682

### Step-by-step

- [ ] **Step 1: Write the failing tests**

Create `tests/config/test_judge_threshold.py`:

```python
"""Tests for Settings.judge_review_threshold (Phase 2c)."""
from __future__ import annotations

import pytest

from src.config import Settings


class TestJudgeReviewThreshold:
    def test_default_is_0_65(self):
        s = Settings()
        assert s.judge_review_threshold == 0.65

    def test_accepts_custom_value(self):
        s = Settings(judge_review_threshold=0.75)
        assert s.judge_review_threshold == 0.75

    def test_zero_is_valid(self):
        """Threshold of 0.0 means every clip with a score passes."""
        s = Settings(judge_review_threshold=0.0)
        assert s.judge_review_threshold == 0.0

    def test_one_is_valid(self):
        """Threshold of 1.0 means every clip triggers the warning."""
        s = Settings(judge_review_threshold=1.0)
        assert s.judge_review_threshold == 1.0
```

- [ ] **Step 2: Run the tests to confirm failure**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/config/test_judge_threshold.py -v
```

Expected: FAIL with `ValidationError` or `AttributeError` — the field does not exist yet.

- [ ] **Step 3: Add the field to `src/config.py`**

Open `src/config.py`. Locate the block ending with:

```python
    vision_judge_on_error: Literal["fail", "fallback"] = "fallback"
```

Add one line immediately after it:

```python
    judge_review_threshold: float = 0.65
```

The `Settings` class block after the edit (excerpt only — do not touch anything else):

```python
    vision_judge_top_k: int = 12
    vision_judge_on_error: Literal["fail", "fallback"] = "fallback"
    judge_review_threshold: float = 0.65
```

Environment variable: `JUDGE_REVIEW_THRESHOLD` (Pydantic settings resolves it automatically from the field name).

- [ ] **Step 4: Run the threshold tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/config/test_judge_threshold.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 682 tests PASS (678 baseline + 4 new).

- [ ] **Step 6: Commit**

```bash
git add src/config.py tests/config/test_judge_threshold.py
git commit -m "feat(config): add judge_review_threshold field (default 0.65)

Phase 2c: threshold governs the ⚠️ needs-review badge in the Step 3 UI.
Env var: JUDGE_REVIEW_THRESHOLD."
```

---

## Task 2: `_judge_score_badge` helper + unit tests

**Files:**
- Modify: `src/ui/views/step3_helpers.py` — add module-level pure function
- Add: `tests/ui/test_step3_badge_helper.py`

**New tests added:** 6  
**Suite after task:** 688

### Step-by-step

- [ ] **Step 1: Write the failing tests**

Create `tests/ui/test_step3_badge_helper.py`:

```python
"""Unit tests for _judge_score_badge — no Streamlit import needed."""
from __future__ import annotations

import pytest


def _import_badge():
    from src.ui.views.step3_helpers import _judge_score_badge
    return _judge_score_badge


class TestJudgeScoreBadge:
    def test_none_returns_gray(self):
        badge = _import_badge()
        label, color = badge(None)
        assert label == "no judge"
        assert color == "gray"

    def test_green_at_0_90(self):
        badge = _import_badge()
        label, color = badge(0.90)
        assert color == "green"
        assert label == "0.90"

    def test_orange_at_0_72(self):
        badge = _import_badge()
        label, color = badge(0.72)
        assert color == "orange"
        assert label == "0.72"

    def test_red_at_0_55(self):
        badge = _import_badge()
        label, color = badge(0.55)
        assert color == "red"
        assert label == "0.55"

    def test_boundary_0_65_is_orange(self):
        """0.65 is >= 0.65 (default threshold), so it is orange, not red."""
        badge = _import_badge()
        label, color = badge(0.65)
        assert color == "orange"
        assert label == "0.65"

    def test_custom_threshold_makes_0_67_red(self):
        """When threshold=0.70, a score of 0.67 falls below and is red."""
        badge = _import_badge()
        label, color = badge(0.67, threshold=0.70)
        assert color == "red"
        assert label == "0.67"
```

- [ ] **Step 2: Run the tests to confirm failure**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_step3_badge_helper.py -v
```

Expected: FAIL with `ImportError: cannot import name '_judge_score_badge' from 'src.ui.views.step3_helpers'`.

- [ ] **Step 3: Add `_judge_score_badge` to `src/ui/views/step3_helpers.py`**

Open `src/ui/views/step3_helpers.py`. After the module docstring and imports (after `import streamlit as st`) but before `_estimate_voiceover_slice`, insert the following block:

```python
# ---------------------------------------------------------------------------
# Judge score badge helper (pure function — no Streamlit; unit-testable)
# ---------------------------------------------------------------------------

def _judge_score_badge(score: float | None, threshold: float = 0.65) -> tuple[str, str]:
    """Return ``(label, color)`` for a judge score badge.

    color values are Streamlit-compatible: "green", "orange", "red", "gray".

    Tiers:
      - score >= 0.85        → green  ("High confidence")
      - threshold <= score < 0.85  → orange ("Moderate")
      - 0 <= score < threshold     → red    ("Low confidence — review")
      - score is None              → gray   ("No judge / Fast tier")
    """
    if score is None:
        return "no judge", "gray"
    if score >= 0.85:
        return f"{score:.2f}", "green"
    if score >= threshold:
        return f"{score:.2f}", "orange"
    return f"{score:.2f}", "red"
```

Insert location — the full file top after imports now looks like:

```python
"""Step 3 helper widgets — clip cards, replacement panel, per-clip transitions."""
from __future__ import annotations

import streamlit as st


# ---------------------------------------------------------------------------
# Judge score badge helper (pure function — no Streamlit; unit-testable)
# ---------------------------------------------------------------------------

def _judge_score_badge(score: float | None, threshold: float = 0.65) -> tuple[str, str]:
    ...


# ---------------------------------------------------------------------------
# Clip card
# ---------------------------------------------------------------------------

def _estimate_voiceover_slice(
    ...
```

- [ ] **Step 4: Run the badge unit tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_step3_badge_helper.py -v
```

Expected: 6 tests PASS.

- [ ] **Step 5: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 688 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/ui/views/step3_helpers.py tests/ui/test_step3_badge_helper.py
git commit -m "feat(ui): add _judge_score_badge pure helper with 4-tier color logic

Phase 2c: green ≥0.85, orange ≥threshold, red <threshold, gray when no score.
Default threshold 0.65 matches settings.judge_review_threshold."
```

---

## Task 3: Shot excerpt caption in `render_clip_card`

**Files:**
- Modify: `src/ui/views/step3_helpers.py` — extend `render_clip_card` signature; add shot excerpt rendering inside `col_info`
- Add (or extend): `tests/ui/test_step3_rendering.py` — integration tests using mock `st`

**New tests added:** 3  
**Suite after task:** 691

### Context

`render_clip_card` currently accepts `(asset, content_score, style_score, clip_key, voiceover_slice="")`. Phase 2c adds three keyword parameters: `shot`, `judge_score`, `judge_review_threshold`. This task adds the `shot` parameter and the narration excerpt caption only. Judge badge and warning come in Tasks 4 and 5 to keep diffs reviewable.

The `Shot` dataclass lives in `src.pipeline.shot_planner`. Its relevant field here is `narration_excerpt: str`. The `shot` type annotation uses a forward-reference string to avoid a circular import at module level.

### Step-by-step

- [ ] **Step 1: Write the failing tests**

Create `tests/ui/test_step3_rendering.py`:

```python
"""Integration tests for Phase 2c clip card rendering (shot excerpt, badges, warnings).

All Streamlit calls are mocked — the tests run without a running Streamlit server.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import MagicMock, call, patch
from uuid import uuid4

import numpy as np
import pytest

from src.assets.database import AssetRecord
from src.pipeline.shot_planner import Shot


# ---------------------------------------------------------------------------
# Minimal fakes
# ---------------------------------------------------------------------------

def _mk_asset(duration: float = 3.0) -> AssetRecord:
    return AssetRecord(
        id=uuid4(),
        file_path="clip.mp4",
        filename="clip.mp4",
        duration_seconds=duration,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


def _mk_shot(narration: str = "Test narration excerpt") -> Shot:
    return Shot(
        index=0,
        start_sec=0.0,
        end_sec=1.5,
        narration_excerpt=narration,
        visual_queries=["bright outdoor scene"],
    )


# ---------------------------------------------------------------------------
# Task 3: shot excerpt caption
# ---------------------------------------------------------------------------

class TestShotExcerptCaption:
    """render_clip_card emits a 🎬 Shot caption when shot is provided."""

    def _call_render(self, shot, mock_st):
        from src.ui.views.step3_helpers import render_clip_card
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_clip_card(
                asset=_mk_asset(),
                content_score=0.8,
                style_score=0.7,
                clip_key="s0_c0",
                shot=shot,
            )

    def test_shot_excerpt_rendered_when_shot_set(self):
        """Caption containing '🎬 Shot:' is emitted when shot is not None."""
        mock_st = MagicMock()
        # st.columns must return two context-manager-compatible mocks
        col_video, col_info = MagicMock(), MagicMock()
        col_video.__enter__ = lambda s: s
        col_video.__exit__ = MagicMock(return_value=False)
        col_info.__enter__ = lambda s: s
        col_info.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [col_video, col_info]

        self._call_render(shot=_mk_shot("Test narration excerpt"), mock_st=mock_st)

        caption_calls = [str(c) for c in mock_st.caption.call_args_list]
        assert any("🎬 Shot:" in c for c in caption_calls), (
            f"Expected '🎬 Shot:' in one of: {caption_calls}"
        )

    def test_shot_excerpt_not_rendered_when_shot_is_none(self):
        """No '🎬 Shot:' caption when shot=None (Fast tier default)."""
        mock_st = MagicMock()
        col_video, col_info = MagicMock(), MagicMock()
        col_video.__enter__ = lambda s: s
        col_video.__exit__ = MagicMock(return_value=False)
        col_info.__enter__ = lambda s: s
        col_info.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [col_video, col_info]

        self._call_render(shot=None, mock_st=mock_st)

        caption_calls = [str(c) for c in mock_st.caption.call_args_list]
        assert not any("🎬 Shot:" in c for c in caption_calls), (
            f"Unexpected '🎬 Shot:' in: {caption_calls}"
        )

    def test_shot_excerpt_truncated_at_60_chars(self):
        """Narration longer than 60 chars is truncated and ellipsized."""
        long_narration = "A" * 80
        mock_st = MagicMock()
        col_video, col_info = MagicMock(), MagicMock()
        col_video.__enter__ = lambda s: s
        col_video.__exit__ = MagicMock(return_value=False)
        col_info.__enter__ = lambda s: s
        col_info.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [col_video, col_info]

        self._call_render(shot=_mk_shot(long_narration), mock_st=mock_st)

        caption_calls = [str(c) for c in mock_st.caption.call_args_list]
        shot_captions = [c for c in caption_calls if "🎬 Shot:" in c]
        assert shot_captions, "Expected a shot caption"
        # The excerpt must be ≤60 chars + ellipsis, not the full 80-char string
        assert "A" * 80 not in shot_captions[0], (
            "Full 80-char narration must not appear untruncated"
        )
        assert "…" in shot_captions[0] or "..." in shot_captions[0]
```

- [ ] **Step 2: Run the tests to confirm failure**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_step3_rendering.py::TestShotExcerptCaption -v
```

Expected: FAIL with `TypeError: render_clip_card() got an unexpected keyword argument 'shot'`.

- [ ] **Step 3: Extend `render_clip_card` signature and add shot excerpt rendering**

Open `src/ui/views/step3_helpers.py`. Replace the current `render_clip_card` definition:

```python
def render_clip_card(
    asset,
    content_score: float,
    style_score: float,
    clip_key: str,
    voiceover_slice: str = "",
) -> bool:
    """Render a single clip card with video preview and scores.

    Returns True when the Replace button is clicked.
    """
    col_video, col_info = st.columns([1, 3])
    with col_video:
        try:
            st.video(asset.file_path)
        except Exception:
            st.caption(f"[{asset.filename}]")
    with col_info:
        if voiceover_slice:
            st.markdown(f':blue["{voiceover_slice}"]')
        st.caption(f"{asset.filename}")
        dur = asset.duration_seconds or 0.0
        st.caption(
            f"Duration: {dur:.1f}s  ·  "
            f"Content: {content_score:.2f}  ·  "
            f"Style: {style_score:.2f}"
        )
        replace_clicked = st.button("Replace", key=f"replace_{clip_key}")
    return replace_clicked
```

with:

```python
def render_clip_card(
    asset,
    content_score: float,
    style_score: float,
    clip_key: str,
    voiceover_slice: str = "",
    shot: "Shot | None" = None,                   # Phase 2c: originating shot (Aligned tier only)
    judge_score: float | None = None,             # Phase 2c: normalized judge verdict 0–1
    judge_review_threshold: float = 0.65,         # Phase 2c: threshold for ⚠️ warning
) -> bool:
    """Render a single clip card with video preview and scores.

    Returns True when the Replace button is clicked.

    Phase 2c additions (all optional, default to the pre-Phase-2c behavior):
    - ``shot``: when set, renders a ``🎬 Shot: "..."`` narration excerpt caption.
    - ``judge_score``: when set, appends a colored judge badge to the scores line.
    - ``judge_review_threshold``: score below this triggers a ``⚠️`` warning caption.
    """
    col_video, col_info = st.columns([1, 3])
    with col_video:
        try:
            st.video(asset.file_path)
        except Exception:
            st.caption(f"[{asset.filename}]")
    with col_info:
        if voiceover_slice:
            st.markdown(f':blue["{voiceover_slice}"]')
        # Phase 2c: shot narration excerpt
        if shot is not None:
            excerpt = shot.narration_excerpt[:60]
            if len(shot.narration_excerpt) > 60:
                excerpt += "…"
            st.caption(f'🎬 Shot: "{excerpt}"')
        st.caption(f"{asset.filename}")
        dur = asset.duration_seconds or 0.0
        label, color = _judge_score_badge(judge_score, judge_review_threshold)
        st.caption(
            f"Duration: {dur:.1f}s  ·  "
            f"Content: {content_score:.2f}  ·  "
            f"Style: {style_score:.2f}  ·  "
            f"Judge: :{color}[{label}]"
        )
        # Phase 2c: needs-review warning
        if judge_score is not None and judge_score < judge_review_threshold:
            st.caption(
                "⚠️ Judge confidence below threshold — review this clip before rendering."
            )
        replace_clicked = st.button("Replace", key=f"replace_{clip_key}")
    return replace_clicked
```

Note: the judge badge and warning are also rendered here (Tasks 4 and 5 add tests for them; the implementation lands in a single edit to avoid multiple passes over the same function). The type annotation `"Shot | None"` uses a forward reference string — no import of `Shot` at the top of the file is needed.

- [ ] **Step 4: Run the shot excerpt tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_step3_rendering.py::TestShotExcerptCaption -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 691 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/ui/views/step3_helpers.py tests/ui/test_step3_rendering.py
git commit -m "feat(ui): add shot narration excerpt caption to render_clip_card

Phase 2c: 🎬 Shot: \"...\" caption appears below the voiceover slice on
Aligned-tier clip cards; absent when shot=None (Fast tier default).
Narration truncated at 60 chars with ellipsis."
```

---

## Task 4: Judge score badge rendering in `render_clip_card`

**Files:**
- No source changes — badge rendering was added in Task 3's implementation step.
- Add tests to `tests/ui/test_step3_rendering.py`

**New tests added:** 4  
**Suite after task:** 695

### Context

The implementation is already in place from Task 3. This task adds the coverage that confirms the badge renders correctly in all four color tiers. Separating coverage tasks keeps commit history readable and ensures each color branch is explicitly tested.

### Step-by-step

- [ ] **Step 1: Write the badge rendering tests**

Append the following class to `tests/ui/test_step3_rendering.py`:

```python
# ---------------------------------------------------------------------------
# Task 4: judge score badge rendering
# ---------------------------------------------------------------------------

class TestJudgeBadgeRendering:
    """render_clip_card includes the Judge badge in the scores caption."""

    def _caption_calls(self, judge_score, threshold=0.65):
        from src.ui.views.step3_helpers import render_clip_card
        mock_st = MagicMock()
        col_video, col_info = MagicMock(), MagicMock()
        col_video.__enter__ = lambda s: s
        col_video.__exit__ = MagicMock(return_value=False)
        col_info.__enter__ = lambda s: s
        col_info.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [col_video, col_info]
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_clip_card(
                asset=_mk_asset(),
                content_score=0.8,
                style_score=0.7,
                clip_key="s0_c0",
                judge_score=judge_score,
                judge_review_threshold=threshold,
            )
        return [str(c) for c in mock_st.caption.call_args_list]

    def test_green_badge_at_high_score(self):
        calls = self._caption_calls(0.90)
        assert any(":green[0.90]" in c for c in calls), calls

    def test_orange_badge_at_moderate_score(self):
        calls = self._caption_calls(0.72)
        assert any(":orange[0.72]" in c for c in calls), calls

    def test_red_badge_at_low_score(self):
        calls = self._caption_calls(0.55)
        assert any(":red[0.55]" in c for c in calls), calls

    def test_gray_badge_when_no_judge_score(self):
        calls = self._caption_calls(None)
        assert any(":gray[no judge]" in c for c in calls), calls
```

- [ ] **Step 2: Run the badge rendering tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_step3_rendering.py::TestJudgeBadgeRendering -v
```

Expected: 4 tests PASS.

- [ ] **Step 3: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 695 tests PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/ui/test_step3_rendering.py
git commit -m "test(ui): add judge badge rendering coverage for all four color tiers

Phase 2c: green/orange/red/gray badges verified in render_clip_card."
```

---

## Task 5: `needs_review` warning icon rendering

**Files:**
- No source changes — warning rendering was added in Task 3's implementation step.
- Add tests to `tests/ui/test_step3_rendering.py`

**New tests added:** 3  
**Suite after task:** 698

### Context

The `⚠️` caption is emitted when `judge_score is not None and judge_score < judge_review_threshold`. Fast-tier clips (`judge_score=None`) must never trigger it even if a score happened to be low, because the gray badge signals "judge not run" rather than "bad score".

### Step-by-step

- [ ] **Step 1: Write the warning tests**

Append the following class to `tests/ui/test_step3_rendering.py`:

```python
# ---------------------------------------------------------------------------
# Task 5: needs_review warning icon
# ---------------------------------------------------------------------------

class TestNeedsReviewWarning:
    """⚠️ caption appears only when judge_score is set and below threshold."""

    def _caption_texts(self, judge_score, threshold=0.65):
        from src.ui.views.step3_helpers import render_clip_card
        mock_st = MagicMock()
        col_video, col_info = MagicMock(), MagicMock()
        col_video.__enter__ = lambda s: s
        col_video.__exit__ = MagicMock(return_value=False)
        col_info.__enter__ = lambda s: s
        col_info.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [col_video, col_info]
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_clip_card(
                asset=_mk_asset(),
                content_score=0.8,
                style_score=0.7,
                clip_key="s0_c0",
                judge_score=judge_score,
                judge_review_threshold=threshold,
            )
        return [str(c) for c in mock_st.caption.call_args_list]

    def test_warning_shown_when_score_below_threshold(self):
        calls = self._caption_texts(0.52)
        assert any("⚠️" in c for c in calls), (
            f"Expected ⚠️ warning in captions: {calls}"
        )

    def test_warning_not_shown_when_score_above_threshold(self):
        """Score above threshold — badge is orange but no warning."""
        calls = self._caption_texts(0.71)
        assert not any("⚠️" in c for c in calls), (
            f"Unexpected ⚠️ warning in captions: {calls}"
        )

    def test_warning_not_shown_when_no_judge_score(self):
        """Fast tier — score is None — no warning even though badge is gray."""
        calls = self._caption_texts(None)
        assert not any("⚠️" in c for c in calls), (
            f"Unexpected ⚠️ warning in captions: {calls}"
        )
```

- [ ] **Step 2: Run the warning tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_step3_rendering.py::TestNeedsReviewWarning -v
```

Expected: 3 tests PASS.

- [ ] **Step 3: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 698 tests PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/ui/test_step3_rendering.py
git commit -m "test(ui): cover needs_review ⚠️ warning — shown below threshold, absent on Fast tier

Phase 2c: three branches verified: below threshold, above threshold, score=None."
```

---

## Task 6: `SegmentAssets.rewritten_segments` field + segment header badge

**Files:**
- Modify: `src/pipeline/asset_selector.py` — add `rewritten_segments` field to `SegmentAssets`
- Modify: `src/ui/views/step3_helpers.py` — add rewritten badge block at top of `render_segment_clips`
- Add tests to `tests/ui/test_step3_rendering.py`

**New tests added:** 2  
**Suite after task:** 700

### Context

The `rewritten_segments` field is a forward-looking schema addition. Phase 2d populates it; Phase 2c only renders it. Today's default (`None`) means the badge block is skipped entirely — no empty placeholder, no changed behavior for any existing path.

The `render_segment_clips` function receives `sa` (a `SegmentAssets`) and `segment_index` (an `int`). The badge renders before any clip cards.

### Step-by-step

- [ ] **Step 1: Add `rewritten_segments` to `SegmentAssets`**

Open `src/pipeline/asset_selector.py`. Locate the `SegmentAssets` dataclass. The current last field is:

```python
    shots: list[Shot] | None = None  # Phase 2a: originating Shot per clip slot (shot-plan path only)
```

Add one field immediately after it:

```python
    rewritten_segments: set[int] | None = None  # Phase 2c schema; populated by Phase 2d
```

The full tail of the dataclass after the edit:

```python
    per_asset_judge_scores: list[float] = field(default_factory=list)
    shots: list[Shot] | None = None  # Phase 2a: originating Shot per clip slot (shot-plan path only)
    rewritten_segments: set[int] | None = None  # Phase 2c schema; populated by Phase 2d
```

No other changes to `asset_selector.py`.

- [ ] **Step 2: Add the rewritten badge to `render_segment_clips`**

Open `src/ui/views/step3_helpers.py`. Locate `render_segment_clips`. The function currently begins:

```python
def render_segment_clips(
    segment_index: int,
    sa,
    selection,
    default_transition: str | None,
    global_clip_offset: int,
) -> list[dict]:
    """Render all clips for one segment with cards, replacement, transitions.

    Returns a list of clip-transition override dicts (may be empty).
    """
    clip_overrides: list[dict] = []

    # Show segment context: voiceover text and search queries
    st.markdown(f"*{sa.segment.segment_text}*")
```

Insert the rewritten badge block **before** the `clip_overrides` list initialization, immediately inside the function body:

```python
    # Phase 2c: rewritten segment badge
    if (
        sa.rewritten_segments is not None
        and segment_index in sa.rewritten_segments
    ):
        st.markdown(
            "🔄 **Rewritten**",
            help="Narration for this segment was rewritten to improve clip availability.",
        )
```

The function body after the edit (top portion only):

```python
    clip_overrides: list[dict] = []

    # Phase 2c: rewritten segment badge
    if (
        sa.rewritten_segments is not None
        and segment_index in sa.rewritten_segments
    ):
        st.markdown(
            "🔄 **Rewritten**",
            help="Narration for this segment was rewritten to improve clip availability.",
        )

    # Show segment context: voiceover text and search queries
    st.markdown(f"*{sa.segment.segment_text}*")
```

- [ ] **Step 3: Write the rewritten badge tests**

Append the following class to `tests/ui/test_step3_rendering.py`:

```python
# ---------------------------------------------------------------------------
# Task 6: rewritten segment badge
# ---------------------------------------------------------------------------

class TestRewrittenBadge:
    """🔄 Rewritten badge renders when segment_index is in sa.rewritten_segments."""

    def _mk_sa(self, rewritten_segments):
        from src.pipeline.asset_selector import SegmentAssets
        from src.pipeline.brief_processor import ScriptSegment
        seg = ScriptSegment(
            segment_text="Buy now and save big.",
            segment_type="cta",
            target_duration=3.0,
            visual_search_queries=["product close-up"],
            visual_style_hint="",
        )
        return SegmentAssets(
            segment=seg,
            assets=[_mk_asset()],
            total_duration=3.0,
            needs_trimming=False,
            avg_content_score=0.7,
            avg_style_score=0.7,
            per_asset_content_scores=[0.7],
            per_asset_style_scores=[0.7],
            rewritten_segments=rewritten_segments,
        )

    def test_badge_shown_when_segment_in_set(self):
        from src.ui.views.step3_helpers import render_segment_clips
        mock_st = MagicMock()
        mock_st.columns.return_value = [
            MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)),
            MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)),
        ]
        mock_st.checkbox.return_value = False
        mock_st.session_state = {}
        mock_st.session_state.get = MagicMock(return_value=None)
        sa = self._mk_sa(rewritten_segments={0})
        selection = MagicMock()
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_segment_clips(
                segment_index=0,
                sa=sa,
                selection=selection,
                default_transition=None,
                global_clip_offset=0,
            )
        markdown_calls = [str(c) for c in mock_st.markdown.call_args_list]
        assert any("🔄" in c and "Rewritten" in c for c in markdown_calls), (
            f"Expected '🔄 Rewritten' in: {markdown_calls}"
        )

    def test_badge_hidden_when_rewritten_segments_is_none(self):
        from src.ui.views.step3_helpers import render_segment_clips
        mock_st = MagicMock()
        mock_st.columns.return_value = [
            MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)),
            MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)),
        ]
        mock_st.checkbox.return_value = False
        mock_st.session_state = {}
        mock_st.session_state.get = MagicMock(return_value=None)
        sa = self._mk_sa(rewritten_segments=None)
        selection = MagicMock()
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_segment_clips(
                segment_index=0,
                sa=sa,
                selection=selection,
                default_transition=None,
                global_clip_offset=0,
            )
        markdown_calls = [str(c) for c in mock_st.markdown.call_args_list]
        assert not any("🔄" in c for c in markdown_calls), (
            f"Unexpected '🔄' in: {markdown_calls}"
        )
```

- [ ] **Step 4: Run the rewritten badge tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_step3_rendering.py::TestRewrittenBadge -v
```

Expected: 2 tests PASS.

- [ ] **Step 5: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 700 tests PASS (678 baseline + 22 across Tasks 1–6).

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/asset_selector.py src/ui/views/step3_helpers.py tests/ui/test_step3_rendering.py
git commit -m "feat(ui): add rewritten_segments field and 🔄 segment badge

Phase 2c: SegmentAssets.rewritten_segments schema ready (None today;
Phase 2d populates it). Badge renders in render_segment_clips when
segment_index is in the set; absent when field is None."
```

---

## Task 7: `VisionJudge.score_single` method

**Files:**
- Modify: `src/pipeline/vision_judge.py` — add `score_single` method
- Add: `tests/pipeline/test_vision_judge_score_single.py` (new file in existing `tests/pipeline/` directory)

**New tests added:** 4  
**Suite after task:** 704

### Context

`score_single` is a thin wrapper over the existing `rank` method. It takes one `AssetRecord` and one `Shot`'s `visual_queries`, builds a single-element `JudgeCandidate` list, calls `rank`, and returns a normalized float (score / 100). It reuses `JUDGE_SYSTEM_PROMPT` verbatim — no separate prompt (see plan context section above).

Return type is `float` (normalized 0.0–1.0). The raw `JudgeVerdict.score` field is 0–100 (integer); divide by 100.0.

If `rank` returns an empty list (candidates list was empty or judge fallback returned nothing), return `0.0` rather than raising. If `rank` raises, the exception propagates to the caller (`replace_clip_in_selection` catches it in Task 8).

The `AssetRecord` carries `id` (UUID) and the database can yield keyframes for it. However, `score_single` receives the asset and must look up keyframes. Looking at how `AssetSelector` constructs `JudgeCandidate` objects: it calls `database.get_keyframes_for_assets([asset.id])` and maps the results. `score_single` follows the same pattern — it receives a `database` argument (passed by `replace_clip_in_selection`).

Full signature:

```python
def score_single(
    self,
    asset: "AssetRecord",
    visual_queries: list[str],
    narration_excerpt: str,
    database,
) -> float:
```

### Step-by-step

- [ ] **Step 1: Verify `tests/pipeline/` exists**

```bash
ls /Users/Dmytro/PycharmProjects/creative_pipeline/.worktrees/alignment-eval-harness/tests/pipeline/
```

Expected: directory exists (it was created in Phase 2a/2b). If not, create `tests/pipeline/__init__.py`.

- [ ] **Step 2: Write the failing tests**

Create `tests/pipeline/test_vision_judge_score_single.py`:

```python
"""Tests for VisionJudge.score_single (Phase 2c)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

from src.pipeline.vision_judge import JudgeVerdict, VisionJudge


def _mk_judge() -> VisionJudge:
    """VisionJudge with a mock genai client."""
    mock_client = MagicMock()
    return VisionJudge(genai_client=mock_client)


def _mk_asset(asset_id=None):
    from src.assets.database import AssetRecord
    return AssetRecord(
        id=asset_id or uuid4(),
        file_path="clip.mp4",
        filename="clip.mp4",
        duration_seconds=3.0,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


class TestScoreSingle:
    def test_returns_normalized_float(self):
        """score_single returns rank's integer score divided by 100."""
        judge = _mk_judge()
        asset = _mk_asset()

        fake_verdict = JudgeVerdict(asset_id=str(asset.id), score=78, reason="good")
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", return_value=[fake_verdict]) as mock_rank:
            result = judge.score_single(
                asset=asset,
                visual_queries=["bright scene"],
                narration_excerpt="Buy now.",
                database=mock_db,
            )

        assert abs(result - 0.78) < 1e-6
        mock_rank.assert_called_once()

    def test_returns_0_when_rank_empty(self):
        """Empty rank result (no candidates matched) returns 0.0."""
        judge = _mk_judge()
        asset = _mk_asset()
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", return_value=[]):
            result = judge.score_single(
                asset=asset,
                visual_queries=["scene"],
                narration_excerpt="x",
                database=mock_db,
            )

        assert result == 0.0

    def test_passes_narration_and_queries_to_rank(self):
        """rank() receives the narration_excerpt and visual_queries verbatim."""
        judge = _mk_judge()
        asset = _mk_asset()
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", return_value=[]) as mock_rank:
            judge.score_single(
                asset=asset,
                visual_queries=["outdoor scene", "sunshine"],
                narration_excerpt="Feel the warmth.",
                database=mock_db,
            )

        call_kwargs = mock_rank.call_args
        assert call_kwargs[1].get("narration_excerpt") == "Feel the warmth." or \
               (call_kwargs[0] and call_kwargs[0][0] == "Feel the warmth.")
        # visual_queries must be passed through
        all_args = str(call_kwargs)
        assert "outdoor scene" in all_args

    def test_propagates_rank_exception(self):
        """If rank() raises, score_single lets it propagate (caller handles it)."""
        judge = _mk_judge()
        asset = _mk_asset()
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", side_effect=RuntimeError("Gemini error")):
            with pytest.raises(RuntimeError, match="Gemini error"):
                judge.score_single(
                    asset=asset,
                    visual_queries=["q"],
                    narration_excerpt="x",
                    database=mock_db,
                )
```

- [ ] **Step 3: Run the tests to confirm failure**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/pipeline/test_vision_judge_score_single.py -v
```

Expected: FAIL with `AttributeError: 'VisionJudge' object has no attribute 'score_single'`.

- [ ] **Step 4: Add `score_single` to `VisionJudge` in `src/pipeline/vision_judge.py`**

Open `src/pipeline/vision_judge.py`. After the `rank` method's closing line (after the `verdicts.sort(...)` and `return verdicts` lines), add the following method:

```python
    def score_single(
        self,
        asset: "AssetRecord",
        visual_queries: list[str],
        narration_excerpt: str,
        database,
    ) -> float:
        """Score one asset against a shot's visual queries and narration.

        Reuses JUDGE_SYSTEM_PROMPT verbatim (same as batch ranking).
        Returns a normalized float 0.0–1.0 (raw score / 100).
        Returns 0.0 when rank produces no verdicts.
        Raises on Gemini transport errors (caller is responsible for catch).

        Args:
            asset: The AssetRecord to score.
            visual_queries: The shot's visual_queries list.
            narration_excerpt: The shot's narration_excerpt string.
            database: AssetDatabase instance used to look up keyframe paths.
        """
        from src.pipeline.vision_judge import JudgeCandidate  # self-module import; avoids circular at top level

        kfs_map = database.get_keyframes_for_assets(
            [asset.id] if asset.id else [],
        )
        kfs = kfs_map.get(asset.id) or []
        keyframe_paths = [kf.file_path for kf in kfs]

        candidate = JudgeCandidate(
            asset_id=str(asset.id) if asset.id else "",
            keyframe_paths=keyframe_paths,
        )
        verdicts = self.rank(
            narration_excerpt=narration_excerpt,
            visual_queries=visual_queries,
            candidates=[candidate],
        )
        if not verdicts:
            return 0.0
        return verdicts[0].score / 100.0
```

Note: `JudgeCandidate` is in the same module (`src/pipeline/vision_judge.py`), so the self-module import line can simply reference it directly without a relative import — replace the import line with a direct reference:

```python
        candidate = JudgeCandidate(
            asset_id=str(asset.id) if asset.id else "",
            keyframe_paths=keyframe_paths,
        )
```

(Remove the `from src.pipeline.vision_judge import JudgeCandidate` line; `JudgeCandidate` is defined at the top of the same file and is already in scope.)

The keyframe paths: `KeyframeRecord` has a `file_path` attribute (confirmed from the database module). If `kfs` is empty the candidate has an empty `keyframe_paths` list — `rank` handles this gracefully.

- [ ] **Step 5: Run the `score_single` tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/pipeline/test_vision_judge_score_single.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 6: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 704 tests PASS.

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/vision_judge.py tests/pipeline/test_vision_judge_score_single.py
git commit -m "feat(pipeline): add VisionJudge.score_single for per-clip judge re-score

Phase 2c: wraps rank() with a single-candidate call; reuses JUDGE_SYSTEM_PROMPT
verbatim. Returns normalized float 0.0-1.0. Caller catches transport errors."
```

---

## Task 8: Re-run judge on replacement (`replace_clip_in_selection`)

**Files:**
- Modify: `src/ui/pipeline_runner.py` — store `self._vision_judge` in `__init__`; add gated judge re-score block in `replace_clip_in_selection`
- Add: `tests/ui/test_pipeline_runner_judge_rescore.py`

**New tests added:** 3  
**Suite after task:** 707

### Context

Currently `PipelineRunner.__init__` constructs `vision_judge` as a local variable and passes it to `AssetSelector`, but does not store it on `self`. Adding `self._vision_judge = vision_judge` (after the conditional construction) gives `replace_clip_in_selection` access to it.

The re-score branch fires only when:
1. `self.tier == PipelineTier.ALIGNED` — Fast tier clips have no judge score; do not add latency.
2. `self._vision_judge is not None` — defensive guard (should always be true on Aligned tier but avoids NoneType errors if construction failed silently).
3. `sa.shots is not None and clip_index < len(sa.shots) and sa.shots[clip_index] is not None` — non-shot-plan clips have no narration excerpt to pass to the judge.

On error, the `except Exception` block logs at ERROR and leaves the old score unchanged (or inserts `None` / skips insertion if no prior score exists). The clip replacement still proceeds regardless.

The `render_segment_clips` wiring (passing `shot`, `judge_score`, `judge_review_threshold` from `sa` into `render_clip_card`) is also added in this task, completing the end-to-end data flow.

### Step-by-step

- [ ] **Step 1: Write the failing tests**

Create `tests/ui/test_pipeline_runner_judge_rescore.py`:

```python
"""Tests for judge re-score on clip replacement (Phase 2c)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

from src.config import PipelineTier
from src.pipeline.asset_selector import SegmentAssets, SelectionResult, TrimSpec
from src.pipeline.brief_processor import ScriptSegment
from src.pipeline.shot_planner import Shot
from src.assets.database import AssetRecord


def _mk_asset(duration: float = 3.0) -> AssetRecord:
    return AssetRecord(
        id=uuid4(),
        file_path="clip.mp4",
        filename="clip.mp4",
        duration_seconds=duration,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


def _mk_runner(tier: PipelineTier, mock_vision_judge=None):
    """Build a PipelineRunner without __init__ and inject deps manually."""
    from src.ui.pipeline_runner import PipelineRunner
    runner = PipelineRunner.__new__(PipelineRunner)
    runner.tier = tier
    runner._vision_judge = mock_vision_judge

    fake_db = MagicMock()
    fake_db.get_keyframes_for_assets.return_value = {}
    runner.database = fake_db

    fake_selector = MagicMock()
    fake_selector._compute_coherence.return_value = 0.9
    runner.asset_selector = fake_selector
    return runner


def _mk_selection(sa: SegmentAssets) -> SelectionResult:
    return SelectionResult(
        segment_assets=[sa],
        style_anchor_asset_id=None,
        style_coherence_score=0.9,
        anchor_mode="none",
    )


def _mk_sa(shots, judge_scores) -> SegmentAssets:
    seg = ScriptSegment(
        segment_text="Hook text.",
        segment_type="hook",
        target_duration=2.0,
        visual_search_queries=["action shot"],
        visual_style_hint="",
    )
    old_asset = _mk_asset(4.0)
    return SegmentAssets(
        segment=seg,
        assets=[old_asset],
        total_duration=4.0,
        needs_trimming=False,
        avg_content_score=0.6,
        avg_style_score=0.6,
        per_asset_content_scores=[0.6],
        per_asset_style_scores=[0.6],
        alternatives=[[]],
        per_alternative_content_scores=[[]],
        per_alternative_style_scores=[[]],
        shots=shots,
        per_asset_judge_scores=judge_scores,
        clip_trim_specs=(
            [TrimSpec(start_sec=0.0, duration_sec=2.0, anchor_keyframe_ts=1.0)]
            if shots is not None else []
        ),
    )


class TestJudgeRescoreOnReplacement:
    def test_aligned_tier_reruns_judge_and_updates_score(self):
        """On Aligned tier, replacing a shot-plan clip calls score_single and updates per_asset_judge_scores."""
        mock_vj = MagicMock()
        mock_vj.score_single.return_value = 0.88

        shot = Shot(
            index=0, start_sec=0.0, end_sec=2.0,
            narration_excerpt="Buy now.", visual_queries=["product"],
        )
        sa = _mk_sa(shots=[shot], judge_scores=[0.52])
        runner = _mk_runner(tier=PipelineTier.ALIGNED, mock_vision_judge=mock_vj)
        selection = _mk_selection(sa)

        new_asset = _mk_asset(3.0)
        runner.replace_clip_in_selection(
            selection=selection,
            segment_index=0,
            clip_index=0,
            new_asset=new_asset,
            query_embeddings=[np.ones(1152, dtype=np.float32)],
            style_anchor=None,
        )

        mock_vj.score_single.assert_called_once()
        assert abs(sa.per_asset_judge_scores[0] - 0.88) < 1e-6

    def test_fast_tier_does_not_call_score_single(self):
        """On Fast tier, score_single is never called even when shots are set."""
        mock_vj = MagicMock()
        shot = Shot(
            index=0, start_sec=0.0, end_sec=2.0,
            narration_excerpt="Buy now.", visual_queries=["product"],
        )
        sa = _mk_sa(shots=[shot], judge_scores=[0.52])
        runner = _mk_runner(tier=PipelineTier.FAST, mock_vision_judge=mock_vj)
        selection = _mk_selection(sa)

        new_asset = _mk_asset(3.0)
        runner.replace_clip_in_selection(
            selection=selection,
            segment_index=0,
            clip_index=0,
            new_asset=new_asset,
            query_embeddings=[np.ones(1152, dtype=np.float32)],
            style_anchor=None,
        )

        mock_vj.score_single.assert_not_called()
        # Original score unchanged
        assert abs(sa.per_asset_judge_scores[0] - 0.52) < 1e-6

    def test_aligned_tier_skips_rescore_when_shots_is_none(self):
        """Non-shot-plan assets (sa.shots=None) skip re-score on Aligned tier."""
        mock_vj = MagicMock()
        sa = _mk_sa(shots=None, judge_scores=[])
        runner = _mk_runner(tier=PipelineTier.ALIGNED, mock_vision_judge=mock_vj)
        selection = _mk_selection(sa)

        new_asset = _mk_asset(3.0)
        runner.replace_clip_in_selection(
            selection=selection,
            segment_index=0,
            clip_index=0,
            new_asset=new_asset,
            query_embeddings=[np.ones(1152, dtype=np.float32)],
            style_anchor=None,
        )

        mock_vj.score_single.assert_not_called()
```

- [ ] **Step 2: Run the tests to confirm failure**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_pipeline_runner_judge_rescore.py -v
```

Expected: FAIL — `runner._vision_judge` does not exist on a real `PipelineRunner`, and the re-score branch is not yet in `replace_clip_in_selection`.

- [ ] **Step 3: Store `self._vision_judge` in `PipelineRunner.__init__`**

Open `src/ui/pipeline_runner.py`. Locate the conditional vision judge construction block:

```python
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
```

Add `self._vision_judge = vision_judge` immediately before the `self.asset_selector = AssetSelector(...)` line:

```python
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
        self._vision_judge = vision_judge  # Phase 2c: stored for single-clip re-score
        self.asset_selector = AssetSelector(
            top_k_per_query=settings.retrieval_top_k,
            vision_judge=vision_judge,
            vision_judge_top_k=settings.vision_judge_top_k,
        )
```

- [ ] **Step 4: Add the judge re-score branch to `replace_clip_in_selection`**

Open `src/ui/pipeline_runner.py`. Locate `replace_clip_in_selection`. The method currently ends with:

```python
        # Recalculate overall style coherence
        all_assets = [a for seg_a in selection.segment_assets for a in seg_a.assets]
        selection.style_coherence_score = self.asset_selector._compute_coherence(all_assets)

        return selection
```

Insert the judge re-score block **before** the coherence recalculation line:

```python
        # Phase 2c: re-run VisionJudge for Aligned tier shot-plan clips
        if (
            self.tier == PipelineTier.ALIGNED
            and self._vision_judge is not None
            and sa.shots is not None
            and clip_index < len(sa.shots)
            and sa.shots[clip_index] is not None
        ):
            shot = sa.shots[clip_index]
            try:
                new_score = self._vision_judge.score_single(
                    asset=new_asset,
                    visual_queries=shot.visual_queries,
                    narration_excerpt=shot.narration_excerpt,
                    database=self.database,
                )
                logger.info(
                    "VisionJudge re-scored replacement clip %s: %.3f",
                    new_asset.filename,
                    new_score,
                )
                if clip_index < len(sa.per_asset_judge_scores):
                    sa.per_asset_judge_scores[clip_index] = new_score
                else:
                    sa.per_asset_judge_scores.extend(
                        [0.0] * (clip_index - len(sa.per_asset_judge_scores))
                    )
                    sa.per_asset_judge_scores.append(new_score)
            except Exception:
                logger.error(
                    "VisionJudge.score_single failed for clip %s; keeping old score",
                    new_asset.filename,
                    exc_info=True,
                )

        # Recalculate overall style coherence
        all_assets = [a for seg_a in selection.segment_assets for a in seg_a.assets]
        selection.style_coherence_score = self.asset_selector._compute_coherence(all_assets)

        return selection
```

The `PipelineTier` import: it is already imported at the top of `pipeline_runner.py` (added in Phase 2b). Confirm with grep — if not present, add `from src.config import PipelineTier` to the imports.

- [ ] **Step 5: Wire `render_segment_clips` to pass Phase 2c fields to `render_clip_card`**

Open `src/ui/views/step3_helpers.py`. Locate the per-clip loop inside `render_segment_clips`:

```python
    for j, asset in enumerate(sa.assets):
        cs = sa.per_asset_content_scores[j] if j < len(sa.per_asset_content_scores) else 0.0
        ss = sa.per_asset_style_scores[j] if j < len(sa.per_asset_style_scores) else 0.0
        clip_key = f"s{segment_index}_c{j}"
        is_replacing = st.session_state.get(replacing_key) == j
        vo_slice = _estimate_voiceover_slice(sa.segment.segment_text, clip_durations, j)

        if is_replacing:
            # Side-by-side: clip card on left, replacement panel on right
            col_left, col_right = st.columns([2, 3])
            with col_left:
                replace_clicked = render_clip_card(asset, cs, ss, clip_key, voiceover_slice=vo_slice)
            with col_right:
                render_replacement_panel(segment_index, j, sa, selection)
        else:
            replace_clicked = render_clip_card(asset, cs, ss, clip_key, voiceover_slice=vo_slice)
```

Replace it with:

```python
    for j, asset in enumerate(sa.assets):
        cs = sa.per_asset_content_scores[j] if j < len(sa.per_asset_content_scores) else 0.0
        ss = sa.per_asset_style_scores[j] if j < len(sa.per_asset_style_scores) else 0.0
        clip_key = f"s{segment_index}_c{j}"
        is_replacing = st.session_state.get(replacing_key) == j
        vo_slice = _estimate_voiceover_slice(sa.segment.segment_text, clip_durations, j)

        # Phase 2c: extract shot and judge score for badge/excerpt rendering
        from src.config import settings as _settings
        shot = (
            sa.shots[j]
            if sa.shots is not None and j < len(sa.shots)
            else None
        )
        judge_score = (
            sa.per_asset_judge_scores[j]
            if sa.per_asset_judge_scores and j < len(sa.per_asset_judge_scores)
            else None
        )

        if is_replacing:
            # Side-by-side: clip card on left, replacement panel on right
            col_left, col_right = st.columns([2, 3])
            with col_left:
                replace_clicked = render_clip_card(
                    asset, cs, ss, clip_key,
                    voiceover_slice=vo_slice,
                    shot=shot,
                    judge_score=judge_score,
                    judge_review_threshold=_settings.judge_review_threshold,
                )
            with col_right:
                render_replacement_panel(segment_index, j, sa, selection)
        else:
            replace_clicked = render_clip_card(
                asset, cs, ss, clip_key,
                voiceover_slice=vo_slice,
                shot=shot,
                judge_score=judge_score,
                judge_review_threshold=_settings.judge_review_threshold,
            )
```

Note: the `from src.config import settings as _settings` line is placed inside the loop body to avoid a top-level circular import (the same pattern used elsewhere in the file). If the file already imports `settings` at module level, use the existing import instead and remove the inner import.

- [ ] **Step 6: Run the re-score tests**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ui/test_pipeline_runner_judge_rescore.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 7: Run the full suite**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -x -q
```

Expected: 707 tests PASS (678 baseline + 29 across all tasks).

- [ ] **Step 8: Commit**

```bash
git add src/ui/pipeline_runner.py src/ui/views/step3_helpers.py tests/ui/test_pipeline_runner_judge_rescore.py
git commit -m "feat(ui): re-run VisionJudge.score_single on clip replacement (Aligned tier)

Phase 2c: PipelineRunner stores self._vision_judge; replace_clip_in_selection
calls score_single for Aligned-tier shot-plan clips and updates
per_asset_judge_scores[clip_index]. Fast tier and non-shot-plan clips unchanged.
Also wires render_segment_clips to pass shot/judge_score/threshold to clip cards."
```

---

## Task 9: Docs — update ARCHITECTURE.md

**Files:**
- Modify: `docs/ARCHITECTURE.md` — add Phase 2c badge system section

**New tests added:** 0  
**Suite after task:** 707 (unchanged)

### Context

This is the implementer's final task after all tests pass. It documents the new fields, the badge system, and the judge re-score flow so the next phase can reference stable architecture decisions.

### Step-by-step

- [ ] **Step 1: Confirm all tests pass before editing docs**

```bash
PYTHONPATH=. /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/python -m pytest tests/ -q
```

Expected: 707 PASS, 0 failures.

- [ ] **Step 2: Open `docs/ARCHITECTURE.md` and locate the Phase 2b section**

Find the section that documents Phase 2b's `PipelineTier` enum and sidebar radio. The Phase 2c section goes immediately after it.

- [ ] **Step 3: Add the Phase 2c section**

Append the following content after the Phase 2b section:

```markdown
### Phase 2c — UI badges + judge re-score on replacement

**New config field:**
- `Settings.judge_review_threshold: float = 0.65` — threshold below which the `⚠️` needs-review badge fires on a clip card. Env var: `JUDGE_REVIEW_THRESHOLD`.

**New `SegmentAssets` field:**
- `rewritten_segments: set[int] | None = None` — set of segment indices whose narration was rewritten by Phase 2d. `None` (default) suppresses the badge entirely. When populated, `render_segment_clips` renders a `🔄 Rewritten` badge in the segment header.

**`_judge_score_badge` helper (`src/ui/views/step3_helpers.py`):**
- Pure function `(score: float | None, threshold: float = 0.65) → (label: str, color: str)`.
- Color tiers: `green` (≥ 0.85), `orange` (≥ threshold, < 0.85), `red` (< threshold), `gray` (no score).
- Unit-testable without Streamlit.

**`render_clip_card` extension:**
- New keyword params: `shot`, `judge_score`, `judge_review_threshold` (all default to values that reproduce pre-2c behavior when omitted).
- Renders `🎬 Shot: "..."` narration excerpt (first 60 chars) when `shot` is set.
- Renders `:color[score]` judge badge in the scores caption line.
- Renders `⚠️` warning caption when `judge_score < judge_review_threshold` (never fires when `judge_score` is `None`).

**`VisionJudge.score_single` (`src/pipeline/vision_judge.py`):**
- Wraps `rank()` for a single-asset evaluation.
- Reuses `JUDGE_SYSTEM_PROMPT` verbatim (no separate prompt).
- Returns `float` (raw score / 100.0); returns `0.0` on empty rank result.
- Raises on transport errors — caller (`replace_clip_in_selection`) catches and logs.

**`replace_clip_in_selection` re-score branch (`src/ui/pipeline_runner.py`):**
- Fires when: `tier == ALIGNED` AND `_vision_judge is not None` AND `sa.shots[clip_index] is not None`.
- Calls `score_single`; updates `sa.per_asset_judge_scores[clip_index]`.
- On error: logs at ERROR, old score preserved, replacement still proceeds.
- Fast tier path: unchanged, no latency added.
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: update ARCHITECTURE.md for Phase 2c badge system and judge re-score

Documents judge_review_threshold, rewritten_segments, _judge_score_badge,
render_clip_card extensions, score_single, and replace_clip_in_selection branch."
```

---

## Self-review

### Spec coverage matrix

| Spec component | Plan task | Coverage |
|---|---|---|
| `Settings.judge_review_threshold` field | Task 1 | Full — field added, env var documented, 4 tests |
| `_judge_score_badge` pure helper | Task 2 | Full — all 4 tiers + custom threshold + boundary |
| Shot narration excerpt in `render_clip_card` | Task 3 | Full — rendered, absent on None, truncated at 60 |
| Judge badge in scores caption | Task 4 | Full — green/orange/red/gray all tested |
| `⚠️` needs-review warning | Task 5 | Full — below/above threshold, None score all tested |
| `SegmentAssets.rewritten_segments` field | Task 6 | Full — field added, badge shown/hidden tested |
| `🔄 Rewritten` segment header badge | Task 6 | Full — renders in `render_segment_clips` |
| `render_segment_clips` wiring | Task 8 Step 5 | Full — shot/judge_score/threshold passed to clip cards |
| `VisionJudge.score_single` | Task 7 | Full — normalized return, empty rank, exception propagation |
| Judge re-score on replacement (Aligned) | Task 8 | Full — score updated, Fast tier skipped, shots=None skipped |
| Error handling: score_single raises | Task 8 | Full — caught, logged, replacement still proceeds |
| Error handling: shots length mismatch | Implicit | Guarded by `j < len(sa.shots)` in wiring code |
| Error handling: judge_scores shorter | Implicit | Guarded by `j < len(sa.per_asset_judge_scores)` |
| ARCHITECTURE.md update | Task 9 | Full |
| Out of scope: Phase 2d files | N/A | Not touched |
| Out of scope: prompt tuning | Context note | Documented as deferred to Phase 2e |

### Placeholder scan

No `TODO`, `FIXME`, `...`, `pass` (stub), or `raise NotImplementedError` appear in any code block in this plan. All code blocks contain complete, runnable implementations.

### Type consistency

- `_judge_score_badge` returns `tuple[str, str]` — consistent with usage in `render_clip_card` (`label, color = ...`).
- `render_clip_card` new params: `shot: "Shot | None" = None` (forward ref string, no top-level import needed), `judge_score: float | None = None`, `judge_review_threshold: float = 0.65`. All default to pre-2c behavior.
- `SegmentAssets.rewritten_segments: set[int] | None = None` — no `field(default_factory=...)` needed; `None` is safe as a default for a field with a mutable type only when the default itself is `None` (it is here).
- `VisionJudge.score_single` returns `float`. `JudgeVerdict.score` is `int` (0–100); dividing by `100.0` produces a `float` — correct.
- `self._vision_judge` is typed as `VisionJudge | None` (implicit from the assignment). The guard `self._vision_judge is not None` satisfies the type checker before calling `score_single`.

### Ambiguity resolutions

1. **`_judge_score_badge` signature**: spec shows two forms (with and without `threshold`). Plan uses the parameterized form `(score, threshold=0.65)` as the spec's final locked form. The 0.65 default is consistent with `settings.judge_review_threshold`.
2. **`score_single` database argument**: the spec says the method "runs one visual query evaluation against one asset" but does not spell out how keyframes are fetched. Plan follows the same pattern as `AssetSelector` — pass `database` as an argument. This avoids coupling `VisionJudge` to `PipelineRunner` directly.
3. **`self._vision_judge` not stored in original runner**: the spec's `replace_clip_in_selection` pseudocode uses `self._vision_judge is not None` — but the runner currently only stores the judge in `AssetSelector._vision_judge`. Plan explicitly adds `self._vision_judge = vision_judge` to `__init__` in Task 8 Step 3.
4. **`from src.config import settings` inside loop**: the spec shows this import at the function top level. Plan uses an inner import to be safe against circular imports (a pattern already present in `step3_helpers.py` for `generate.py`). If no circular import risk exists, the implementer may move it to function scope (top of `render_segment_clips`) instead.

### Estimated test count after full execution

| Task | New tests | Cumulative |
|---|---|---|
| Baseline | — | 678 |
| Task 1 | 4 | 682 |
| Task 2 | 6 | 688 |
| Task 3 | 3 | 691 |
| Task 4 | 4 | 695 |
| Task 5 | 3 | 698 |
| Task 6 | 2 | 700 |
| Task 7 | 4 | 704 |
| Task 8 | 3 | 707 |
| Task 9 | 0 | 707 |

**Total new tests: 29. Estimated final suite: 707 passing.**
