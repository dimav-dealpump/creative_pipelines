# Caption Re-editing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow users to re-burn captions with different styles on an already-rendered video, without regenerating the full pipeline (TTS, composition, audio mixing).

**Architecture:** Save the pre-caption video and word timestamps to `output/.intermediates/<render_id>/` during initial render. A new `reburn_captions()` method on `Stage1Pipeline` regenerates only the ASS file and burns it. TTL-based cleanup (6 hours) + session-level cleanup prevents stale files from accumulating.

**Tech Stack:** Python, FFmpeg (libass), Streamlit, dataclasses, JSON serialization

**Spec:** `docs/superpowers/specs/2026-04-03-caption-reedit-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `src/pipeline/stage1.py` | Modify | Add `intermediate_id` to `RenderResult`, save intermediates in `render()`, add `reburn_captions()` |
| `src/pipeline/intermediates.py` | Create | `save_intermediate()`, `load_intermediate()`, `delete_intermediate()`, `cleanup_stale_intermediates()` |
| `src/ui/views/generate.py` | Modify | Extract caption form to helper, add "Edit Captions" flow in Step 4 |
| `src/ui/pipeline_runner.py` | Modify | Add `reburn_captions()` wrapper |
| `src/ui/app.py` | Modify | Call `cleanup_stale_intermediates()` at startup |
| `tests/test_intermediates.py` | Create | Tests for intermediate storage and TTL cleanup |
| `tests/test_stage1.py` | Modify | Tests for `reburn_captions()` and intermediate saving |

---

### Task 1: Intermediate Storage Module

**Files:**
- Create: `src/pipeline/intermediates.py`
- Create: `tests/test_intermediates.py`

- [ ] **Step 1: Write failing tests for `save_intermediate()`**

```python
# tests/test_intermediates.py
import json
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from src.pipeline.intermediates import (
    save_intermediate,
    load_intermediate,
    delete_intermediate,
    cleanup_stale_intermediates,
)
from src.voiceover.elevenlabs_tts import WordTimestamp
from src.captions.ass_generator import CaptionStyle


def _make_timestamps() -> list[WordTimestamp]:
    return [
        WordTimestamp(word="hello", start_ms=0, end_ms=500),
        WordTimestamp(word="world", start_ms=500, end_ms=1000),
    ]


class TestSaveIntermediate:
    def test_saves_video_and_metadata(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        pre_caption_video = tmp_path / "mixed.mp4"
        pre_caption_video.write_bytes(b"fake video data")
        timestamps = _make_timestamps()
        style = CaptionStyle.BOLD_WHITE
        output_path = tmp_path / "final.mp4"

        render_id = save_intermediate(
            pre_caption_video=pre_caption_video,
            word_timestamps=timestamps,
            caption_style=style,
            output_path=output_path,
            intermediates_dir=intermediates_dir,
        )

        inter_dir = intermediates_dir / render_id
        assert inter_dir.exists()
        assert (inter_dir / "pre_caption.mp4").exists()
        assert (inter_dir / "pre_caption.mp4").read_bytes() == b"fake video data"

        meta = json.loads((inter_dir / "metadata.json").read_text())
        assert len(meta["word_timestamps"]) == 2
        assert meta["word_timestamps"][0]["word"] == "hello"
        assert meta["output_path"] == str(output_path)
        assert "created_at" in meta

    def test_render_id_format(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        # Format: YYYYMMDD_HHMMSS_xxxx
        parts = render_id.split("_")
        assert len(parts) == 3
        assert len(parts[0]) == 8   # date
        assert len(parts[1]) == 6   # time
        assert len(parts[2]) == 4   # random suffix
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_intermediates.py::TestSaveIntermediate -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.pipeline.intermediates'`

- [ ] **Step 3: Implement `save_intermediate()`**

```python
# src/pipeline/intermediates.py
"""Intermediate file storage for caption re-editing.

Saves pre-caption videos and word timestamps so captions can be
re-burned with different styles without regenerating the full pipeline.
"""
from __future__ import annotations

import json
import logging
import shutil
import string
import random
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from src.captions.ass_generator import CaptionStyle
from src.voiceover.elevenlabs_tts import WordTimestamp

logger = logging.getLogger(__name__)

DEFAULT_INTERMEDIATES_DIR = Path("output/.intermediates")


def _generate_render_id() -> str:
    """Generate a render ID: YYYYMMDD_HHMMSS_xxxx."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    return f"{timestamp}_{suffix}"


def save_intermediate(
    pre_caption_video: Path,
    word_timestamps: list[WordTimestamp],
    caption_style: CaptionStyle,
    output_path: Path,
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
) -> str:
    """Save pre-caption video and metadata for later caption re-editing.

    Returns the render_id identifying this intermediate.
    """
    render_id = _generate_render_id()
    inter_dir = intermediates_dir / render_id
    inter_dir.mkdir(parents=True, exist_ok=True)

    # Copy the pre-caption video
    shutil.copy2(pre_caption_video, inter_dir / "pre_caption.mp4")

    # Write metadata
    metadata = {
        "word_timestamps": [asdict(wt) for wt in word_timestamps],
        "caption_style": asdict(caption_style),
        "output_path": str(output_path),
        "created_at": datetime.now().isoformat(),
    }
    (inter_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8",
    )

    logger.info("Saved intermediate %s -> %s", render_id, inter_dir)
    return render_id
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_intermediates.py::TestSaveIntermediate -v`
Expected: PASS

- [ ] **Step 5: Write failing tests for `load_intermediate()`**

Add to `tests/test_intermediates.py`:

```python
class TestLoadIntermediate:
    def test_loads_metadata_and_paths(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"video data")
        style = CaptionStyle(font_size=72)

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=style,
            output_path=tmp_path / "final.mp4",
            intermediates_dir=intermediates_dir,
        )

        result = load_intermediate(render_id, intermediates_dir)

        assert result["pre_caption_video"] == intermediates_dir / render_id / "pre_caption.mp4"
        assert len(result["word_timestamps"]) == 2
        assert result["word_timestamps"][0].word == "hello"
        assert result["word_timestamps"][0].start_ms == 0
        assert result["output_path"] == str(tmp_path / "final.mp4")

    def test_missing_intermediate_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_intermediate("nonexistent_id", tmp_path / ".intermediates")
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `pytest tests/test_intermediates.py::TestLoadIntermediate -v`
Expected: FAIL with `ImportError` (load_intermediate not defined)

- [ ] **Step 7: Implement `load_intermediate()`**

Add to `src/pipeline/intermediates.py`:

```python
def load_intermediate(
    render_id: str,
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
) -> dict:
    """Load intermediate metadata and return paths + deserialized data.

    Returns dict with keys: pre_caption_video, word_timestamps, output_path, created_at.
    """
    inter_dir = intermediates_dir / render_id
    meta_path = inter_dir / "metadata.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"Intermediate not found: {render_id}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    word_timestamps = [
        WordTimestamp(word=wt["word"], start_ms=wt["start_ms"], end_ms=wt["end_ms"])
        for wt in metadata["word_timestamps"]
    ]

    return {
        "pre_caption_video": inter_dir / "pre_caption.mp4",
        "word_timestamps": word_timestamps,
        "output_path": metadata["output_path"],
        "created_at": metadata["created_at"],
    }
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `pytest tests/test_intermediates.py::TestLoadIntermediate -v`
Expected: PASS

- [ ] **Step 9: Write failing tests for `delete_intermediate()` and `cleanup_stale_intermediates()`**

Add to `tests/test_intermediates.py`:

```python
class TestDeleteIntermediate:
    def test_deletes_directory(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        assert (intermediates_dir / render_id).exists()
        delete_intermediate(render_id, intermediates_dir)
        assert not (intermediates_dir / render_id).exists()

    def test_missing_intermediate_is_noop(self, tmp_path: Path) -> None:
        # Should not raise
        delete_intermediate("nonexistent", tmp_path / ".intermediates")


class TestCleanupStaleIntermediates:
    def test_deletes_old_entries(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        # Backdate the metadata
        meta_path = intermediates_dir / render_id / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["created_at"] = (datetime.now() - timedelta(hours=7)).isoformat()
        meta_path.write_text(json.dumps(meta))

        deleted = cleanup_stale_intermediates(intermediates_dir, max_age_hours=6.0)
        assert deleted == 1
        assert not (intermediates_dir / render_id).exists()

    def test_keeps_fresh_entries(self, tmp_path: Path) -> None:
        intermediates_dir = tmp_path / ".intermediates"
        video = tmp_path / "mixed.mp4"
        video.write_bytes(b"data")

        render_id = save_intermediate(
            pre_caption_video=video,
            word_timestamps=_make_timestamps(),
            caption_style=CaptionStyle(),
            output_path=tmp_path / "out.mp4",
            intermediates_dir=intermediates_dir,
        )

        deleted = cleanup_stale_intermediates(intermediates_dir, max_age_hours=6.0)
        assert deleted == 0
        assert (intermediates_dir / render_id).exists()

    def test_empty_dir_returns_zero(self, tmp_path: Path) -> None:
        deleted = cleanup_stale_intermediates(tmp_path / ".intermediates", max_age_hours=6.0)
        assert deleted == 0
```

- [ ] **Step 10: Run tests to verify they fail**

Run: `pytest tests/test_intermediates.py::TestDeleteIntermediate tests/test_intermediates.py::TestCleanupStaleIntermediates -v`
Expected: FAIL

- [ ] **Step 11: Implement `delete_intermediate()` and `cleanup_stale_intermediates()`**

Add to `src/pipeline/intermediates.py`:

```python
def delete_intermediate(
    render_id: str,
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
) -> None:
    """Delete a specific intermediate directory."""
    inter_dir = intermediates_dir / render_id
    if inter_dir.exists():
        shutil.rmtree(inter_dir)
        logger.info("Deleted intermediate: %s", render_id)


def cleanup_stale_intermediates(
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
    max_age_hours: float = 6.0,
) -> int:
    """Delete intermediate directories older than max_age_hours.

    Returns count of deleted directories.
    """
    if not intermediates_dir.exists():
        return 0

    cutoff = datetime.now() - timedelta(hours=max_age_hours)
    deleted = 0

    for entry in intermediates_dir.iterdir():
        if not entry.is_dir():
            continue
        meta_path = entry / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(meta["created_at"])
            if created < cutoff:
                shutil.rmtree(entry)
                logger.info("Cleaned up stale intermediate: %s", entry.name)
                deleted += 1
        except (json.JSONDecodeError, KeyError, ValueError):
            logger.warning("Skipping corrupt intermediate: %s", entry.name)

    return deleted
```

- [ ] **Step 12: Run all intermediates tests**

Run: `pytest tests/test_intermediates.py -v`
Expected: All PASS

- [ ] **Step 13: Commit**

```bash
git add src/pipeline/intermediates.py tests/test_intermediates.py
git commit -m "feat: add intermediate storage module for caption re-editing"
```

---

### Task 2: Wire Intermediate Saving into Stage1Pipeline

**Files:**
- Modify: `src/pipeline/stage1.py:44-50` (RenderResult), `src/pipeline/stage1.py:247-268` (render method)
- Modify: `tests/test_stage1.py`

- [ ] **Step 1: Write failing test for `intermediate_id` on RenderResult**

Add to `tests/test_stage1.py`:

```python
class TestRenderResultIntermediateId:
    def test_intermediate_id_default_none(self) -> None:
        result = RenderResult(
            output_path=Path("out.mp4"),
            duration=10.5,
            voiceover_cost=0.03,
            render_time_seconds=5.2,
        )
        assert result.intermediate_id is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_stage1.py::TestRenderResultIntermediateId -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument 'intermediate_id'` or similar

- [ ] **Step 3: Add `intermediate_id` to RenderResult**

In `src/pipeline/stage1.py`, modify the `RenderResult` dataclass (line 44-50):

```python
@dataclass
class RenderResult:
    output_path: Path
    duration: float
    voiceover_cost: float
    render_time_seconds: float
    intermediate_id: str | None = None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_stage1.py::TestRenderResultIntermediateId -v`
Expected: PASS

- [ ] **Step 5: Write failing test for intermediate saving during render**

Add to `tests/test_stage1.py`:

```python
@requires_ffmpeg
class TestRenderSavesIntermediate:
    def test_render_saves_intermediate(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1],
            output_path=output,
        )
        result = pipeline.render(brief)

        assert result.intermediate_id is not None
        inter_dir = tmp_path / "output" / ".intermediates" / result.intermediate_id
        assert inter_dir.exists()
        assert (inter_dir / "pre_caption.mp4").exists()
        assert (inter_dir / "metadata.json").exists()
```

- [ ] **Step 6: Run test to verify it fails**

Run: `pytest tests/test_stage1.py::TestRenderSavesIntermediate -v`
Expected: FAIL (intermediate_id is None, no intermediates dir)

- [ ] **Step 7: Wire intermediate saving into `render()`**

In `src/pipeline/stage1.py`, add import at top:

```python
from src.pipeline.intermediates import save_intermediate
```

Then modify the `render()` method. After the `burn_subtitles` step (around line 249-251), before the `_probe_duration` call, add intermediate saving. Replace the section from `self._run_step("burn_subtitles"...)` through the `return RenderResult(...)`:

```python
            self._run_step("burn_subtitles", lambda: self.composer.burn_subtitles(
                tmp_mixed, tmp_ass, brief.output_path,
            ))

            # Save intermediate for caption re-editing
            intermediate_id = save_intermediate(
                pre_caption_video=tmp_mixed,
                word_timestamps=vo_result.word_timestamps,
                caption_style=brief.caption_style,
                output_path=brief.output_path,
                intermediates_dir=out_dir / ".intermediates",
            )

            duration = _probe_duration(brief.output_path)
            cost = self.voiceover.estimate_cost(brief.script_text)
            elapsed = time.monotonic() - start_time
            logger.info("total: %.1fs", elapsed)

            return RenderResult(
                output_path=brief.output_path,
                duration=duration,
                voiceover_cost=cost,
                render_time_seconds=elapsed,
                intermediate_id=intermediate_id,
            )
```

- [ ] **Step 8: Run test to verify it passes**

Run: `pytest tests/test_stage1.py::TestRenderSavesIntermediate -v`
Expected: PASS

- [ ] **Step 9: Run full stage1 test suite to check nothing broke**

Run: `pytest tests/test_stage1.py -v`
Expected: All PASS

- [ ] **Step 10: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat: save intermediates during render for caption re-editing"
```

---

### Task 3: Reburn Captions Method

**Files:**
- Modify: `src/pipeline/stage1.py`
- Modify: `tests/test_stage1.py`

- [ ] **Step 1: Write failing test for `reburn_captions()`**

Add to `tests/test_stage1.py`:

```python
@requires_ffmpeg
class TestReburnCaptions:
    def test_reburn_produces_output(self, tmp_path: Path) -> None:
        """Full integration: render, then reburn with different style."""
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1],
            output_path=output,
        )
        result = pipeline.render(brief)
        original_size = output.stat().st_size

        # Reburn with a different style
        new_output = pipeline.reburn_captions(
            intermediate_id=result.intermediate_id,
            caption_style=CaptionStyle.YELLOW_HIGHLIGHT,
            output_path=output,
            intermediates_dir=tmp_path / "output" / ".intermediates",
        )

        assert new_output == output
        assert output.exists()
        assert output.stat().st_size > 0

    def test_reburn_missing_intermediate_raises(self, tmp_path: Path) -> None:
        pipeline = Stage1Pipeline(voiceover=MagicMock(spec=VoiceoverGenerator))
        with pytest.raises(FileNotFoundError):
            pipeline.reburn_captions(
                intermediate_id="nonexistent",
                caption_style=CaptionStyle(),
                output_path=tmp_path / "out.mp4",
                intermediates_dir=tmp_path / ".intermediates",
            )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage1.py::TestReburnCaptions -v`
Expected: FAIL with `AttributeError: 'Stage1Pipeline' object has no attribute 'reburn_captions'`

- [ ] **Step 3: Implement `reburn_captions()`**

Add to `Stage1Pipeline` class in `src/pipeline/stage1.py`, add import at top:

```python
from src.pipeline.intermediates import save_intermediate, load_intermediate
```

Add method to `Stage1Pipeline`:

```python
    def reburn_captions(
        self,
        intermediate_id: str,
        caption_style: CaptionStyle,
        output_path: Path,
        intermediates_dir: Path = Path("output/.intermediates"),
    ) -> Path:
        """Re-burn captions on a previously rendered video with a new style.

        Loads the pre-caption video and word timestamps from the intermediate
        storage, generates a new ASS file, and burns it onto the video.
        Skips composition, TTS, and audio mixing entirely.
        """
        data = load_intermediate(intermediate_id, intermediates_dir)
        pre_caption_video = data["pre_caption_video"]
        word_timestamps = data["word_timestamps"]

        # Generate new ASS content
        ass_content = self.captions.generate(word_timestamps, style=caption_style)
        tmp_ass = output_path.parent / "_tmp_reburn_captions.ass"

        try:
            self.captions.save(ass_content, tmp_ass)
            self.composer.burn_subtitles(pre_caption_video, tmp_ass, output_path)
        finally:
            if tmp_ass.exists():
                tmp_ass.unlink()

        logger.info("Re-burned captions with new style -> %s", output_path)
        return output_path
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage1.py::TestReburnCaptions -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat: add reburn_captions() method to Stage1Pipeline"
```

---

### Task 4: PipelineRunner Wrapper + App Startup Cleanup

**Files:**
- Modify: `src/ui/pipeline_runner.py:37,240-242`
- Modify: `src/ui/app.py:30-33`

- [ ] **Step 1: Add `reburn_captions()` to PipelineRunner**

In `src/ui/pipeline_runner.py`, add import at top alongside existing imports:

```python
from src.pipeline.intermediates import delete_intermediate, cleanup_stale_intermediates
```

Add method to `PipelineRunner` class (after `prepare_and_render`, around line 246):

```python
    def reburn_captions(
        self,
        intermediate_id: str,
        caption_style: CaptionStyle,
        output_path: Path,
    ) -> Path:
        """Re-burn captions on a previously rendered video with a new style."""
        intermediates_dir = output_path.parent / ".intermediates"
        return self.stage1.reburn_captions(
            intermediate_id=intermediate_id,
            caption_style=caption_style,
            output_path=output_path,
            intermediates_dir=intermediates_dir,
        )

    def delete_intermediate(self, intermediate_id: str, output_dir: Path = Path("output")) -> None:
        """Delete an intermediate directory."""
        delete_intermediate(intermediate_id, output_dir / ".intermediates")
```

- [ ] **Step 2: Add cleanup call at app startup**

In `src/ui/app.py`, add import at top:

```python
from src.pipeline.intermediates import cleanup_stale_intermediates
```

In the `main()` function, add cleanup call right after the runner is stored in session state (after line 68):

```python
    # Store runner in session state for pages to access
    if st.session_state.get("pipeline_runner") is None:
        st.session_state["pipeline_runner"] = get_runner()
        # Clean up stale intermediates on first load
        cleanup_stale_intermediates()
```

- [ ] **Step 3: Run existing tests to check nothing broke**

Run: `pytest tests/test_stage1.py tests/test_intermediates.py -v`
Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add src/ui/pipeline_runner.py src/ui/app.py
git commit -m "feat: add reburn_captions wrapper and startup cleanup"
```

---

### Task 5: Extract Caption Form Widget Into Shared Helper

**Files:**
- Modify: `src/ui/views/generate.py:447-549` (Step 1 caption form)

- [ ] **Step 1: Extract caption form into a reusable function**

In `src/ui/views/generate.py`, add a new function before `_render_step1()`. This function renders the caption customization widgets and returns the built `CaptionStyle`. It accepts a `prefix` parameter so widget keys don't collide between Step 1 and Step 4.

Add after the `_form_val` / `_seg_form_val` helpers (around line 121):

```python
def _render_caption_form(
    preset_key: str = "bold_white",
    defaults: dict | None = None,
    key_prefix: str = "",
) -> None:
    """Render caption customization widgets.

    Args:
        preset_key: Caption preset to use as baseline.
        defaults: Override dict of saved form values (same keys as _form caption fields).
        key_prefix: Prefix for widget keys to avoid collisions (e.g. "reedit_").
    """
    _preset = CAPTION_PRESETS.get(preset_key, CaptionStyle.BOLD_WHITE)

    def _val(key: str, default):
        if defaults is not None:
            return defaults.get(key, default)
        return _form_val(key, default)

    _font_names = list(CAPTION_FONTS.keys())
    _saved_font = _val("caption_font_name", _preset.font_name)
    _font_idx = _font_names.index(_saved_font) if _saved_font in _font_names else 0
    st.selectbox(
        "Font", _font_names, index=_font_idx,
        key=f"{key_prefix}caption_font_name",
    )

    st.slider(
        "Font size", 24, 100,
        value=int(_val("caption_font_size", _preset.font_size)),
        step=2,
        key=f"{key_prefix}caption_font_size",
    )

    _saved_pos = _val("caption_position", _preset.position)
    _pos_display = _POSITION_REVERSE.get(_saved_pos, "Center")
    st.select_slider(
        "Position",
        options=["Bottom", "Center", "Top"],
        value=_pos_display,
        key=f"{key_prefix}caption_position_display",
    )

    st.color_picker(
        "Text color",
        value=ass_to_rgb_hex(_val("caption_text_color", _preset.primary_color)),
        key=f"{key_prefix}caption_text_color_picker",
    )

    st.color_picker(
        "Outline color",
        value=ass_to_rgb_hex(_val("caption_outline_color", _preset.outline_color)),
        key=f"{key_prefix}caption_outline_color_picker",
    )

    st.slider(
        "Outline width", 0, 6,
        value=int(_val("caption_outline_width", _preset.outline_width)),
        key=f"{key_prefix}caption_outline_width",
    )

    _saved_anim = _val("caption_animation", _preset.animation)
    _anim_display = "Word highlight" if _saved_anim == "word" else "None"
    _anim_options = ["Word highlight", "None"]
    _cap_animation = st.radio(
        "Animation", _anim_options,
        index=_anim_options.index(_anim_display),
        horizontal=True,
        key=f"{key_prefix}caption_animation_radio",
    )

    if _cap_animation == "Word highlight":
        _default_hl = _preset.highlight_color or _preset.primary_color
        st.color_picker(
            "Highlight color",
            value=ass_to_rgb_hex(_val("caption_highlight_color", _default_hl)),
            key=f"{key_prefix}caption_highlight_color_picker",
        )

    _cap_use_box = st.checkbox(
        "Background box",
        value=bool(_val("caption_use_box", _preset.border_style == 3)),
        key=f"{key_prefix}caption_use_box",
    )
    if _cap_use_box:
        st.color_picker(
            "Box color",
            value=ass_to_rgb_hex(_val("caption_back_color", _preset.back_color)),
            key=f"{key_prefix}caption_back_color_picker",
        )


def _build_caption_style_from_widgets(
    preset_key: str = "bold_white",
    key_prefix: str = "",
) -> CaptionStyle:
    """Build a CaptionStyle from current widget values.

    Reads widget state using the given key_prefix to match the widgets
    rendered by _render_caption_form().
    """
    _preset = CAPTION_PRESETS.get(preset_key, CaptionStyle.BOLD_WHITE)
    p = key_prefix

    font_name = st.session_state.get(f"{p}caption_font_name", _preset.font_name)
    font_size = st.session_state.get(f"{p}caption_font_size", _preset.font_size)
    position = _POSITION_MAP.get(
        st.session_state.get(f"{p}caption_position_display", "Center"), "center"
    )
    text_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_text_color_picker", "#FFFFFF")
    ) if st.session_state.get(f"{p}caption_text_color_picker") else _preset.primary_color
    outline_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_outline_color_picker", "#000000")
    ) if st.session_state.get(f"{p}caption_outline_color_picker") else _preset.outline_color
    outline_width = st.session_state.get(f"{p}caption_outline_width", _preset.outline_width)
    animation = "word" if st.session_state.get(f"{p}caption_animation_radio") == "Word highlight" else "none"
    highlight_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_highlight_color_picker", "#FFFF00")
    ) if st.session_state.get(f"{p}caption_highlight_color_picker") else None
    use_box = st.session_state.get(f"{p}caption_use_box", False)
    back_color = rgb_hex_to_ass(
        st.session_state.get(f"{p}caption_back_color_picker", "#000000")
    ) if (use_box and st.session_state.get(f"{p}caption_back_color_picker")) else (
        "&H00000000" if not use_box else _preset.back_color
    )

    return CaptionStyle(
        font_name=font_name,
        font_size=font_size,
        primary_color=text_color,
        highlight_color=highlight_color,
        outline_color=outline_color,
        back_color=back_color,
        outline_width=outline_width,
        border_style=3 if use_box else 1,
        shadow_depth=_preset.shadow_depth,
        bold=_preset.bold,
        position=position,
        margin_v=_preset.margin_v,
        margin_l=_preset.margin_l,
        margin_r=_preset.margin_r,
        animation=animation,
    )
```

- [ ] **Step 2: Replace Step 1 caption form with the shared helper**

In `_render_step1()`, replace the caption customization block (lines 447-549, from `# Caption customization` through the preview `st.markdown`) with:

```python
    # Caption customization
    st.markdown("---")
    st.subheader("Caption Customization")

    _preset_key = st.session_state.get("caption_style", "bold_white")
    _preset = CAPTION_PRESETS.get(_preset_key, CaptionStyle.BOLD_WHITE)

    with st.expander("Customize captions"):
        _render_caption_form(preset_key=_preset_key)

    # Caption preview — reads live widget values from session state
    _pv_color = st.session_state.get("caption_text_color_picker") or ass_to_rgb_hex(_preset.primary_color)
    _pv_font = st.session_state.get("caption_font_name") or _preset.font_name
    _pv_size = st.session_state.get("caption_font_size") or _preset.font_size
    _pv_outline = st.session_state.get("caption_outline_color_picker") or ass_to_rgb_hex(_preset.outline_color)
    _pv_outline_w = st.session_state.get("caption_outline_width")
    _pv_outline_w = _pv_outline_w if _pv_outline_w is not None else _preset.outline_width
    _pv_display_size = max(16, min(40, _pv_size // 2))
    _pv_bold = "bold" if _preset.bold == -1 else "normal"
    _pv_shadow = f"-1px -1px 0 {_pv_outline}, 1px -1px 0 {_pv_outline}, -1px 1px 0 {_pv_outline}, 1px 1px 0 {_pv_outline}" if _pv_outline_w > 0 else "none"
    _pv_use_box = st.session_state.get("caption_use_box", _preset.border_style == 3)
    _pv_bg = st.session_state.get("caption_back_color_picker", "#000000") if _pv_use_box else "transparent"
    _pv_bg_style = f"background:{_pv_bg}; padding:4px 12px; border-radius:4px; display:inline-block;" if _pv_use_box else ""
    st.markdown(
        f'<div style="text-align:center; padding:16px 20px; '
        f'background:#1a1a2e; border-radius:8px; margin:8px 0;">'
        f'<div style="{_pv_bg_style}">'
        f'<span style="color:{_pv_color}; font-size:{_pv_display_size}px; '
        f'font-family:\'{_pv_font}\', sans-serif; font-weight:{_pv_bold}; '
        f'text-shadow:{_pv_shadow}; letter-spacing:0.5px;">'
        f'This is how your captions look</span></div></div>',
        unsafe_allow_html=True,
    )
```

Note: Step 1 form uses empty `key_prefix=""` so existing form persistence (`_save_step1_form`) continues to work without changes.

- [ ] **Step 3: Verify the app still works by running existing tests**

Run: `pytest tests/ -v --ignore=tests/test_e2e.py -x`
Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "refactor: extract caption form widgets into shared helper"
```

---

### Task 6: Add "Edit Captions" Flow in Step 4

**Files:**
- Modify: `src/ui/views/generate.py` (Step 4 section, lines 1073-1155)
- Modify: `src/ui/state.py:7-27` (add `intermediate_id` to state)

- [ ] **Step 1: Add `intermediate_id` to session state defaults**

In `src/ui/state.py`, add to `_DEFAULTS`:

```python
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
}
```

Add `"intermediate_id"` to the clear lists in `_CLEAR_FROM_STEP`:

```python
_CLEAR_FROM_STEP: dict[int, list[str]] = {
    1: ["creative_brief", "processed_brief", "edited_segments",
        "selection_result", "render_result", "download_video_bytes",
        "generated_video_id", "intermediate_id"],
    2: ["selection_result", "render_result", "download_video_bytes",
        "generated_video_id", "intermediate_id"],
    3: ["render_result", "download_video_bytes", "generated_video_id",
        "intermediate_id"],
}
```

- [ ] **Step 2: Store `intermediate_id` after render in generate.py**

In `_render_step3()`, find where `render_result` is stored in session state (around lines 1044-1058 in the render button handler). After `st.session_state["render_result"] = result`, add:

```python
                st.session_state["intermediate_id"] = result.intermediate_id
```

- [ ] **Step 3: Add "Edit Captions" UI in `_render_step4()`**

In `_render_step4()`, after the Approve/Reject/Start New columns (before the closing of the function), add the caption re-edit section. Replace the entire `_render_step4()` function:

```python
def _render_step4() -> None:
    result = st.session_state.get("render_result")
    if not result:
        st.warning("No render result. Go back to Step 3 and render first.")
        return

    st.header("Step 4: Results")

    selection = st.session_state["selection_result"]

    # Video player
    if result.output_path.exists():
        st.video(str(result.output_path))
    else:
        st.error(f"Output file not found: {result.output_path}")

    # Segment breakdown
    st.subheader("Segment Breakdown")
    breakdown_rows = []
    for sa in selection.segment_assets:
        breakdown_rows.append({
            "Type": sa.segment.segment_type.upper(),
            "Duration": f"{sa.total_duration:.1f}s",
            "Clips": len(sa.assets),
            "Avg Content": f"{sa.avg_content_score:.2f}",
            "Avg Style": f"{sa.avg_style_score:.2f}",
        })
    st.table(breakdown_rows)
    st.caption(
        "**Avg Content** — average relevance of clips to the script. "
        "**Avg Style** — average visual consistency with the style anchor. "
        "Tech scores from 0 to 1; higher is better."
    )

    # Download — cache the video bytes so they aren't re-read on every rerun
    if result.output_path.exists():
        if not st.session_state.get("download_video_bytes"):
            st.session_state["download_video_bytes"] = result.output_path.read_bytes()
        st.download_button(
            "Download Video",
            data=st.session_state["download_video_bytes"],
            file_name=result.output_path.name,
            mime="video/mp4",
        )

    runner = st.session_state["pipeline_runner"]

    # Approve / Reject / Edit Captions / Start New
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("Approve"):
            logger.info("Ad APPROVED: %s", result.output_path)
            st.session_state["_video_approved"] = True
            # Clean up intermediate on approve
            inter_id = st.session_state.get("intermediate_id")
            if inter_id:
                runner.delete_intermediate(inter_id, result.output_path.parent)
                st.session_state["intermediate_id"] = None
            st.success(f"Ad approved! Saved at `{result.output_path}`")
            gv_id = st.session_state.get("generated_video_id")
            if gv_id:
                try:
                    runner.database.update_generated_video_status(gv_id, "approved")
                except Exception:
                    logger.exception("Failed to update tracking status")
    with col2:
        if st.button("Reject"):
            logger.info("Ad REJECTED: %s", result.output_path)
            gv_id = st.session_state.get("generated_video_id")
            if gv_id:
                try:
                    runner.database.update_generated_video_status(gv_id, "rejected")
                except Exception:
                    logger.exception("Failed to update tracking status")
            # Clean up intermediate on reject
            inter_id = st.session_state.get("intermediate_id")
            if inter_id:
                runner.delete_intermediate(inter_id, result.output_path.parent)
                st.session_state["intermediate_id"] = None
            _cleanup_render()
            st.session_state["render_result"] = None
            st.session_state["download_video_bytes"] = None
            st.warning("Ad rejected and video deleted.")
            st.session_state["wizard_step"] = 3
            st.rerun()
    with col3:
        _has_intermediate = st.session_state.get("intermediate_id") is not None
        if st.button("Edit Captions", disabled=not _has_intermediate):
            st.session_state["_editing_captions"] = True
            st.rerun()
    with col4:
        if st.button("Start New"):
            # Clean up intermediate on start new
            inter_id = st.session_state.get("intermediate_id")
            if inter_id:
                runner.delete_intermediate(inter_id, result.output_path.parent)
            _cleanup_render()
            reset_to_step(st.session_state, 1)
            st.session_state["_form"] = None
            st.session_state["_form_segments"] = None
            st.session_state["_editing_captions"] = False
            st.rerun()

    # Caption re-edit section
    if st.session_state.get("_editing_captions"):
        st.markdown("---")
        st.subheader("Edit Caption Style")

        _preset_key = st.session_state.get("caption_style", "bold_white")

        with st.expander("Caption settings", expanded=True):
            _render_caption_form(preset_key=_preset_key, key_prefix="reedit_")

        if st.button("Apply New Captions"):
            new_style = _build_caption_style_from_widgets(
                preset_key=_preset_key, key_prefix="reedit_",
            )
            inter_id = st.session_state["intermediate_id"]

            with st.spinner("Re-burning captions..."):
                try:
                    runner.reburn_captions(
                        intermediate_id=inter_id,
                        caption_style=new_style,
                        output_path=result.output_path,
                    )
                    # Clear cached video bytes so player refreshes
                    st.session_state["download_video_bytes"] = None
                    st.session_state["_editing_captions"] = False
                    st.success("Captions updated!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Caption re-burn failed: {e}")
                    logger.exception("Caption re-burn failed")
```

- [ ] **Step 4: Run existing tests to verify nothing broke**

Run: `pytest tests/ -v --ignore=tests/test_e2e.py -x`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/ui/views/generate.py src/ui/state.py
git commit -m "feat: add Edit Captions button in Step 4 for caption re-editing"
```

---

### Task 7: Final Verification

**Files:** None (verification only)

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -v --ignore=tests/test_e2e.py`
Expected: All PASS

- [ ] **Step 2: Verify intermediate cleanup integration**

Run: `pytest tests/test_intermediates.py tests/test_stage1.py -v`
Expected: All PASS

- [ ] **Step 3: Check for import errors**

Run: `python -c "from src.pipeline.intermediates import save_intermediate, load_intermediate, delete_intermediate, cleanup_stale_intermediates; print('OK')"`
Expected: `OK`

Run: `python -c "from src.pipeline.stage1 import Stage1Pipeline; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit any remaining changes**

If any fixes were needed, commit them now.
