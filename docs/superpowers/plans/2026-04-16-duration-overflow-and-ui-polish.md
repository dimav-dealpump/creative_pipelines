# Duration Overflow Fix & UI Polish — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix freeze-frame padding when VO overshoots target duration, and add three UI improvements (aligned-mode toggle, progress updates, music re-edit).

**Architecture:** After TTS, recompute per-segment video budgets from actual VO durations so asset selection pulls enough clips. Extend the intermediate system to store pre-audio video + voiceover audio, enabling music re-mux without full re-render. Move the quality-tier toggle to Step 1's main area, and add a progress callback to the aligned runner.

**Tech Stack:** Python, Streamlit, ffmpeg, pytest

---

## File Map

| Action | File | Responsibility |
|--------|------|---------------|
| Modify | `src/ui/pipeline_runner.py:877-920` | Clip budget allocation uses real VO duration |
| Modify | `src/ui/pipeline_runner.py:473-491` | `run_aligned_selection` accepts progress callback |
| Create | `src/ui/pipeline_runner.py` (new method) | `remux_music()` method for music re-edit |
| Modify | `src/pipeline/stage1.py:219-260` | Save pre-audio video + VO audio in intermediate |
| Create | `src/pipeline/stage1.py` (new method) | `remux_music()` on Stage1Pipeline |
| Modify | `src/pipeline/intermediates.py:32-60` | Save/load pre_audio_video + voiceover_audio |
| Modify | `src/ui/views/generate.py:437-443` | Insert quality-tier toggle at top of Step 1 |
| Modify | `src/ui/views/generate.py:861-876` | Replace spinner with st.status + progress callback |
| Modify | `src/ui/views/generate.py:1238-1325` | Add "Edit Music" button + form + handler |
| Modify | `src/ui/app.py:131-151` | Remove sidebar quality-tier selector |
| Create | `tests/test_duration_budget.py` | Unit tests for VO-driven budget reallocation |
| Create | `tests/ui/test_progress_callback.py` | Unit test for progress callback firing |
| Create | `tests/test_remux_music.py` | Unit test for music re-mux intermediate flow |

---

### Task 1: Duration-Aware Video Budget — Test

**Files:**
- Create: `tests/test_duration_budget.py`

- [ ] **Step 1: Write the failing tests**

```python
"""Tests for VO-driven per-segment budget reallocation."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.ui.pipeline_runner import recompute_segment_budgets


class TestRecomputeSegmentBudgets:
    def _make_segment(self, target_duration: float) -> MagicMock:
        seg = MagicMock()
        seg.target_duration = target_duration
        return seg

    def test_vo_exceeds_target_updates_budgets(self):
        """When VO is longer than target, segment budgets become VO durations."""
        segments = [self._make_segment(10.0), self._make_segment(10.0), self._make_segment(10.0)]
        vo_durations = [14.0, 15.0, 13.0]  # total 42s vs 30s target

        warnings = recompute_segment_budgets(segments, vo_durations)

        assert segments[0].target_duration == 14.0
        assert segments[1].target_duration == 15.0
        assert segments[2].target_duration == 13.0
        assert warnings == []

    def test_vo_matches_target_no_change(self):
        """When VO matches target, durations stay as-is."""
        segments = [self._make_segment(15.0), self._make_segment(15.0)]
        vo_durations = [15.0, 15.0]

        warnings = recompute_segment_budgets(segments, vo_durations)

        assert segments[0].target_duration == 15.0
        assert segments[1].target_duration == 15.0
        assert warnings == []

    def test_vo_shorter_than_target_uses_vo(self):
        """When VO is shorter, segment budgets still use VO durations (real audio length)."""
        segments = [self._make_segment(15.0), self._make_segment(15.0)]
        vo_durations = [12.0, 11.0]

        warnings = recompute_segment_budgets(segments, vo_durations)

        assert segments[0].target_duration == 12.0
        assert segments[1].target_duration == 11.0

    def test_mismatched_lengths_raises(self):
        """Segments and VO durations must have same length."""
        segments = [self._make_segment(10.0)]
        vo_durations = [10.0, 10.0]

        with pytest.raises(ValueError, match="length mismatch"):
            recompute_segment_budgets(segments, vo_durations)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `poetry run pytest tests/test_duration_budget.py -v`
Expected: FAIL with `ImportError: cannot import name 'recompute_segment_budgets'`

---

### Task 2: Duration-Aware Video Budget — Implement

**Files:**
- Modify: `src/ui/pipeline_runner.py` (add function + integrate)

- [ ] **Step 3: Implement `recompute_segment_budgets`**

Add this function near the top of `src/ui/pipeline_runner.py` (after imports, before the class):

```python
def recompute_segment_budgets(
    segments: list[ScriptSegment],
    vo_durations: list[float],
) -> list[dict]:
    """Set each segment's target_duration to its actual VO duration.

    Returns a list of warning dicts for segments where VO > original target
    (informational, not blocking).
    """
    if len(segments) != len(vo_durations):
        raise ValueError(
            f"Segment/VO length mismatch: {len(segments)} segments vs {len(vo_durations)} VO durations"
        )
    warnings: list[dict] = []
    for seg, vo_dur in zip(segments, vo_durations):
        old = seg.target_duration
        seg.target_duration = vo_dur
        if vo_dur > old * 1.1:
            warnings.append({
                "segment_type": seg.segment_type,
                "original": old,
                "actual_vo": vo_dur,
                "overshoot": vo_dur - old,
            })
    return warnings
```

- [ ] **Step 4: Run test to verify it passes**

Run: `poetry run pytest tests/test_duration_budget.py -v`
Expected: all 4 tests PASS

- [ ] **Step 5: Wire into the UI generate flow**

In `src/ui/views/generate.py`, the segment duration override already happens at lines 843-848:
```python
for seg, sv in zip(updated_segments, segment_voiceovers):
    seg.target_duration = sv.duration_seconds
```

Replace that block (lines 843-848) with:

```python
from src.ui.pipeline_runner import recompute_segment_budgets
vo_durations = [sv.duration_seconds for sv in segment_voiceovers]
_budget_warnings = recompute_segment_budgets(updated_segments, vo_durations)
if _budget_warnings:
    for w in _budget_warnings:
        logger.info(
            "VO overshoot: segment '%s' target %.1fs -> VO %.1fs (+%.1fs)",
            w["segment_type"], w["original"], w["actual_vo"], w["overshoot"],
        )
st.session_state["_budget_warnings"] = _budget_warnings
```

- [ ] **Step 6: Run full test suite to verify no regressions**

Run: `poetry run pytest tests/ -x -q`
Expected: all tests PASS

- [ ] **Step 7: Commit**

```bash
git add src/ui/pipeline_runner.py src/ui/views/generate.py tests/test_duration_budget.py
git commit -m "feat: recompute segment video budgets from actual VO durations"
```

---

### Task 3: Freeze-Frame Warning in Results Page

**Files:**
- Modify: `src/ui/views/generate.py:1191-1210` (Step 4 rendering)

- [ ] **Step 1: Add warning display to Step 4**

In `src/ui/views/generate.py`, inside `_render_step4()`, right after the video player (`st.video(...)` at ~line 1207), add:

```python
    _budget_warnings = st.session_state.get("_budget_warnings", [])
    if _budget_warnings:
        for w in _budget_warnings:
            st.warning(
                f"Segment **{w['segment_type']}** voiceover ({w['actual_vo']:.1f}s) exceeded "
                f"target ({w['original']:.1f}s) by {w['overshoot']:.1f}s. "
                "Video may have been padded with a frozen frame — consider adding more library material."
            )
```

- [ ] **Step 2: Manually verify in browser**

Run: `poetry run streamlit run src/ui/app.py`
Check: Run a generation — if no overshoot, no warning appears. (Full e2e test of overshoot requires a brief that produces a long VO.)

- [ ] **Step 3: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat: show freeze-frame warning on results page when VO overshoots target"
```

---

### Task 4: Aligned-Mode Progress Callback — Test

**Files:**
- Create: `tests/ui/test_progress_callback.py`

- [ ] **Step 1: Write the failing test**

```python
"""Tests for aligned-mode progress callback."""
from __future__ import annotations

from unittest.mock import MagicMock, patch, call

import pytest


class TestAlignedProgressCallback:
    def test_callback_receives_stage_events(self):
        """Progress callback fires for each aligned-selection stage."""
        from src.ui.pipeline_runner import PipelineRunner

        runner = PipelineRunner.__new__(PipelineRunner)
        runner.tier = "aligned"
        runner.total_shot_planner_cost_usd = 0.0
        runner.total_rewrite_cost_usd = 0.0

        callback = MagicMock()

        mock_shot_plan = MagicMock()
        mock_selection = MagicMock()
        mock_selection.segment_assets = []

        with patch.object(runner, "plan_shots", return_value=mock_shot_plan) as mock_plan, \
             patch.object(runner, "select_assets", return_value=mock_selection):

            runner._attempt_aligned_selection(
                processed=MagicMock(segments=[]),
                voiceover_result=MagicMock(),
                brief=MagicMock(),
                progress_callback=callback,
            )

        callback.assert_any_call("Planning shots", None)
        callback.assert_any_call("Selecting assets", None)
        callback.assert_any_call("Complete", None)
        assert callback.call_count >= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `poetry run pytest tests/ui/test_progress_callback.py -v`
Expected: FAIL — `_attempt_aligned_selection` doesn't accept `progress_callback` yet

---

### Task 5: Aligned-Mode Progress Callback — Implement

**Files:**
- Modify: `src/ui/pipeline_runner.py:370-491`

- [ ] **Step 3: Add `progress_callback` parameter to `_attempt_aligned_selection`**

Change the signature at line 369-374 from:

```python
    def _attempt_aligned_selection(
        self,
        processed: ProcessedBrief,
        voiceover_result: VoiceoverResult,
        brief: CreativeBrief,
    ) -> tuple[SelectionResult, VoiceoverResult, ProcessedBrief, object]:
```

to:

```python
    def _attempt_aligned_selection(
        self,
        processed: ProcessedBrief,
        voiceover_result: VoiceoverResult,
        brief: CreativeBrief,
        progress_callback: Callable[[str, str | None], None] | None = None,
    ) -> tuple[SelectionResult, VoiceoverResult, ProcessedBrief, object]:
```

Add at the top of the method body:

```python
        def _progress(stage: str, detail: str | None = None) -> None:
            if progress_callback is not None:
                progress_callback(stage, detail)
```

Insert `_progress` calls at key points in the while loop:
- Before `self.plan_shots(...)` (line 388): `_progress("Planning shots", None)`
- Before `self.select_assets(...)` (line 390): `_progress("Selecting assets", None)`
- On ZeroClipsError rewrite (line 414): `_progress("Rewriting segment", f"Segment {e.segment_id}")`
- After the while loop breaks (line 463): `_progress("Complete", None)`

Also add the `Callable` import at the top of the file:

```python
from collections.abc import Callable
```

- [ ] **Step 4: Wire callback through `run_aligned_selection`**

Change `run_aligned_selection` signature (line 473-478) to accept and pass through the callback:

```python
    def run_aligned_selection(
        self,
        processed: ProcessedBrief,
        voiceover_result: VoiceoverResult,
        brief: CreativeBrief,
        progress_callback: Callable[[str, str | None], None] | None = None,
    ) -> tuple[SelectionResult, VoiceoverResult, ProcessedBrief, object]:
```

At line 489, pass it through:

```python
            return self._attempt_aligned_selection(
                processed, voiceover_result, brief,
                progress_callback=progress_callback,
            )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `poetry run pytest tests/ui/test_progress_callback.py -v`
Expected: PASS

- [ ] **Step 6: Wire into UI — replace spinner with st.status**

In `src/ui/views/generate.py`, replace the spinner block at lines 861-864:

```python
                with st.spinner("Selecting assets..."):
                    selection, vo_result, processed, _shot_plan = runner.run_aligned_selection(
                        processed_for_selection, vo_result, brief,
                    )
```

with:

```python
                with st.status("Running aligned selection...", expanded=True) as status:
                    def _on_progress(stage: str, detail: str | None = None) -> None:
                        label = f"{stage}: {detail}" if detail else stage
                        status.update(label=label)
                        st.write(label)

                    selection, vo_result, processed, _shot_plan = runner.run_aligned_selection(
                        processed_for_selection, vo_result, brief,
                        progress_callback=_on_progress,
                    )
                    status.update(label="Selection complete!", state="complete")
```

For the FAST path (which also goes through `run_aligned_selection` at the same call site), the callback still works — `run_aligned_selection` for non-ALIGNED tiers just calls `select_assets` directly and the callback is unused (which is fine — it's optional).

- [ ] **Step 7: Run full test suite**

Run: `poetry run pytest tests/ -x -q`
Expected: all PASS

- [ ] **Step 8: Commit**

```bash
git add src/ui/pipeline_runner.py src/ui/views/generate.py tests/ui/test_progress_callback.py
git commit -m "feat: add progress callback to aligned-mode selection with st.status UI"
```

---

### Task 6: Move Aligned-Mode Toggle to Step 1

**Files:**
- Modify: `src/ui/app.py:131-151`
- Modify: `src/ui/views/generate.py:437-443`

- [ ] **Step 1: Add toggle to top of Step 1**

In `src/ui/views/generate.py`, at the top of `_render_step1()` (line 438), after `st.header("Step 1: Creative Brief")` and before the `modes = [...]` line, insert:

```python
    from src.config import PipelineTier

    _TIER_OPTIONS: dict[str, str] = {
        "Fast (default)": PipelineTier.FAST.value,
        "Aligned (higher quality, slower)": PipelineTier.ALIGNED.value,
    }
    _tier_label = st.radio(
        "Quality Tier",
        list(_TIER_OPTIONS.keys()),
        index=0,
        key="pipeline_tier_label",
        horizontal=True,
        help="Aligned mode adds ~60-90s per ad via shot planning and vision-based clip reranking.",
    )
    selected_tier = _TIER_OPTIONS[_tier_label]
    st.session_state["pipeline_tier"] = selected_tier

    if selected_tier == PipelineTier.ALIGNED.value:
        st.info(
            "Aligned mode makes ~5-15 Gemini vision calls per ad. "
            "Estimated cost: **$0.02-0.05 per ad**."
        )

    st.markdown("---")
```

- [ ] **Step 2: Remove sidebar quality-tier selector**

In `src/ui/app.py`, delete lines 131-151 (the entire `# --- Quality Tier selector ---` block through `# --- end Quality Tier ---`).

- [ ] **Step 3: Add PipelineTier import to generate.py if not already present**

Check if `PipelineTier` is already imported in `generate.py`. If not, add to the imports from `src.ui.pipeline_runner`:

```python
from src.config import PipelineTier
```

(The import inside the function body from Step 1 is fine too — keeps it localized.)

- [ ] **Step 4: Test in browser**

Run: `poetry run streamlit run src/ui/app.py`
Verify: Quality Tier radio appears at top of Step 1 (above brief mode), horizontal layout. Sidebar no longer has the Quality Tier section. Selecting "Aligned" shows the info box. The selection persists when navigating between steps.

- [ ] **Step 5: Run test suite**

Run: `poetry run pytest tests/ -x -q`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add src/ui/app.py src/ui/views/generate.py
git commit -m "feat: move quality-tier toggle from sidebar to main Step 1 area"
```

---

### Task 7: Music Re-Edit — Extend Intermediates

**Files:**
- Modify: `src/pipeline/intermediates.py:32-60`
- Modify: `src/pipeline/stage1.py:219-260`

- [ ] **Step 1: Extend `save_intermediate` to store pre-audio video + voiceover**

In `src/pipeline/intermediates.py`, change `save_intermediate` signature to accept two new optional paths:

```python
def save_intermediate(
    pre_caption_video: Path,
    word_timestamps: list[WordTimestamp],
    caption_style: CaptionStyle,
    output_path: Path,
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
    pre_audio_video: Path | None = None,
    voiceover_audio: Path | None = None,
) -> str:
```

Inside the function body, after the `shutil.copy2(pre_caption_video, ...)` line (line 47), add:

```python
    if pre_audio_video is not None and pre_audio_video.exists():
        shutil.copy2(pre_audio_video, inter_dir / "pre_audio.mp4")
    if voiceover_audio is not None and voiceover_audio.exists():
        shutil.copy2(voiceover_audio, inter_dir / "voiceover.mp3")
```

- [ ] **Step 2: Extend `load_intermediate` to return the new files**

In the return dict of `load_intermediate` (line 84-89), add:

```python
        "pre_audio_video": inter_dir / "pre_audio.mp4" if (inter_dir / "pre_audio.mp4").exists() else None,
        "voiceover_audio": inter_dir / "voiceover.mp3" if (inter_dir / "voiceover.mp3").exists() else None,
```

- [ ] **Step 3: Pass pre-audio video + VO to `save_intermediate` in `stage1.py`**

In `src/pipeline/stage1.py`, the intermediate save happens at lines 253-259. The variable `video_for_mix` holds the pre-audio video (composed video, possibly with transition audio), and `vo_result.audio_path` holds the voiceover.

Change the `save_intermediate` call (lines 254-259) from:

```python
                intermediate_id = save_intermediate(
                    pre_caption_video=tmp_mixed,
                    word_timestamps=vo_result.word_timestamps,
                    caption_style=brief.caption_style,
                    output_path=brief.output_path,
                    intermediates_dir=out_dir / ".intermediates",
                )
```

to:

```python
                intermediate_id = save_intermediate(
                    pre_caption_video=tmp_mixed,
                    word_timestamps=vo_result.word_timestamps,
                    caption_style=brief.caption_style,
                    output_path=brief.output_path,
                    intermediates_dir=out_dir / ".intermediates",
                    pre_audio_video=video_for_mix,
                    voiceover_audio=vo_result.audio_path,
                )
```

- [ ] **Step 4: Run existing tests**

Run: `poetry run pytest tests/ -x -q`
Expected: all PASS (backward-compatible — new params are optional)

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/intermediates.py src/pipeline/stage1.py
git commit -m "feat: extend intermediate storage with pre-audio video and voiceover audio"
```

---

### Task 8: Music Re-Edit — Backend Methods

**Files:**
- Modify: `src/pipeline/stage1.py` (add `remux_music` method)
- Modify: `src/ui/pipeline_runner.py` (add `remux_music` method)
- Create: `tests/test_remux_music.py`

- [ ] **Step 1: Write the failing test**

```python
"""Tests for music re-mux via intermediate system."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestRemuxMusic:
    def test_remux_calls_music_mixer_and_composer(self):
        """remux_music loads intermediate, mixes new music, burns captions."""
        from src.pipeline.stage1 import Stage1Pipeline

        stage1 = Stage1Pipeline.__new__(Stage1Pipeline)
        stage1.music_mixer = MagicMock()
        stage1.composer = MagicMock()
        stage1.captions = MagicMock()

        mock_intermediate = {
            "pre_audio_video": Path("/tmp/pre_audio.mp4"),
            "voiceover_audio": Path("/tmp/voiceover.mp3"),
            "word_timestamps": [MagicMock(word="hello", start_ms=0, end_ms=500)],
        }

        with patch("src.pipeline.stage1.load_intermediate", return_value=mock_intermediate):
            stage1.remux_music(
                intermediate_id="test123",
                music_path=Path("/tmp/music.mp3"),
                music_volume=0.3,
                music_duck=True,
                music_loop=True,
                music_fade_in=2.0,
                music_fade_out=2.0,
                music_trim_start=0.0,
                music_trim_end=None,
                caption_style=MagicMock(),
                output_path=Path("/tmp/output.mp4"),
            )

        stage1.music_mixer.mix_music_with_voiceover.assert_called_once()
        stage1.composer.mix_audio.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `poetry run pytest tests/test_remux_music.py -v`
Expected: FAIL — `Stage1Pipeline` has no `remux_music` method

- [ ] **Step 3: Implement `remux_music` on Stage1Pipeline**

In `src/pipeline/stage1.py`, after the `reburn_captions` method (~line 325), add:

```python
    def remux_music(
        self,
        intermediate_id: str,
        music_path: Path | None,
        music_volume: float,
        music_duck: bool,
        music_loop: bool,
        music_fade_in: float,
        music_fade_out: float,
        music_trim_start: float,
        music_trim_end: float | None,
        caption_style: CaptionStyle,
        output_path: Path,
        intermediates_dir: Path = Path("output/.intermediates"),
    ) -> Path:
        """Re-mux music on a previously rendered video.

        Loads pre-audio video and voiceover from intermediate, mixes new music,
        re-burns captions, and writes to output_path.
        """
        inter = load_intermediate(intermediate_id, intermediates_dir)
        pre_audio_video = inter["pre_audio_video"]
        voiceover_audio = inter["voiceover_audio"]
        word_timestamps = inter["word_timestamps"]

        if pre_audio_video is None or not pre_audio_video.exists():
            raise FileNotFoundError(
                f"Pre-audio video not found in intermediate {intermediate_id}. "
                "This video was rendered before music re-edit was supported."
            )
        if voiceover_audio is None or not voiceover_audio.exists():
            raise FileNotFoundError(
                f"Voiceover audio not found in intermediate {intermediate_id}."
            )

        out_dir = output_path.parent
        tmp_music_mixed = out_dir / "_tmp_remux_music.mp3"
        tmp_mixed = out_dir / "_tmp_remux_mixed.mp4"
        tmp_ass = out_dir / "_tmp_remux_captions.ass"

        try:
            if music_path is not None and music_volume > 0:
                self.music_mixer.mix_music_with_voiceover(
                    voiceover=voiceover_audio,
                    music=music_path,
                    output=tmp_music_mixed,
                    volume=music_volume,
                    duck=music_duck,
                    loop=music_loop,
                    fade_in=music_fade_in,
                    fade_out=music_fade_out,
                    trim_start=music_trim_start,
                    trim_end=music_trim_end,
                )
                audio_for_mix = tmp_music_mixed
            else:
                audio_for_mix = voiceover_audio

            self.composer.mix_audio(pre_audio_video, audio_for_mix, tmp_mixed)

            self.captions.save(
                self.captions.generate(word_timestamps, style=caption_style),
                tmp_ass,
            )
            self.composer.burn_subtitles(tmp_mixed, tmp_ass, output_path)

            return output_path
        finally:
            for f in [tmp_music_mixed, tmp_mixed, tmp_ass]:
                if f.exists():
                    f.unlink()
```

- [ ] **Step 4: Add `remux_music` to PipelineRunner**

In `src/ui/pipeline_runner.py`, after `reburn_captions` (~line 747), add:

```python
    def remux_music(
        self,
        intermediate_id: str,
        music_path: Path | None,
        music_volume: float,
        music_duck: bool,
        music_loop: bool,
        music_fade_in: float,
        music_fade_out: float,
        music_trim_start: float,
        music_trim_end: float | None,
        caption_style: CaptionStyle,
        output_path: Path,
    ) -> Path:
        """Re-mux music on a previously rendered video."""
        intermediates_dir = output_path.parent / ".intermediates"
        return self.stage1.remux_music(
            intermediate_id=intermediate_id,
            music_path=music_path,
            music_volume=music_volume,
            music_duck=music_duck,
            music_loop=music_loop,
            music_fade_in=music_fade_in,
            music_fade_out=music_fade_out,
            music_trim_start=music_trim_start,
            music_trim_end=music_trim_end,
            caption_style=caption_style,
            output_path=output_path,
            intermediates_dir=intermediates_dir,
        )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `poetry run pytest tests/test_remux_music.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/stage1.py src/ui/pipeline_runner.py tests/test_remux_music.py
git commit -m "feat: add remux_music method for music re-edit via intermediate system"
```

---

### Task 9: Music Re-Edit — UI

**Files:**
- Modify: `src/ui/views/generate.py:1238-1325`

- [ ] **Step 1: Expand button row from 4 to 5 columns**

In `src/ui/views/generate.py`, change line 1239:

```python
    col1, col2, col3, col4 = st.columns(4)
```

to:

```python
    col1, col2, col3, col4, col5 = st.columns(5)
```

- [ ] **Step 2: Add "Edit Music" button in col5**

After the `col4` block (after line 1292), add:

```python
    with col5:
        _has_intermediate = st.session_state.get("intermediate_id") is not None
        if st.button("Edit Music", disabled=not _has_intermediate):
            st.session_state["_editing_music"] = True
            st.session_state["_editing_captions"] = False
            st.rerun()
```

- [ ] **Step 3: Add music re-edit form section**

After the caption re-edit section (after line 1324), add:

```python
    if st.session_state.get("_editing_music"):
        st.markdown("---")
        st.subheader("Edit Music")

        available_music = discover_music()
        music_names = [p.stem for p in available_music]
        music_options = ["None", "Random"] + music_names

        current = st.session_state.get("music_track", "None")
        music_idx = music_options.index(current) if current in music_options else 0
        st.selectbox("Track", music_options, index=music_idx, key="reedit_music_track")

        reedit_track = st.session_state.get("reedit_music_track", "None")

        if reedit_track not in ("None", None):
            if reedit_track != "Random":
                preview_path = DEFAULT_MUSIC_DIR / f"{reedit_track}.mp3"
                if preview_path.exists():
                    st.audio(str(preview_path))

            st.slider(
                "Volume (%)", 0, 100,
                value=int(st.session_state.get("music_volume", 20)),
                step=5, key="reedit_music_volume",
            )
            st.checkbox(
                "Auto-duck under voiceover",
                value=bool(st.session_state.get("music_duck", True)),
                key="reedit_music_duck",
            )
            st.checkbox(
                "Loop if shorter than video",
                value=bool(st.session_state.get("music_loop", True)),
                key="reedit_music_loop",
            )
            st.slider(
                "Fade in/out (s)", 0.0, 5.0,
                value=float(st.session_state.get("music_fade", 2.0)),
                step=0.5, key="reedit_music_fade",
            )

        if st.button("Apply New Music"):
            inter_id = st.session_state["intermediate_id"]
            runner = st.session_state["pipeline_runner"]

            track_name = st.session_state.get("reedit_music_track", "None")
            if track_name == "Random":
                track_path = random.choice(available_music) if available_music else None
            elif track_name not in ("None", None):
                track_path = DEFAULT_MUSIC_DIR / f"{track_name}.mp3"
            else:
                track_path = None

            volume = st.session_state.get("reedit_music_volume", 20) / 100.0
            duck = st.session_state.get("reedit_music_duck", True)
            loop = st.session_state.get("reedit_music_loop", True)
            fade = st.session_state.get("reedit_music_fade", 2.0)
            caption_style = st.session_state.get("caption_style_obj")
            if caption_style is None:
                from src.captions.ass_generator import CAPTION_PRESETS
                caption_style = CAPTION_PRESETS.get(
                    st.session_state.get("caption_style", "bold_white")
                )

            with st.spinner("Re-mixing music..."):
                try:
                    runner.remux_music(
                        intermediate_id=inter_id,
                        music_path=track_path,
                        music_volume=volume,
                        music_duck=duck,
                        music_loop=loop,
                        music_fade_in=fade,
                        music_fade_out=fade,
                        music_trim_start=0.0,
                        music_trim_end=None,
                        caption_style=caption_style,
                        output_path=result.output_path,
                    )
                    st.session_state["download_video_bytes"] = None
                    st.session_state["_editing_music"] = False
                    st.session_state["music_track"] = track_name
                    st.success("Music updated!")
                    st.rerun()
                except FileNotFoundError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Music re-mix failed: {e}")
                    logger.exception("Music re-mix failed")
```

- [ ] **Step 4: Add `discover_music` and `DEFAULT_MUSIC_DIR` import**

Verify `discover_music` and `DEFAULT_MUSIC_DIR` are already imported at the top of `generate.py` (line 14):

```python
from src.ffmpeg.music_mixer import DEFAULT_MUSIC_DIR, probe_duration, discover_music
```

If `random` isn't imported yet, add it (it's already at line 5).

- [ ] **Step 5: Initialize `_editing_music` state**

In the "Edit Captions" button handler (line 1279), also clear music editing state:

```python
            st.session_state["_editing_music"] = False
```

And in the "Edit Music" button handler (already done in Step 2), clear caption editing state.

In the "Start New" handler (line 1282-1292), add cleanup:

```python
            st.session_state["_editing_music"] = False
```

- [ ] **Step 6: Test in browser**

Run: `poetry run streamlit run src/ui/app.py`
Verify:
- "Edit Music" button appears alongside other buttons on Step 4
- Clicking it shows the music form with track selector + controls
- Selecting a track and clicking "Apply New Music" re-mixes the video
- Video player refreshes with new audio
- "Edit Captions" and "Edit Music" can be used independently

- [ ] **Step 7: Run full test suite**

Run: `poetry run pytest tests/ -x -q`
Expected: all PASS

- [ ] **Step 8: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat: add music re-edit on results page with full track/volume/duck controls"
```

---

### Task 10: Final Integration Test & Cleanup

**Files:**
- All modified files

- [ ] **Step 1: Run full test suite**

Run: `poetry run pytest tests/ -v`
Expected: all PASS

- [ ] **Step 2: Manual end-to-end test in browser**

Run: `poetry run streamlit run src/ui/app.py`

Checklist:
1. Quality Tier toggle is at top of Step 1 (not in sidebar)
2. Selecting "Aligned" shows cost info box
3. Running aligned mode shows progress updates in st.status
4. Results page shows "Edit Music" button
5. Music re-edit works (change track, apply, video refreshes)
6. Caption re-edit still works
7. Both can be used sequentially
8. Freeze-frame warning appears when VO overshoots (if testable)

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "chore: final integration verification for duration overflow + UI polish"
```
