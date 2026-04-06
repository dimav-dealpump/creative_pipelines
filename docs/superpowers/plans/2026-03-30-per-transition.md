# Per-Transition Type Selection — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow users to select different transition types between each scene, with a global default and per-boundary overrides.

**Architecture:** The `CreativeBrief` gains `default_transition` / `default_transition_duration` / `transition_overrides` fields. The pipeline builds a full `list[TransitionEffect]` by starting with N-1 defaults and applying overrides at segment boundaries. The Streamlit UI shows a transition selector row between each scene in Step 3, with GIF previews generated once by a build script.

**Tech Stack:** Python, Streamlit, ffmpeg (xfade), pytest

---

### Task 1: Generate Transition Preview GIFs

**Files:**
- Create: `scripts/generate_transition_gifs.py`
- Create: `src/ui/static/transitions/` (directory with ~58 GIF files)

- [ ] **Step 1: Create the GIF generator script**

```python
#!/usr/bin/env python3
"""Generate preview GIFs for all ffmpeg xfade transitions.

Creates a short GIF for each TransitionType (excluding NONE) by running
ffmpeg xfade on two solid-color frames. Skips transitions that already
have a GIF in the output directory.

Usage:
    python scripts/generate_transition_gifs.py [--force]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

# Add project root to path so we can import the enum
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ffmpeg.transitions import TransitionType

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "src" / "ui" / "static" / "transitions"
DURATION = 1.5  # seconds per source clip
GIF_FPS = 15
GIF_WIDTH = 160  # pixels wide (height auto-scaled)

# Colors: blue → orange
COLOR_A = "0x3B82F6"
COLOR_B = "0xF97316"


def _make_color_clip(path: Path, color: str, duration: float) -> None:
    """Create a solid-color MP4 clip."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i",
        f"color=c={color}:size=320x320:duration={duration}:rate=30",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to create color clip: {result.stderr}")


def _generate_gif(name: str, clip_a: Path, clip_b: Path, output: Path) -> bool:
    """Generate a single transition GIF. Returns True on success."""
    trans_dur = min(DURATION * 0.8, 1.0)
    offset = DURATION - trans_dur

    cmd = [
        "ffmpeg", "-y",
        "-i", str(clip_a),
        "-i", str(clip_b),
        "-filter_complex",
        f"[0:v][1:v]xfade=transition={name}:duration={trans_dur}:offset={offset},"
        f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,"
        f"split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
        str(output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  WARN: failed to generate {name}: {result.stderr[:200]}")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate transition preview GIFs")
    parser.add_argument("--force", action="store_true", help="Regenerate all GIFs")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transitions = [t for t in TransitionType if t != TransitionType.NONE]
    existing = {p.stem for p in OUTPUT_DIR.glob("*.gif")}

    if not args.force:
        transitions = [t for t in transitions if t.value not in existing]

    if not transitions:
        print("All GIFs up to date, nothing to generate.")
        return

    print(f"Generating {len(transitions)} transition GIFs...")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        clip_a = tmp_path / "a.mp4"
        clip_b = tmp_path / "b.mp4"
        _make_color_clip(clip_a, COLOR_A, DURATION)
        _make_color_clip(clip_b, COLOR_B, DURATION)

        success = 0
        for t in transitions:
            gif_path = OUTPUT_DIR / f"{t.value}.gif"
            print(f"  {t.value}...", end=" ", flush=True)
            if _generate_gif(t.value, clip_a, clip_b, gif_path):
                print("OK")
                success += 1
            else:
                print("FAILED")

        print(f"\nDone: {success}/{len(transitions)} GIFs generated in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the script to generate all GIFs**

Run: `python scripts/generate_transition_gifs.py`
Expected: ~58 GIF files created in `src/ui/static/transitions/`, one per TransitionType (excluding NONE). Each file ~50-100KB.

- [ ] **Step 3: Verify GIFs were created**

Run: `ls src/ui/static/transitions/*.gif | wc -l`
Expected: 58 (one per non-NONE TransitionType)

- [ ] **Step 4: Commit**

```bash
git add scripts/generate_transition_gifs.py src/ui/static/transitions/
git commit -m "feat: add transition preview GIF generator and static assets"
```

---

### Task 2: Add Transition Catalog Helper to transitions.py

**Files:**
- Modify: `src/ffmpeg/transitions.py`
- Test: `tests/test_transitions.py`

The UI needs a curated subset and categorized full list. Add these as module-level helpers.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_transitions.py`:

```python
from src.ffmpeg.transitions import (
    TransitionType, TransitionEffect, get_available_transitions,
    CURATED_TRANSITIONS, TRANSITION_CATEGORIES,
)


class TestCuratedTransitions:
    def test_is_list_of_strings(self):
        assert isinstance(CURATED_TRANSITIONS, list)
        assert all(isinstance(t, str) for t in CURATED_TRANSITIONS)

    def test_all_are_valid_transition_types(self):
        for name in CURATED_TRANSITIONS:
            assert TransitionType(name), f"{name} is not a valid TransitionType"

    def test_excludes_none(self):
        assert "none" not in CURATED_TRANSITIONS

    def test_has_reasonable_count(self):
        assert 10 <= len(CURATED_TRANSITIONS) <= 20


class TestTransitionCategories:
    def test_is_dict(self):
        assert isinstance(TRANSITION_CATEGORIES, dict)

    def test_all_values_are_valid(self):
        all_names = []
        for category, names in TRANSITION_CATEGORIES.items():
            assert isinstance(category, str)
            assert isinstance(names, list)
            for name in names:
                assert TransitionType(name), f"{name} in {category} is invalid"
                all_names.append(name)
        # Every non-NONE transition should appear in exactly one category
        available = set(get_available_transitions())
        assert set(all_names) == available

    def test_no_duplicates_across_categories(self):
        seen = set()
        for names in TRANSITION_CATEGORIES.values():
            for name in names:
                assert name not in seen, f"{name} appears in multiple categories"
                seen.add(name)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_transitions.py::TestCuratedTransitions tests/test_transitions.py::TestTransitionCategories -v`
Expected: FAIL with ImportError (CURATED_TRANSITIONS not defined)

- [ ] **Step 3: Implement the catalog constants**

Add to `src/ffmpeg/transitions.py`, after the `get_available_transitions` function:

```python
CURATED_TRANSITIONS: list[str] = [
    "dissolve",
    "fade",
    "fadeblack",
    "fadewhite",
    "wipeleft",
    "wiperight",
    "wipeup",
    "wipedown",
    "slideleft",
    "slideright",
    "circleopen",
    "circleclose",
    "radial",
    "pixelize",
    "zoomin",
]

TRANSITION_CATEGORIES: dict[str, list[str]] = {
    "Fades": ["fade", "fadeblack", "fadewhite", "fadegrays", "fadefast", "fadeslow", "dissolve"],
    "Wipes": ["wipeleft", "wiperight", "wipeup", "wipedown", "wipetl", "wipetr", "wipebl", "wipebr"],
    "Slides": ["slideleft", "slideright", "slideup", "slidedown"],
    "Smooth": ["smoothleft", "smoothright", "smoothup", "smoothdown"],
    "Cover": ["coverleft", "coverright", "coverup", "coverdown"],
    "Reveal": ["revealleft", "revealright", "revealup", "revealdown"],
    "Geometric": [
        "circlecrop", "rectcrop", "circleopen", "circleclose",
        "vertopen", "vertclose", "horzopen", "horzclose",
        "diagtl", "diagtr", "diagbl", "diagbr", "radial", "distance",
    ],
    "Slices": ["hlslice", "hrslice", "vuslice", "vdslice"],
    "Wind": ["hlwind", "hrwind", "vuwind", "vdwind"],
    "Other": ["hblur", "pixelize", "squeezeh", "squeezev", "zoomin"],
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_transitions.py -v`
Expected: All pass including new tests

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/transitions.py tests/test_transitions.py
git commit -m "feat: add curated transitions list and category mapping"
```

---

### Task 3: Update CreativeBrief Data Model

**Files:**
- Modify: `src/pipeline/brief_processor.py` (lines 33-35, 59-63)
- Test: `tests/test_brief_processor.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_brief_processor.py`:

```python
class TestCreativeBriefTransitionFields:
    def test_default_transition_fields(self):
        brief = CreativeBrief(hook_text="test")
        assert brief.default_transition is None
        assert brief.default_transition_duration == 0.3
        assert brief.transition_overrides is None

    def test_default_transition_with_override(self):
        brief = CreativeBrief(
            hook_text="test",
            default_transition="dissolve",
            transition_overrides=[{"index": 0, "transition": "fade"}],
        )
        assert brief.default_transition == "dissolve"
        assert brief.transition_overrides == [{"index": 0, "transition": "fade"}]

    def test_default_transition_duration_validation(self):
        with pytest.raises(ValueError, match="default_transition_duration"):
            CreativeBrief(
                hook_text="test",
                default_transition="dissolve",
                default_transition_duration=5.0,
            )

    def test_old_transition_field_removed(self):
        """Ensure the old field name is gone."""
        with pytest.raises(TypeError):
            CreativeBrief(hook_text="test", transition="dissolve")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestCreativeBriefTransitionFields -v`
Expected: FAIL (old field names still exist, new ones don't)

- [ ] **Step 3: Update CreativeBrief**

In `src/pipeline/brief_processor.py`, replace lines 33-35:

```python
    # Old:
    transition: str | None = None
    transition_duration: float = 0.5

    # New:
    default_transition: str | None = None
    default_transition_duration: float = 0.3
    transition_overrides: list[dict] | None = None
```

Update `__post_init__` validation — replace lines 59-63:

```python
    # Old:
    if self.transition is not None and not (0.1 <= self.transition_duration <= 2.0):
        raise ValueError(
            f"transition_duration must be between 0.1 and 2.0, "
            f"got {self.transition_duration}"
        )

    # New:
    if self.default_transition is not None and not (0.1 <= self.default_transition_duration <= 2.0):
        raise ValueError(
            f"default_transition_duration must be between 0.1 and 2.0, "
            f"got {self.default_transition_duration}"
        )
```

- [ ] **Step 4: Fix all references to old field names across the codebase**

Every file that reads `brief.transition` or `brief.transition_duration` must be updated. These are the files:

**`src/pipeline/stage2.py`** — `render()` method (lines 111-113) and `_build_render_brief()` method (lines 266-275):

In `render()`, replace:
```python
            # Old:
            if brief.transition:
                try:
                    TransitionType(brief.transition.lower())
                except ValueError:
                    raise ValueError(
                        f"Unknown transition '{brief.transition}'. "
                        f"Use a valid ffmpeg xfade name (e.g. dissolve, fade)."
                    ) from None
            # ...
            n_transitions = max(total_clips - 1, 0) if brief.transition else 0
            transition_overlap = n_transitions * brief.transition_duration

            # New:
            if brief.default_transition:
                try:
                    TransitionType(brief.default_transition.lower())
                except ValueError:
                    raise ValueError(
                        f"Unknown transition '{brief.default_transition}'. "
                        f"Use a valid ffmpeg xfade name (e.g. dissolve, fade)."
                    ) from None
            # ...
            n_transitions = max(total_clips - 1, 0) if brief.default_transition else 0
            transition_overlap = n_transitions * brief.default_transition_duration
```

In `_build_render_brief()`, replace:
```python
        # Old:
        transition = None
        if brief.transition:
            try:
                tt = TransitionType(brief.transition.lower())
            except ValueError:
                raise ValueError(
                    f"Unknown transition '{brief.transition}'. "
                    f"Use a valid ffmpeg xfade name (e.g. dissolve, fade)."
                ) from None
            transition = TransitionEffect(name=tt, duration=brief.transition_duration)
        # ...
        return RenderBrief(
            # ...
            transition=transition,
            # ...
        )

        # New:
        transitions = None
        if brief.default_transition:
            tt = TransitionType(brief.default_transition.lower())
            default_effect = TransitionEffect(name=tt, duration=brief.default_transition_duration)
            n = len(clip_paths) - 1
            transitions = [TransitionEffect(name=tt, duration=brief.default_transition_duration)] * n
            # Apply per-segment-boundary overrides
            if brief.transition_overrides:
                for ov in brief.transition_overrides:
                    seg_boundary_idx = ov["index"]
                    ov_tt = TransitionType(ov["transition"].lower())
                    ov_effect = TransitionEffect(name=ov_tt, duration=brief.default_transition_duration)
                    # Map segment boundary to clip boundary
                    # (handled by _segment_boundary_to_clip_index helper — see below)
                    clip_idx = self._segment_boundary_to_clip_index(
                        selection_segment_assets, seg_boundary_idx,
                    )
                    if 0 <= clip_idx < len(transitions):
                        transitions[clip_idx] = ov_effect
        # ...
        return RenderBrief(
            # ...
            transitions=transitions,
            # ...
        )
```

**Note:** The `_build_render_brief` needs access to `selection.segment_assets` for the segment-to-clip mapping. This is handled in Task 5 where the full pipeline wiring is done.

**`src/ui/pipeline_runner.py`** — `prepare_and_render()` method (lines 115-126):

Replace:
```python
            # Old:
            transition = None
            if brief.transition:
                try:
                    tt = TransitionType(brief.transition.lower())
                except ValueError:
                    raise ValueError(
                        f"Unknown transition '{brief.transition}'. "
                        f"Use a valid ffmpeg xfade name (e.g. dissolve, fade)."
                    ) from None
                transition = TransitionEffect(name=tt, duration=brief.transition_duration)

            total_clips = sum(len(sa.assets) for sa in selection.segment_assets)
            n_transitions = max(total_clips - 1, 0) if transition else 0
            transition_overlap = n_transitions * brief.transition_duration

            # New: (placeholder — full implementation in Task 5)
            # Updated to use new field names
```

**`src/ui/views/generate.py`** — `_build_brief()` (lines 112-128):

Replace:
```python
        # Old:
        transition=transition,
        transition_duration=st.session_state.get("transition_duration", 0.5),

        # New:
        default_transition=transition,
        default_transition_duration=st.session_state.get("transition_duration", 0.3),
        transition_overrides=st.session_state.get("transition_overrides"),
```

**`src/ui/app.py`** — sidebar (lines 100-106): Will be fully reworked in Task 6, for now just update field names to prevent import errors.

- [ ] **Step 5: Run full test suite**

Run: `pytest tests/test_brief_processor.py tests/test_transitions.py -v`
Expected: All pass

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/brief_processor.py src/pipeline/stage2.py src/ui/pipeline_runner.py src/ui/views/generate.py src/ui/app.py tests/test_brief_processor.py
git commit -m "feat: rename transition fields to default_transition, add transition_overrides"
```

---

### Task 4: Update RenderBrief and Stage1Pipeline

**Files:**
- Modify: `src/pipeline/stage1.py` (lines 19-29, 133-185)
- Test: `tests/test_stage1.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_stage1.py`:

```python
class TestRenderBriefTransitions:
    def test_transitions_field_is_list(self):
        """RenderBrief.transitions is list[TransitionEffect] | None."""
        from src.pipeline.stage1 import RenderBrief
        from src.ffmpeg.transitions import TransitionEffect, TransitionType

        brief = RenderBrief(
            script_text="test",
            clip_paths=[],
            transitions=[
                TransitionEffect(name=TransitionType.DISSOLVE, duration=0.3),
                TransitionEffect(name=TransitionType.FADE, duration=0.3),
            ],
        )
        assert len(brief.transitions) == 2
        assert brief.transitions[0].name == TransitionType.DISSOLVE
        assert brief.transitions[1].name == TransitionType.FADE

    def test_old_transition_field_removed(self):
        """Ensure the old singular field is gone."""
        from src.pipeline.stage1 import RenderBrief
        with pytest.raises(TypeError):
            RenderBrief(
                script_text="test",
                clip_paths=[],
                transition=None,
            )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage1.py::TestRenderBriefTransitions -v`
Expected: FAIL (old field still exists)

- [ ] **Step 3: Update RenderBrief dataclass**

In `src/pipeline/stage1.py`, replace line 26:

```python
    # Old:
    transition: TransitionEffect | None = None

    # New:
    transitions: list[TransitionEffect] | None = None
```

- [ ] **Step 4: Update Stage1Pipeline.render() to use the list**

In `src/pipeline/stage1.py`, update the `render()` method.

Replace the compose call (lines 157-161):
```python
            # Old:
            self._run_step("compose", lambda: self.composer.compose(
                brief.clip_paths, tmp_composed,
                resolution=brief.resolution,
                transitions=brief.transition,
            ))

            # New:
            self._run_step("compose", lambda: self.composer.compose(
                brief.clip_paths, tmp_composed,
                resolution=brief.resolution,
                transitions=brief.transitions,
            ))
```

Replace the transition audio block (lines 164-186):
```python
            # Old:
            has_transition_audio = (
                brief.sfx_paths is not None or brief.keep_clip_audio
            )
            if has_transition_audio and brief.transition is not None:
                # Broadcast single transition to list
                n_transitions = len(brief.clip_paths) - 1
                transitions_list = [brief.transition] * n_transitions

                # Get clip durations via ffprobe
                clip_durations = [
                    _probe_duration(clip) for clip in brief.clip_paths
                ]

                self._run_step("transition_audio", lambda: self.audio_mixer.mix_transition_audio(
                    video=tmp_composed,
                    clip_paths=brief.clip_paths,
                    transitions=transitions_list,
                    clip_durations=clip_durations,
                    output=tmp_transition_audio,
                    sfx_paths=brief.sfx_paths,
                    keep_clip_audio=brief.keep_clip_audio,
                ))
                video_for_mix = tmp_transition_audio
            else:
                video_for_mix = tmp_composed

            # New:
            has_transition_audio = (
                brief.sfx_paths is not None or brief.keep_clip_audio
            )
            if has_transition_audio and brief.transitions is not None:
                clip_durations = [
                    _probe_duration(clip) for clip in brief.clip_paths
                ]

                self._run_step("transition_audio", lambda: self.audio_mixer.mix_transition_audio(
                    video=tmp_composed,
                    clip_paths=brief.clip_paths,
                    transitions=brief.transitions,
                    clip_durations=clip_durations,
                    output=tmp_transition_audio,
                    sfx_paths=brief.sfx_paths,
                    keep_clip_audio=brief.keep_clip_audio,
                ))
                video_for_mix = tmp_transition_audio
            else:
                video_for_mix = tmp_composed
```

Replace the mix_audio condition (lines 201-209):
```python
            # Old:
            if has_transition_audio and brief.transition is not None:

            # New:
            if has_transition_audio and brief.transitions is not None:
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_stage1.py -v`
Expected: All pass

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat: RenderBrief.transitions is now list[TransitionEffect]"
```

---

### Task 5: Wire Up Transitions List in Pipeline Runner and Stage2

**Files:**
- Modify: `src/ui/pipeline_runner.py` (lines 98-157)
- Modify: `src/pipeline/stage2.py` (lines 95-155, 259-292)
- Test: `tests/test_pipeline_runner.py`
- Test: `tests/test_stage2.py`

This task builds the full `list[TransitionEffect]` from default + overrides and calculates the correct overlap.

- [ ] **Step 1: Write the failing tests for transition list building**

Add to `tests/test_pipeline_runner.py`:

```python
from src.ffmpeg.transitions import TransitionEffect, TransitionType


class TestBuildTransitionsList:
    """Test the transition list building logic in prepare_and_render."""

    def test_no_transition_returns_none(self):
        """When default_transition is None, transitions list is None."""
        runner, _ = _make_runner()
        # Brief with no transition
        brief = CreativeBrief(hook_text="test", default_transition=None)
        result = runner._build_transitions_list(brief, total_clips=5, segment_clip_counts=[2, 3])
        assert result is None

    def test_uniform_default(self):
        """All transitions are the default when no overrides."""
        runner, _ = _make_runner()
        brief = CreativeBrief(
            hook_text="test",
            default_transition="dissolve",
            default_transition_duration=0.3,
        )
        result = runner._build_transitions_list(brief, total_clips=4, segment_clip_counts=[2, 2])
        assert len(result) == 3  # 4 clips - 1
        assert all(t.name == TransitionType.DISSOLVE for t in result)
        assert all(t.duration == 0.3 for t in result)

    def test_override_at_segment_boundary(self):
        """Override at segment boundary maps to correct clip index."""
        runner, _ = _make_runner()
        brief = CreativeBrief(
            hook_text="test",
            default_transition="dissolve",
            default_transition_duration=0.3,
            transition_overrides=[{"index": 0, "transition": "fade"}],
        )
        # 2 segments: [2 clips, 3 clips] → 4 transitions total
        # Segment boundary 0 = between seg0 and seg1 = clip index 1
        # (seg0 has 2 clips, so boundary is after clip index 1)
        result = runner._build_transitions_list(brief, total_clips=5, segment_clip_counts=[2, 3])
        assert len(result) == 4
        assert result[0].name == TransitionType.DISSOLVE  # within seg0
        assert result[1].name == TransitionType.FADE       # seg boundary 0
        assert result[2].name == TransitionType.DISSOLVE  # within seg1
        assert result[3].name == TransitionType.DISSOLVE  # within seg1

    def test_override_none_at_boundary(self):
        """Override with 'none' creates a hard cut at that boundary."""
        runner, _ = _make_runner()
        brief = CreativeBrief(
            hook_text="test",
            default_transition="dissolve",
            default_transition_duration=0.3,
            transition_overrides=[{"index": 0, "transition": "none"}],
        )
        result = runner._build_transitions_list(brief, total_clips=4, segment_clip_counts=[2, 2])
        assert result[1].name == TransitionType.NONE  # seg boundary 0 → clip index 1

    def test_overlap_calculation_with_mixed_types(self):
        """Overlap sums only non-NONE transitions."""
        runner, _ = _make_runner()
        transitions = [
            TransitionEffect(name=TransitionType.DISSOLVE, duration=0.3),
            TransitionEffect(name=TransitionType.NONE, duration=0.3),
            TransitionEffect(name=TransitionType.FADE, duration=0.3),
        ]
        overlap = runner._calculate_transition_overlap(transitions)
        assert overlap == pytest.approx(0.6)  # only dissolve + fade

    def test_overlap_calculation_none_returns_zero(self):
        overlap = runner._calculate_transition_overlap(None)
        assert overlap == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_pipeline_runner.py::TestBuildTransitionsList -v`
Expected: FAIL (methods don't exist yet)

- [ ] **Step 3: Add helper methods to PipelineRunner**

In `src/ui/pipeline_runner.py`, add these methods to the `PipelineRunner` class:

```python
    def _build_transitions_list(
        self,
        brief: CreativeBrief,
        total_clips: int,
        segment_clip_counts: list[int],
    ) -> list[TransitionEffect] | None:
        """Build the full transitions list from default + overrides.

        Returns None if no default transition is set.
        Each segment boundary override maps to the clip boundary between
        the last clip of segment N and the first clip of segment N+1.
        """
        if not brief.default_transition:
            return None

        n_transitions = max(total_clips - 1, 0)
        if n_transitions == 0:
            return None

        tt = TransitionType(brief.default_transition.lower())
        default_effect = TransitionEffect(name=tt, duration=brief.default_transition_duration)
        transitions = [
            TransitionEffect(name=tt, duration=brief.default_transition_duration)
            for _ in range(n_transitions)
        ]

        if brief.transition_overrides:
            for ov in brief.transition_overrides:
                seg_boundary_idx = ov["index"]
                clip_idx = self._segment_boundary_to_clip_index(
                    segment_clip_counts, seg_boundary_idx,
                )
                if 0 <= clip_idx < len(transitions):
                    ov_tt = TransitionType(ov["transition"].lower())
                    transitions[clip_idx] = TransitionEffect(
                        name=ov_tt, duration=brief.default_transition_duration,
                    )

        return transitions

    @staticmethod
    def _segment_boundary_to_clip_index(
        segment_clip_counts: list[int],
        seg_boundary_idx: int,
    ) -> int:
        """Convert segment boundary index to clip boundary index.

        Segment boundary 0 = between segment 0 and segment 1.
        If segment 0 has 3 clips, that maps to clip boundary index 2
        (between clip 2 and clip 3).
        """
        clip_idx = 0
        for i in range(seg_boundary_idx + 1):
            if i < len(segment_clip_counts):
                clip_idx += segment_clip_counts[i]
        return clip_idx - 1

    @staticmethod
    def _calculate_transition_overlap(
        transitions: list[TransitionEffect] | None,
    ) -> float:
        """Sum durations of non-NONE transitions."""
        if not transitions:
            return 0.0
        return sum(
            t.duration for t in transitions
            if t.name != TransitionType.NONE
        )
```

- [ ] **Step 4: Update prepare_and_render to use the new helpers**

In `src/ui/pipeline_runner.py`, replace the transition block in `prepare_and_render()`:

```python
            # Old block (lines ~115-135):
            # transition = None
            # if brief.transition: ...
            # total_clips = ...
            # n_transitions = ...
            # transition_overlap = n_transitions * brief.transition_duration
            # clip_paths = self._prepare_clips(...)

            # New:
            segment_clip_counts = [len(sa.assets) for sa in selection.segment_assets]
            total_clips = sum(segment_clip_counts)
            transitions_list = self._build_transitions_list(
                brief, total_clips, segment_clip_counts,
            )
            transition_overlap = self._calculate_transition_overlap(transitions_list)
            clip_paths = self._prepare_clips(
                selection.segment_assets, temp_dir, transition_overlap,
            )
```

Update the `RenderBrief` construction:
```python
            render_brief = RenderBrief(
                script_text=processed.full_script,
                clip_paths=clip_paths,
                voice_id=brief.voice_id,
                caption_style=caption_style,
                resolution=(processed.platform_specs.width, processed.platform_specs.height),
                transitions=transitions_list,  # was: transition=transition
                output_path=output_path,
            )
```

- [ ] **Step 5: Apply same changes to stage2.py**

In `src/pipeline/stage2.py`, add the same three helper methods (`_build_transitions_list`, `_segment_boundary_to_clip_index`, `_calculate_transition_overlap`) to `Stage2Pipeline`.

Update `render()`:
```python
            # Replace old transition overlap calculation:
            segment_clip_counts = [len(sa.assets) for sa in selection.segment_assets]
            total_clips = sum(segment_clip_counts)
            transitions_list = self._build_transitions_list(
                brief, total_clips, segment_clip_counts,
            )
            transition_overlap = self._calculate_transition_overlap(transitions_list)
            clip_paths = self._prepare_clips(
                selection.segment_assets, temp_dir, transition_overlap,
            )
```

Update `_build_render_brief()` — it no longer builds transitions itself. Pass `transitions_list` as a parameter:

```python
    def _build_render_brief(
        self,
        processed: ProcessedBrief,
        clip_paths: list[Path],
        brief: CreativeBrief,
        transitions: list[TransitionEffect] | None,
    ) -> RenderBrief:
        """Convert Stage2 types into a Stage1 RenderBrief."""
        caption_style = CAPTION_PRESETS.get(brief.caption_style)
        if caption_style is None:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )

        return RenderBrief(
            script_text=processed.full_script,
            clip_paths=clip_paths,
            voice_id=brief.voice_id,
            caption_style=caption_style,
            resolution=(processed.platform_specs.width, processed.platform_specs.height),
            transitions=transitions,
            output_path=brief.output_path,
        )
```

Update the call in `render()`:
```python
            render_brief = self._build_render_brief(processed, clip_paths, brief, transitions_list)
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_pipeline_runner.py tests/test_stage2.py tests/test_stage1.py -v`
Expected: All pass

- [ ] **Step 7: Commit**

```bash
git add src/ui/pipeline_runner.py src/pipeline/stage2.py tests/test_pipeline_runner.py tests/test_stage2.py
git commit -m "feat: build per-transition list from default + overrides in pipeline"
```

---

### Task 6: Update Streamlit UI — Step 1 Default Transition

**Files:**
- Modify: `src/ui/app.py` (lines 100-106)
- Modify: `src/ui/views/generate.py` (lines 107-143, 150-225)

- [ ] **Step 1: Remove transition from sidebar in app.py**

In `src/ui/app.py`, delete lines 100-106 (the transition selectbox and duration slider).

- [ ] **Step 2: Add default transition to Step 1 form in generate.py**

In `src/ui/views/generate.py`, add imports at the top:

```python
from src.ffmpeg.transitions import CURATED_TRANSITIONS
```

In `_render_step1()`, after the Creative Direction text_area (after line 187), add:

```python
    # Default transition
    transition_options = ["None"] + CURATED_TRANSITIONS
    default_idx = transition_options.index("dissolve") if "dissolve" in transition_options else 0
    saved_transition = _form_val("default_transition", "dissolve")
    if saved_transition in transition_options:
        default_idx = transition_options.index(saved_transition)
    st.selectbox(
        "Default Transition",
        transition_options,
        index=default_idx,
        key="default_transition",
    )

    if st.session_state.get("default_transition", "None") != "None":
        st.slider(
            "Transition Duration (s)",
            0.1, 2.0,
            value=float(_form_val("transition_duration", 0.3)),
            step=0.1,
            key="transition_duration",
        )
```

- [ ] **Step 3: Update form persistence for Step 1**

In `_save_step1_form()`, add the new keys:

```python
def _save_step1_form() -> None:
    st.session_state["_form"] = {
        "brief_mode": st.session_state.get("brief_mode", "Structured"),
        "hook_text": st.session_state.get("hook_text", ""),
        "body_text": st.session_state.get("body_text", ""),
        "cta_text": st.session_state.get("cta_text", ""),
        "brief_freeform": st.session_state.get("brief_freeform", ""),
        "creative_direction": st.session_state.get("creative_direction", ""),
        "default_transition": st.session_state.get("default_transition", "dissolve"),
        "transition_duration": st.session_state.get("transition_duration", 0.3),
    }
```

- [ ] **Step 4: Update _build_brief to use new field names**

In `_build_brief()`, replace:

```python
    # Old:
    transition = st.session_state.get("transition", "None")
    if transition == "None":
        transition = None
    # ...
    kwargs = dict(
        # ...
        transition=transition,
        transition_duration=st.session_state.get("transition_duration", 0.5),
        # ...
    )

    # New:
    default_transition = st.session_state.get("default_transition", "None")
    if default_transition == "None":
        default_transition = None
    # ...
    kwargs = dict(
        # ...
        default_transition=default_transition,
        default_transition_duration=st.session_state.get("transition_duration", 0.3),
        transition_overrides=st.session_state.get("transition_overrides"),
        # ...
    )
```

- [ ] **Step 5: Commit**

```bash
git add src/ui/app.py src/ui/views/generate.py
git commit -m "feat: move default transition to Step 1 form, update field names"
```

---

### Task 7: Update Streamlit UI — Step 3 Per-Transition Selectors

**Files:**
- Modify: `src/ui/views/generate.py` (lines 363-526)

This is the main UI feature — transition selector rows between scene expanders in Step 3.

- [ ] **Step 1: Add transition GIF display helper**

At the top of `generate.py`, add:

```python
from src.ffmpeg.transitions import CURATED_TRANSITIONS, TRANSITION_CATEGORIES

_TRANSITION_GIF_DIR = Path(__file__).resolve().parent.parent / "static" / "transitions"


def _transition_gif_path(name: str) -> Path | None:
    """Return path to transition preview GIF, or None if not found."""
    gif = _TRANSITION_GIF_DIR / f"{name}.gif"
    return gif if gif.exists() else None
```

- [ ] **Step 2: Add the per-transition selector renderer**

Add this function to `generate.py`:

```python
def _render_transition_selector(
    index: int,
    default_transition: str,
    num_segments: int,
) -> str | None:
    """Render a transition selector row between two scenes.

    Returns the selected transition name, or None if unchanged from default.
    """
    # Get current override if any
    overrides = st.session_state.get("transition_overrides") or []
    current = default_transition
    for ov in overrides:
        if ov["index"] == index:
            current = ov["transition"]
            break

    is_overridden = current != default_transition

    col_gif, col_select, col_more = st.columns([1, 2, 1])

    with col_gif:
        gif_path = _transition_gif_path(current)
        if gif_path:
            st.image(str(gif_path), width=80)
        else:
            st.caption(f"[{current}]")

    with col_select:
        options = ["(default)"] + CURATED_TRANSITIONS + ["none"]
        # Determine current index in options
        if current == default_transition and not is_overridden:
            sel_idx = 0
        elif current in options:
            sel_idx = options.index(current)
        else:
            sel_idx = 0

        label = f"Transition {index + 1}"
        if is_overridden:
            label = f"**Transition {index + 1}** (customized)"

        selected = st.selectbox(
            label,
            options,
            index=sel_idx,
            key=f"trans_sel_{index}",
            label_visibility="collapsed",
        )

    with col_more:
        show_all = st.checkbox("More", key=f"trans_more_{index}")

    # "All transitions" expandable grid
    if show_all:
        selected = _render_all_transitions_grid(index, current)

    # Resolve selection
    if selected == "(default)":
        return None  # no override
    return selected


def _render_all_transitions_grid(index: int, current: str) -> str:
    """Show full categorized transition grid with GIF previews."""
    selected = current
    for category, names in TRANSITION_CATEGORIES.items():
        st.caption(category)
        cols = st.columns(min(len(names), 5))
        for j, name in enumerate(names):
            col = cols[j % len(cols)]
            with col:
                gif_path = _transition_gif_path(name)
                if gif_path:
                    st.image(str(gif_path), width=60)
                is_current = name == current
                button_label = f"{'> ' if is_current else ''}{name}"
                if st.button(
                    button_label,
                    key=f"trans_grid_{index}_{name}",
                    type="primary" if is_current else "secondary",
                ):
                    selected = name
    return selected
```

- [ ] **Step 3: Integrate selectors into _render_step3**

In `_render_step3()`, after the per-segment asset expanders loop (after line 433), and before the "Adjust & Re-select" subheader, replace the segment loop and add transition rows between segments:

Replace the segment display loop (lines 405-433) with:

```python
    # Per-segment assets with transition selectors between them
    segment_assets = selection.segment_assets
    default_transition = st.session_state.get("default_transition", "None")
    if default_transition == "None":
        default_transition = None

    transition_selections: list[dict | None] = []

    for i, sa in enumerate(segment_assets):
        seg = sa.segment
        with st.expander(
            f"{seg.segment_type.upper()} — {sa.total_duration:.1f}s / "
            f"{seg.target_duration:.1f}s target — {len(sa.assets)} clips",
            expanded=True,
        ):
            rows = []
            for j, asset in enumerate(sa.assets):
                cs = (
                    sa.per_asset_content_scores[j]
                    if j < len(sa.per_asset_content_scores) else 0.0
                )
                ss = (
                    sa.per_asset_style_scores[j]
                    if j < len(sa.per_asset_style_scores) else 0.0
                )
                source_name = (
                    str(asset.source_video_id)[:8] if asset.source_video_id else ""
                )
                rows.append({
                    "Filename": asset.filename,
                    "Duration": f"{asset.duration_seconds or 0:.1f}s",
                    "Content Score": f"{cs:.2f}",
                    "Style Score": f"{ss:.2f}",
                    "Source": source_name,
                })
            if rows:
                st.table(rows)

        # Transition selector between this segment and the next
        if i < len(segment_assets) - 1 and default_transition is not None:
            st.markdown("---")
            selected = _render_transition_selector(
                index=i,
                default_transition=default_transition,
                num_segments=len(segment_assets),
            )
            transition_selections.append(
                {"index": i, "transition": selected} if selected else None
            )

    # Save overrides to session state
    overrides = [s for s in transition_selections if s is not None]
    st.session_state["transition_overrides"] = overrides if overrides else None
```

- [ ] **Step 4: Clear transition overrides when appropriate**

In `_render_step1()`, in the "Process Brief" button handler, add to the downstream clearing block (around line 209):

```python
            st.session_state["transition_overrides"] = None
```

Also clear stale transition widget keys:
```python
            for key in list(st.session_state.keys()):
                if key.startswith(("seg_text_", "seg_queries_",
                                   "seg_duration_", "seg_style_",
                                   "trans_sel_", "trans_more_", "trans_grid_")):
                    del st.session_state[key]
```

- [ ] **Step 5: Test manually**

Start the Streamlit app and verify:
1. Step 1 shows "Default Transition" dropdown with curated list + "None"
2. Step 1 shows duration slider when transition is not None
3. Step 3 shows transition rows between scene expanders
4. Each transition row shows GIF preview, dropdown, and "More" checkbox
5. "More" checkbox reveals the full categorized grid
6. Selecting a different transition updates the GIF preview
7. Overrides persist when navigating between steps
8. Rendering uses the per-transition overrides

- [ ] **Step 6: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat: per-transition selectors with GIF previews in Step 3"
```

---

### Task 8: Update Documentation

**Files:**
- Create: `docs/adr/004-per-transition-selection.md`
- Modify: `docs/adr/README.md`
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Create ADR-004**

```markdown
# ADR-004: Per-Transition Type Selection

**Status:** Accepted

**Date:** 2026-03-30

**Context:** Users could only apply a single transition type uniformly across all clip boundaries. Different scenes benefit from different transitions — e.g., a soft dissolve between emotional scenes but a hard wipe before a CTA.

**Decision:** Replace the single `transition` field with a default-plus-overrides model:

1. `CreativeBrief` gains `default_transition`, `default_transition_duration` (default 0.3s), and `transition_overrides` (list of per-segment-boundary overrides).
2. `RenderBrief.transition` (singular `TransitionEffect | None`) becomes `transitions` (plural `list[TransitionEffect] | None`), a fully resolved list with one entry per clip boundary.
3. The pipeline builds the list by starting with N-1 copies of the default, then applying overrides at segment boundary positions (mapped to clip boundary indices).
4. Transition overlap calculation changes from `n × duration` to `sum(t.duration for non-NONE t)` to handle mixed types including NONE (hard cut).
5. The Streamlit UI moves the default transition picker from the sidebar to Step 1, and adds per-transition selectors with GIF previews between scene expanders in Step 3.

**Consequences:**

- Users can customize each scene transition independently.
- The default-first workflow is preserved — set one transition and it applies everywhere unless overridden.
- Preview GIFs (generated once, committed to repo) show what each transition looks like.
- Overlap calculation is now exact rather than assuming uniform duration.
- `composer.py` and `audio_mixer.py` required no changes — they already accepted `list[TransitionEffect]`.
- Supersedes the single-transition parts of the pipeline established in earlier ADRs.
```

- [ ] **Step 2: Update ADR README**

Add row to the index table in `docs/adr/README.md`:

```markdown
| [ADR-004](004-per-transition-selection.md) | Per-transition type selection | Accepted |
```

- [ ] **Step 3: Update ARCHITECTURE.md**

Update the pipeline flow sections to reference `transitions: list[TransitionEffect]` and the default + overrides model. Update `CreativeBrief` field descriptions and `RenderBrief` field descriptions.

- [ ] **Step 4: Commit**

```bash
git add docs/adr/004-per-transition-selection.md docs/adr/README.md docs/ARCHITECTURE.md
git commit -m "docs: add ADR-004 for per-transition selection, update architecture"
```

---

### Task 9: Full Integration Test

**Files:**
- Test: `tests/test_transitions.py`

- [ ] **Step 1: Add integration test for per-transition composition**

Add to `tests/test_transitions.py`:

```python
class TestPerTransitionIntegration:
    @requires_ffmpeg
    def test_three_different_transitions(self, tmp_path):
        """4 clips with 3 different transitions between them."""
        clips = [
            make_clip(tmp_path / f"clip_{c}.mp4", c)
            for c in ["red", "green", "blue", "yellow"]
        ]
        output = tmp_path / "out.mp4"
        result = composer.compose(
            clips, output,
            transitions=[
                TransitionEffect(name=TransitionType.DISSOLVE, duration=0.3),
                TransitionEffect(name=TransitionType.WIPELEFT, duration=0.5),
                TransitionEffect(name=TransitionType.NONE, duration=0.3),
            ],
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 4*2 - 0.3 - 0.5 - 0 (NONE) = 7.2s, allow ±0.5s
        assert 6.7 <= duration <= 7.7, f"Expected ~7.2s, got {duration}s"
```

- [ ] **Step 2: Run the full test suite**

Run: `pytest tests/ -v --tb=short`
Expected: All tests pass

- [ ] **Step 3: Commit**

```bash
git add tests/test_transitions.py
git commit -m "test: add per-transition integration test"
```
