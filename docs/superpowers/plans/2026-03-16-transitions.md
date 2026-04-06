# Video Transitions (xfade) Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add xfade transition effects between clips in VideoComposer, supporting all 52 built-in ffmpeg xfade transitions plus a NONE (hard cut) option.

**Architecture:** Two-pass approach — reuse existing `_normalize_clip()` to create temp files, then build an ffmpeg `filter_complex` chain of xfade/concat filters on normalized clips. Audio is always stripped in the transition path (pipeline overlays TTS later). When `transitions=None`, existing concat-demuxer behavior is preserved.

**Tech Stack:** Python 3.11+, ffmpeg xfade filter, subprocess, dataclasses, enum

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `src/ffmpeg/transitions.py` | **Create** | `TransitionType` enum (52 xfade names + NONE), `TransitionEffect` dataclass, `get_available_transitions()` |
| `src/ffmpeg/composer.py` | **Modify** | New `_probe_duration()`, `_compose_with_transitions()` methods; updated `compose()` signature with `transitions` parameter |
| `tests/conftest.py` | **Create** | Shared test helpers: `make_clip()`, `ffprobe_info()`, `requires_ffmpeg` marker |
| `tests/test_transitions.py` | **Create** | All transition-related tests (unit + integration) |
| `tests/test_composer.py` | **Modify** | Remove duplicated helpers, import from conftest |
| `docs/ARCHITECTURE.md` | **Modify** | Update ffmpeg module docs |
| `docs/adr/002-xfade-two-pass.md` | **Create** | ADR for two-pass xfade approach |

---

## Chunk 1: Data Types + Validation

### Task 0: Extract shared test helpers to conftest.py

**Files:**
- Create: `tests/conftest.py`
- Modify: `tests/test_composer.py`

- [ ] **Step 1: Create tests/conftest.py with shared helpers**

```python
# tests/conftest.py
import json
import shutil
import subprocess as sp
from pathlib import Path

import pytest

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)


def make_clip(path: Path, color: str, duration: int = 2, audio: bool = True) -> Path:
    """Generate a dummy clip using ffmpeg lavfi."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s=640x480:d={duration}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    cmd += ["-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    cmd.append(str(path))
    result = sp.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Failed to create dummy clip: {result.stderr}"
    return path


def ffprobe_info(path: Path) -> dict:
    """Get duration, width, height from ffprobe."""
    result = sp.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"ffprobe failed: {result.stderr}"
    return json.loads(result.stdout)
```

- [ ] **Step 2: Update tests/test_composer.py to use shared helpers**

Replace the local `_make_clip`, `_ffprobe_info`, and `requires_ffmpeg` with imports:

```python
# At top of tests/test_composer.py, replace:
#   requires_ffmpeg = pytest.mark.skipif(...)
#   def make_clip(...): ...
#   def ffprobe_info(...): ...
# With:
from tests.conftest import requires_ffmpeg, make_clip, ffprobe_info
```

Update all references: `_make_clip` → `make_clip`, `_ffprobe_info` → `ffprobe_info`.

- [ ] **Step 3: Run existing tests to verify no regressions**

```bash
poetry run pytest tests/test_composer.py -v
```

Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add tests/conftest.py tests/test_composer.py
git commit -m "refactor: extract shared test helpers to conftest"
```

---

### Task 1: TransitionType enum + TransitionEffect dataclass

**Files:**
- Create: `src/ffmpeg/transitions.py`
- Create: `tests/test_transitions.py`

- [ ] **Step 1: Write failing tests for TransitionType and TransitionEffect**

```python
# tests/test_transitions.py
import pytest
from src.ffmpeg.transitions import TransitionType, TransitionEffect, get_available_transitions


class TestTransitionType:
    def test_has_none(self):
        assert TransitionType.NONE.value == "none"

    def test_has_dissolve(self):
        assert TransitionType.DISSOLVE.value == "dissolve"

    def test_has_fade(self):
        assert TransitionType.FADE.value == "fade"

    def test_total_count(self):
        """52 xfade transitions + NONE = 53 enum members."""
        assert len(TransitionType) == 53

    def test_all_values_are_lowercase_strings(self):
        for member in TransitionType:
            assert member.value == member.value.lower()
            assert isinstance(member.value, str)


class TestTransitionEffect:
    def test_defaults(self):
        effect = TransitionEffect()
        assert effect.name == TransitionType.DISSOLVE
        assert effect.duration == 0.5

    def test_custom_values(self):
        effect = TransitionEffect(name=TransitionType.FADE, duration=1.0)
        assert effect.name == TransitionType.FADE
        assert effect.duration == 1.0

    def test_duration_too_low(self):
        with pytest.raises(ValueError, match="0.1.*2.0"):
            TransitionEffect(duration=0.05)

    def test_duration_too_high(self):
        with pytest.raises(ValueError, match="0.1.*2.0"):
            TransitionEffect(duration=3.0)

    def test_name_from_string(self):
        effect = TransitionEffect(name="dissolve")
        assert effect.name == TransitionType.DISSOLVE

    def test_invalid_name_string(self):
        with pytest.raises(ValueError):
            TransitionEffect(name="not_a_transition")


class TestGetAvailableTransitions:
    def test_returns_list_of_strings(self):
        result = get_available_transitions()
        assert isinstance(result, list)
        assert all(isinstance(t, str) for t in result)

    def test_excludes_none(self):
        result = get_available_transitions()
        assert "none" not in result

    def test_count(self):
        """52 real xfade transitions (no NONE)."""
        assert len(get_available_transitions()) == 52

    def test_contains_known_transitions(self):
        result = get_available_transitions()
        for name in ["dissolve", "fade", "wipeleft", "circleopen", "radial"]:
            assert name in result
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
poetry run pytest tests/test_transitions.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'src.ffmpeg.transitions'`

- [ ] **Step 3: Implement TransitionType, TransitionEffect, get_available_transitions**

```python
# src/ffmpeg/transitions.py
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TransitionType(str, Enum):
    """All ffmpeg xfade transition types plus NONE (hard cut)."""

    # Special
    NONE = "none"

    # Fades
    FADE = "fade"
    FADEBLACK = "fadeblack"
    FADEWHITE = "fadewhite"
    FADEGRAYS = "fadegrays"
    DISSOLVE = "dissolve"

    # Wipes (directional)
    WIPELEFT = "wipeleft"
    WIPERIGHT = "wiperight"
    WIPEUP = "wipeup"
    WIPEDOWN = "wipedown"
    WIPETL = "wipetl"
    WIPETR = "wipetr"
    WIPEBL = "wipebl"
    WIPEBR = "wipebr"

    # Slides
    SLIDELEFT = "slideleft"
    SLIDERIGHT = "slideright"
    SLIDEUP = "slideup"
    SLIDEDOWN = "slidedown"

    # Smooth (blur-slide)
    SMOOTHLEFT = "smoothleft"
    SMOOTHRIGHT = "smoothright"
    SMOOTHUP = "smoothup"
    SMOOTHDOWN = "smoothdown"

    # Cover
    COVERLEFT = "coverleft"
    COVERRIGHT = "coverright"
    COVERUP = "coverup"
    COVERDOWN = "coverdown"

    # Reveal
    REVEALLEFT = "revealleft"
    REVEALRIGHT = "revealright"
    REVEALUP = "revealup"
    REVEALDOWN = "revealdown"

    # Geometric
    CIRCLECROP = "circlecrop"
    RECTCROP = "rectcrop"
    CIRCLEOPEN = "circleopen"
    CIRCLECLOSE = "circleclose"
    VERTOPEN = "vertopen"
    VERTCLOSE = "vertclose"
    HORZOPEN = "horzopen"
    HORZCLOSE = "horzclose"
    DIAGTL = "diagtl"
    DIAGTR = "diagtr"
    DIAGBL = "diagbl"
    DIAGBR = "diagbr"
    RADIAL = "radial"
    DISTANCE = "distance"

    # Slices
    HLSLICE = "hlslice"
    HRSLICE = "hrslice"
    VUSLICE = "vuslice"
    VDSLICE = "vdslice"

    # Other
    HBLUR = "hblur"
    PIXELIZE = "pixelize"
    SQUEEZEH = "squeezeh"
    SQUEEZEV = "squeezev"
    ZOOMIN = "zoomin"


@dataclass
class TransitionEffect:
    """A transition effect to apply between two clips."""

    name: TransitionType = TransitionType.DISSOLVE
    duration: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.name, str):
            self.name = TransitionType(self.name)
        if not 0.1 <= self.duration <= 2.0:
            raise ValueError(
                f"Transition duration must be between 0.1 and 2.0 seconds, "
                f"got {self.duration}"
            )


def get_available_transitions() -> list[str]:
    """Return all real xfade transition names (excludes NONE)."""
    return [t.value for t in TransitionType if t != TransitionType.NONE]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
poetry run pytest tests/test_transitions.py -v
```

Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/transitions.py tests/test_transitions.py
git commit -m "feat: add TransitionType enum + TransitionEffect dataclass"
```

---

### Task 2: Transition validation in compose()

**Files:**
- Modify: `src/ffmpeg/composer.py:1-5` (imports), `src/ffmpeg/composer.py:15-44` (compose method)
- Test: `tests/test_transitions.py`

- [ ] **Step 1: Write failing tests for transition validation**

Append to `tests/test_transitions.py`:

```python
from pathlib import Path
from src.ffmpeg.composer import VideoComposer
from tests.conftest import requires_ffmpeg, make_clip

composer = VideoComposer()


@pytest.fixture
def three_clips(tmp_path) -> list[Path]:
    """3 clips, 2s each, different colors."""
    colors = ["red", "green", "blue"]
    return [make_clip(tmp_path / f"clip_{c}.mp4", c) for c in colors]


class TestTransitionValidation:
    @requires_ffmpeg
    def test_wrong_transition_count(self, three_clips, tmp_path):
        output = tmp_path / "out.mp4"
        # 3 clips need 2 transitions, providing 1
        with pytest.raises(ValueError, match="Expected 2 transitions, got 1"):
            composer.compose(
                three_clips, output,
                transitions=[TransitionEffect()],
            )

    @requires_ffmpeg
    def test_transition_duration_too_long(self, tmp_path):
        """Use 1s clips so a 1.5s transition clearly exceeds clip duration."""
        clips = [
            make_clip(tmp_path / f"clip_{c}.mp4", c, duration=1)
            for c in ["red", "green", "blue"]
        ]
        output = tmp_path / "out.mp4"
        with pytest.raises(ValueError, match="duration.*>=.*clip"):
            composer.compose(
                clips, output,
                transitions=[
                    TransitionEffect(duration=1.5),
                    TransitionEffect(duration=0.5),
                ],
            )

    @requires_ffmpeg
    def test_single_clip_ignores_transitions(self, tmp_path):
        """Single clip: transitions parameter is ignored, no error."""
        clip = make_clip(tmp_path / "clip.mp4", "red")
        output = tmp_path / "out.mp4"
        result = composer.compose(
            [clip], output,
            transitions=TransitionEffect(),
        )
        assert result.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
poetry run pytest tests/test_transitions.py::TestTransitionValidation -v
```

Expected: FAIL — `compose() got an unexpected keyword argument 'transitions'`

- [ ] **Step 3: Add _probe_duration and update compose() signature**

In `src/ffmpeg/composer.py`, add import at top:

```python
from src.ffmpeg.transitions import TransitionEffect, TransitionType
```

Add `_probe_duration` method to `VideoComposer`:

```python
def _probe_duration(self, clip: Path) -> float:
    """Get clip duration in seconds via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", str(clip),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {clip}: {result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])
```

Update `compose()` signature and add validation/routing:

```python
def compose(
    self,
    clips: list[Path],
    output: Path,
    resolution: tuple[int, int] = (1080, 1920),
    transitions: list[TransitionEffect] | TransitionEffect | None = None,
) -> Path:
    start = time.monotonic()
    self._check_ffmpeg()
    self._validate_clips(clips)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Normalize transitions list
    use_transitions = transitions is not None and len(clips) > 1
    if use_transitions:
        if isinstance(transitions, TransitionEffect):
            transitions = [transitions] * (len(clips) - 1)
        if len(transitions) != len(clips) - 1:
            raise ValueError(
                f"Expected {len(clips) - 1} transitions, got {len(transitions)}"
            )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        normalized = []
        total = len(clips)
        for i, clip in enumerate(clips):
            norm_path = self._normalize_clip(clip, tmp, i, total, resolution)
            normalized.append(norm_path)

        if use_transitions:
            self._compose_with_transitions(normalized, transitions, output)
        else:
            self._concat(normalized, output)

    elapsed = time.monotonic() - start
    logger.info("Composed %d clips in %.1fs -> %s", len(clips), elapsed, output)
    return output
```

Add a stub for `_compose_with_transitions` (so validation tests pass without full implementation):

```python
def _compose_with_transitions(
    self,
    normalized_clips: list[Path],
    transitions: list[TransitionEffect],
    output: Path,
) -> None:
    """Compose clips with xfade transitions via filter_complex."""
    # Validate transition durations against clip durations
    durations = [self._probe_duration(c) for c in normalized_clips]
    for i, trans in enumerate(transitions):
        if trans.name != TransitionType.NONE:
            min_adj = min(durations[i], durations[i + 1])
            if trans.duration >= min_adj:
                raise ValueError(
                    f"Transition {i} duration ({trans.duration}s) >= "
                    f"shortest adjacent clip ({min_adj:.1f}s)"
                )

    raise NotImplementedError("xfade composition not yet implemented")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
poetry run pytest tests/test_transitions.py::TestTransitionValidation -v -k "not single_effect_broadcast"
```

Expected: `test_wrong_transition_count` PASS, `test_transition_duration_too_long` PASS, `test_single_clip_ignores_transitions` PASS. Skip `single_effect_broadcast` — it needs full implementation.

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/composer.py tests/test_transitions.py
git commit -m "feat: add transition validation to compose()"
```

---

## Chunk 2: xfade Implementation + Integration Tests

### Task 3: xfade filter_complex builder + _compose_with_transitions

**Files:**
- Modify: `src/ffmpeg/composer.py` (replace `_compose_with_transitions` stub)

- [ ] **Step 1: Write failing integration test for uniform transition**

Append to `tests/test_transitions.py` (add `ffprobe_info` to the existing conftest import at the top):

```python
# Update the import at top of file to:
from tests.conftest import requires_ffmpeg, make_clip, ffprobe_info


class TestTransitionIntegration:
    @requires_ffmpeg
    def test_uniform_dissolve(self, three_clips, tmp_path):
        """3 clips x 2s, dissolve 0.5s between each → ~5.0s output."""
        output = tmp_path / "out.mp4"
        result = composer.compose(
            three_clips, output,
            transitions=TransitionEffect(
                name=TransitionType.DISSOLVE, duration=0.5,
            ),
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 - 2*0.5 = 5.0s, allow ±0.5s tolerance
        assert 4.5 <= duration <= 5.5, f"Expected ~5.0s, got {duration}s"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
poetry run pytest tests/test_transitions.py::TestTransitionIntegration::test_uniform_dissolve -v
```

Expected: FAIL — `NotImplementedError: xfade composition not yet implemented`

- [ ] **Step 3: Implement _compose_with_transitions**

Replace the stub in `src/ffmpeg/composer.py`:

```python
def _compose_with_transitions(
    self,
    normalized_clips: list[Path],
    transitions: list[TransitionEffect],
    output: Path,
) -> None:
    """Compose clips with xfade transitions via filter_complex."""
    durations = [self._probe_duration(c) for c in normalized_clips]

    # Validate transition durations against clip durations
    for i, trans in enumerate(transitions):
        if trans.name != TransitionType.NONE:
            min_adj = min(durations[i], durations[i + 1])
            if trans.duration >= min_adj:
                raise ValueError(
                    f"Transition {i} duration ({trans.duration}s) >= "
                    f"shortest adjacent clip ({min_adj:.1f}s)"
                )

    # Build filter_complex
    n = len(normalized_clips)
    filter_parts = []

    # Set consistent timebase on each input
    for i in range(n):
        filter_parts.append(f"[{i}:v]settb=AVTB[v{i}]")

    # Chain xfade / concat filters
    prev_label = "v0"
    current_duration = durations[0]

    for i, trans in enumerate(transitions):
        next_label = f"v{i + 1}"
        is_last = i == len(transitions) - 1
        out_label = "vout" if is_last else f"vx{i}"

        if trans.name == TransitionType.NONE:
            filter_parts.append(
                f"[{prev_label}][{next_label}]concat=n=2:v=1:a=0[{out_label}]"
            )
            current_duration += durations[i + 1]
            logger.info("Hard cut between clip %d and %d", i, i + 1)
        else:
            offset = current_duration - trans.duration
            filter_parts.append(
                f"[{prev_label}][{next_label}]xfade=transition={trans.name.value}:"
                f"duration={trans.duration}:offset={offset:.3f}[{out_label}]"
            )
            current_duration += durations[i + 1] - trans.duration
            logger.info(
                "Applying %s (%.1fs) between clip %d and %d",
                trans.name.value, trans.duration, i, i + 1,
            )

        prev_label = out_label

    filter_str = ";".join(filter_parts)

    # Build ffmpeg command
    cmd = ["ffmpeg", "-y"]
    for clip in normalized_clips:
        cmd += ["-i", str(clip)]
    cmd += [
        "-filter_complex", filter_str,
        "-map", f"[{prev_label}]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-an",
        str(output),
    ]

    logger.info("Running xfade composition: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg xfade failed: {result.stderr}")
```

- [ ] **Step 4: Run test to verify it passes**

```bash
poetry run pytest tests/test_transitions.py::TestTransitionIntegration::test_uniform_dissolve -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/composer.py
git commit -m "feat: implement xfade filter_complex composition"
```

---

### Task 4: Remaining integration tests

**Files:**
- Modify: `tests/test_transitions.py`

- [ ] **Step 1: Write remaining integration tests**

Append to `TestTransitionIntegration` in `tests/test_transitions.py`:

```python
    @requires_ffmpeg
    def test_per_pair_transitions(self, three_clips, tmp_path):
        """Different transitions per pair."""
        output = tmp_path / "out.mp4"
        result = composer.compose(
            three_clips, output,
            transitions=[
                TransitionEffect(name=TransitionType.WIPELEFT, duration=0.5),
                TransitionEffect(name=TransitionType.FADEBLACK, duration=0.3),
            ],
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 - 0.5 - 0.3 = 5.2s, allow ±0.5s tolerance
        assert 4.7 <= duration <= 5.7, f"Expected ~5.2s, got {duration}s"

    @requires_ffmpeg
    def test_none_mixed_with_real(self, tmp_path):
        """[dissolve, NONE] for 3 clips → ~5.5s (only one transition eats time)."""
        clips = [
            make_clip(tmp_path / f"clip_{c}.mp4", c)
            for c in ["red", "green", "blue"]
        ]
        output = tmp_path / "out.mp4"
        result = composer.compose(
            clips, output,
            transitions=[
                TransitionEffect(name=TransitionType.DISSOLVE, duration=0.5),
                TransitionEffect(name=TransitionType.NONE, duration=0.5),
            ],
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 - 0.5 = 5.5s (NONE doesn't eat time), allow ±0.5s
        assert 5.0 <= duration <= 6.0, f"Expected ~5.5s, got {duration}s"

    @requires_ffmpeg
    def test_backward_compat_no_transitions(self, three_clips, tmp_path):
        """transitions=None uses concat demuxer (hard cuts) — backward compat."""
        output = tmp_path / "out.mp4"
        result = composer.compose(three_clips, output, transitions=None)
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 = 6.0s, allow ±0.5s
        assert 5.5 <= duration <= 6.5, f"Expected ~6.0s, got {duration}s"
        # Should have audio (concat preserves audio)
        stream_types = {s["codec_type"] for s in info["streams"]}
        assert "audio" in stream_types

    @requires_ffmpeg
    def test_transition_output_has_no_audio(self, three_clips, tmp_path):
        """Transition path strips audio (pipeline overlays TTS)."""
        output = tmp_path / "out.mp4"
        composer.compose(
            three_clips, output,
            transitions=TransitionEffect(duration=0.5),
        )
        info = ffprobe_info(output)
        stream_types = {s["codec_type"] for s in info["streams"]}
        assert "audio" not in stream_types
```

- [ ] **Step 2: Run all transition tests**

```bash
poetry run pytest tests/test_transitions.py -v
```

Expected: All PASS

- [ ] **Step 3: Also run existing composer tests to verify backward compat**

```bash
poetry run pytest tests/test_composer.py -v
```

Expected: All PASS (no regressions)

- [ ] **Step 4: Commit**

```bash
git add tests/test_transitions.py
git commit -m "test: add transition integration tests"
```

---

## Chunk 3: Documentation

### Task 5: Update ARCHITECTURE.md + create ADR

**Files:**
- Modify: `docs/ARCHITECTURE.md`
- Create: `docs/adr/002-xfade-two-pass.md`
- Modify: `docs/adr/README.md`

- [ ] **Step 1: Update ffmpeg section in ARCHITECTURE.md**

Replace the ffmpeg module section (`### ffmpeg`) with:

```markdown
### ffmpeg

- **Path:** `src/ffmpeg/`
- **Status:** Implemented
- **Purpose:** Video composition — normalizing clips to a target resolution and frame rate, then combining them via hard-cut concatenation or xfade transitions.
- **Key classes:**
  - `VideoComposer` — Main class. `compose(clips, output, resolution, transitions)` normalizes each clip, then either concatenates (hard cuts) or applies xfade transitions between them.
  - `TransitionType` — Enum of all 52 built-in ffmpeg xfade transitions plus `NONE` (hard cut).
  - `TransitionEffect` — Dataclass: `name` (TransitionType) + `duration` (0.1–2.0s).
  - `get_available_transitions()` — Returns list of xfade transition name strings (for UI dropdowns).
- **Normalization pipeline:** For each input clip: `fps=30` → `scale` (fit inside target) → `pad` (letterbox/pillarbox) → `libx264`/`aac`. Clips without audio get silent track injected. All normalized to `yuv420p`.
- **Transition pipeline:** After normalization, builds an ffmpeg `filter_complex` chain: `settb=AVTB` on each input → pairwise `xfade` (or `concat` for NONE) filters. Audio is stripped (`-an`) — the pipeline overlays TTS voiceover later. See [ADR-002](adr/002-xfade-two-pass.md).
- **Notes:** Uses `subprocess.run` directly. See [ADR-001](adr/001-subprocess-over-ffmpeg-python.md).
```

Also update the Key Files table to add:

```markdown
| `src/ffmpeg/transitions.py` | TransitionType enum, TransitionEffect dataclass |
| `tests/test_transitions.py` | Tests for transition effects (unit + integration) |
```

Also update Current coverage section to add:

```markdown
- `src/ffmpeg/transitions.py` — covered by `tests/test_transitions.py`:
  - Unit: enum member count, dataclass defaults, duration validation, string conversion.
  - Integration: uniform transition, per-pair transitions, NONE mixed, backward compat, audio stripping.
```

- [ ] **Step 2: Create ADR-002**

```markdown
# ADR-002: Two-pass approach for xfade transitions

**Status:** Accepted

**Date:** 2026-03-16

**Context:** VideoComposer needs to support xfade transitions between clips. The xfade filter requires inputs with identical timebase, frame rate, and resolution. Two approaches exist: (1) embed normalization in a single massive filter_complex, or (2) normalize clips to temp files first, then build an xfade-only filter_complex.

**Decision:** Use a two-pass approach: first normalize each clip to a temp file (reusing existing `_normalize_clip`), then build a `filter_complex` chain of `xfade`/`concat` filters on the normalized files. Audio is always stripped in the transition path (`-an`) because the pipeline overlays TTS voiceover later.

**Consequences:**

- Reuses existing normalization code — no duplication.
- Each ffmpeg invocation is simpler and easier to debug (the logged command is shorter and reproducible).
- Temp files consume disk space temporarily (~2x input size), acceptable for our clip sizes.
- Two ffmpeg invocations per composition instead of one — marginal performance cost vs. much simpler code.
- When `transitions=None`, the original concat-demuxer path is used unchanged (full backward compatibility).
```

- [ ] **Step 3: Update ADR index**

Add to `docs/adr/README.md`:

```markdown
| [ADR-002](002-xfade-two-pass.md) | Two-pass approach for xfade transitions |
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md docs/adr/002-xfade-two-pass.md docs/adr/README.md
git commit -m "docs: add transition architecture + ADR-002"
```

---

## Summary

| Task | What | Estimated steps |
|---|---|---|
| 0 | Extract shared test helpers to conftest.py | 4 |
| 1 | TransitionType + TransitionEffect + tests | 5 |
| 2 | Validation in compose() + _probe_duration | 5 |
| 3 | xfade filter_complex builder | 5 |
| 4 | Integration tests | 4 |
| 5 | ARCHITECTURE.md + ADR-002 | 4 |

**Total expected output duration formula:**
`total = sum(clip_durations) - sum(non_NONE_transition_durations)`
