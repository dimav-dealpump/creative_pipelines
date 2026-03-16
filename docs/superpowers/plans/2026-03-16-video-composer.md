# VideoComposer Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a `VideoComposer` class that normalizes and concatenates video clips using ffmpeg subprocess calls.

**Architecture:** Stateless class with a single public `compose()` method and private helpers for validation, normalization, probing, and concatenation. All ffmpeg interaction via `subprocess.run`. Temp files managed by `tempfile.TemporaryDirectory`.

**Tech Stack:** Python 3.11+, subprocess (ffmpeg/ffprobe CLI), pathlib, tempfile, logging, pytest

**Spec:** `docs/superpowers/specs/2026-03-16-video-composer-design.md`

---

## File Structure

| File | Responsibility |
|------|---------------|
| `src/ffmpeg/composer.py` | `VideoComposer` class — all normalization, probing, and concatenation logic |
| `tests/test_composer.py` | Integration tests (require ffmpeg) + unit test for ffmpeg-not-found |

---

## Chunk 1: Core Implementation

### Task 1: Validation and ffmpeg check — tests first

**Files:**
- Create: `tests/test_composer.py`
- Create: `src/ffmpeg/composer.py`

- [ ] **Step 1: Write the failing tests for validation and ffmpeg check**

In `tests/test_composer.py`:

```python
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from src.ffmpeg.composer import VideoComposer

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)

composer = VideoComposer()


@requires_ffmpeg
def test_compose_empty_list(tmp_path):
    output = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match="No clips provided"):
        composer.compose([], output)


@requires_ffmpeg
def test_compose_missing_clip(tmp_path):
    output = tmp_path / "out.mp4"
    missing = tmp_path / "nonexistent.mp4"
    with pytest.raises(FileNotFoundError, match="Clip not found"):
        composer.compose([missing], output)


# This test does NOT need ffmpeg installed — it mocks shutil.which
def test_check_ffmpeg_not_found():
    with patch("src.ffmpeg.composer.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="ffmpeg not found"):
            composer.compose([Path("/fake/clip.mp4")], Path("/fake/out.mp4"))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_composer.py -v`
Expected: FAIL — `ModuleNotFoundError` because `src.ffmpeg.composer` doesn't exist yet.

- [ ] **Step 3: Write minimal VideoComposer with validation and ffmpeg check**

In `src/ffmpeg/composer.py`:

```python
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class VideoComposer:
    def compose(
        self,
        clips: list[Path],
        output: Path,
        resolution: tuple[int, int] = (1080, 1920),
    ) -> Path:
        """Merge clips into a single video at the target resolution.

        Resolution is (width, height) — default is 1080x1920 (portrait/vertical).
        Creates output parent directories if they don't exist.
        Overwrites output file if it already exists.
        Returns the output path.
        """
        start = time.monotonic()
        self._check_ffmpeg()
        self._validate_clips(clips)
        output.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            normalized = []
            total = len(clips)
            for i, clip in enumerate(clips):
                norm_path = self._normalize_clip(clip, tmp, i, total, resolution)
                normalized.append(norm_path)
            self._concat(normalized, output)

        elapsed = time.monotonic() - start
        logger.info("Composed %d clips in %.1fs -> %s", len(clips), elapsed, output)
        return output

    def _check_ffmpeg(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "ffmpeg not found. Install it with: brew install ffmpeg"
            )

    def _validate_clips(self, clips: list[Path]) -> None:
        if not clips:
            raise ValueError("No clips provided")
        for clip in clips:
            if not clip.exists():
                raise FileNotFoundError(f"Clip not found: {clip}")

    def _probe_has_audio(self, clip: Path) -> bool:
        raise NotImplementedError

    def _normalize_clip(
        self, clip: Path, target_dir: Path, index: int, total: int,
        resolution: tuple[int, int],
    ) -> Path:
        raise NotImplementedError

    def _concat(self, normalized_clips: list[Path], output: Path) -> None:
        raise NotImplementedError
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_composer.py -v -k "empty or missing or ffmpeg_not_found"`
Expected: 3 PASSED (or skipped if no ffmpeg for the first two, but the mock test should pass regardless).

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/composer.py tests/test_composer.py
git commit -m "feat: add VideoComposer skeleton with validation and ffmpeg check"
```

---

### Task 2: ffprobe audio detection

**Files:**
- Modify: `src/ffmpeg/composer.py` — implement `_probe_has_audio`

- [ ] **Step 1: Implement `_probe_has_audio`**

Replace the `_probe_has_audio` stub in `src/ffmpeg/composer.py`:

```python
def _probe_has_audio(self, clip: Path) -> bool:
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams", str(clip),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {clip}: {result.stderr}")
    data = json.loads(result.stdout)
    return any(s.get("codec_type") == "audio" for s in data.get("streams", []))
```

- [ ] **Step 2: Commit**

```bash
git add src/ffmpeg/composer.py
git commit -m "feat: implement ffprobe audio stream detection"
```

---

### Task 3: Clip normalization

**Files:**
- Modify: `src/ffmpeg/composer.py` — implement `_normalize_clip`

- [ ] **Step 1: Implement `_normalize_clip`**

Replace the `_normalize_clip` stub in `src/ffmpeg/composer.py`:

```python
def _normalize_clip(
    self, clip: Path, target_dir: Path, index: int, total: int,
    resolution: tuple[int, int],
) -> Path:
    start = time.monotonic()
    w, h = resolution
    out_path = target_dir / f"clip_{index:03d}.mp4"

    has_audio = self._probe_has_audio(clip)

    # Build ffmpeg command
    cmd = ["ffmpeg", "-y", "-i", str(clip)]

    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]

    # Video filter chain: fps -> scale -> pad
    vf = (
        f"fps=30,"
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    )
    cmd += ["-vf", vf]

    # Video codec
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p"]

    # Audio codec
    cmd += ["-c:a", "aac", "-ar", "44100", "-ac", "2"]

    if not has_audio:
        cmd += ["-shortest"]

    cmd.append(str(out_path))

    logger.info("Normalizing clip %d/%d: %s", index + 1, total, clip)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg normalization failed for {clip}: {result.stderr}")

    elapsed = time.monotonic() - start
    logger.info("Normalized clip %d/%d in %.1fs", index + 1, total, elapsed)
    return out_path
```

- [ ] **Step 2: Commit**

```bash
git add src/ffmpeg/composer.py
git commit -m "feat: implement clip normalization with scale/pad/audio"
```

---

### Task 4: Concatenation

**Files:**
- Modify: `src/ffmpeg/composer.py` — implement `_concat`

- [ ] **Step 1: Implement `_concat`**

Replace the `_concat` stub in `src/ffmpeg/composer.py`:

```python
def _concat(self, normalized_clips: list[Path], output: Path) -> None:
    concat_file = normalized_clips[0].parent / "concat.txt"
    with open(concat_file, "w") as f:
        for clip in normalized_clips:
            f.write(f"file '{clip}'\n")

    logger.info("Concatenating %d clips -> %s", len(normalized_clips), output)
    start = time.monotonic()
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_file),
            "-c", "copy",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed: {result.stderr}")

    elapsed = time.monotonic() - start
    logger.info("Concatenated in %.1fs", elapsed)
```

- [ ] **Step 2: Commit**

```bash
git add src/ffmpeg/composer.py
git commit -m "feat: implement concat demuxer merge"
```

---

## Chunk 2: Integration Tests

### Task 5: Test fixtures — dummy clip generation

**Files:**
- Modify: `tests/test_composer.py` — add fixtures

- [ ] **Step 1: Add fixtures to `tests/test_composer.py`**

Add after the `composer = VideoComposer()` line:

```python
import subprocess as sp


def _make_clip(path: Path, color: str, duration: int = 2, audio: bool = True) -> Path:
    """Generate a dummy clip using ffmpeg lavfi."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s=640x480:d={duration}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo"]
    cmd += ["-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    cmd.append(str(path))
    result = sp.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Failed to create dummy clip: {result.stderr}"
    return path


@pytest.fixture
def dummy_clips(tmp_path) -> list[Path]:
    colors = ["red", "green", "blue"]
    return [_make_clip(tmp_path / f"clip_{c}.mp4", c) for c in colors]


@pytest.fixture
def dummy_clip_no_audio(tmp_path) -> Path:
    return _make_clip(tmp_path / "clip_silent.mp4", "yellow", audio=False)
```

- [ ] **Step 2: Commit**

```bash
git add tests/test_composer.py
git commit -m "test: add dummy clip generation fixtures"
```

---

### Task 6: Integration test — merge clips

**Files:**
- Modify: `tests/test_composer.py` — add `test_compose_merges_clips`

- [ ] **Step 1: Add the integration test**

Add to `tests/test_composer.py`:

```python
@requires_ffmpeg
def test_compose_merges_clips(dummy_clips, tmp_path):
    ...  # shown below
```

Add the helper and test:

```python
def _ffprobe_info(path: Path) -> dict:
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
    import json
    return json.loads(result.stdout)


@requires_ffmpeg
def test_compose_merges_clips(dummy_clips, tmp_path):
    output = tmp_path / "output" / "merged.mp4"
    result = composer.compose(dummy_clips, output)

    assert result == output
    assert output.exists()

    info = _ffprobe_info(output)

    # Check duration (~6s for 3x 2s clips)
    duration = float(info["format"]["duration"])
    assert 5.5 <= duration <= 6.5, f"Expected ~6s, got {duration}s"

    # Check resolution matches target (1080x1920)
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert int(video_stream["width"]) == 1080
    assert int(video_stream["height"]) == 1920
```

- [ ] **Step 2: Run to verify it passes**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_composer.py::test_compose_merges_clips -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_composer.py
git commit -m "test: add integration test for clip merging with duration/resolution checks"
```

---

### Task 7: Test — clip without audio

**Files:**
- Modify: `tests/test_composer.py` — add `test_compose_clip_without_audio`

- [ ] **Step 1: Add the test**

Add to `tests/test_composer.py`:

```python
@requires_ffmpeg
def test_compose_clip_without_audio(dummy_clip_no_audio, tmp_path):
    output = tmp_path / "output" / "silent_merged.mp4"
    result = composer.compose([dummy_clip_no_audio], output)

    assert result == output
    assert output.exists()

    info = _ffprobe_info(output)
    stream_types = {s["codec_type"] for s in info["streams"]}
    assert "video" in stream_types
    assert "audio" in stream_types, "Expected silent audio track to be injected"
```

- [ ] **Step 2: Run to verify it passes**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_composer.py::test_compose_clip_without_audio -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_composer.py
git commit -m "test: add test for silent audio injection on clips without audio"
```

---

### Task 8: Run full test suite and verify

- [ ] **Step 1: Run all tests**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_composer.py -v`
Expected: All 5 tests PASS (or appropriately skipped if no ffmpeg).

- [ ] **Step 2: Final commit if any cleanup needed**

```bash
git add src/ffmpeg/composer.py tests/test_composer.py
git commit -m "chore: final cleanup for VideoComposer implementation"
```
