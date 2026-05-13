# SMM format-2 Workstream 3 (splice + matte) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up `src/smm/format2/splice.py` (the `splice_name_clip()` ffmpeg pass that inserts a HeyGen-regenerated short name clip into the recorded speaker template inside the budget window `[3.62, 7.08)`, padding with frame-freeze + silence so cues 3–7 stay at their original SRT timestamps) and `src/smm/format2/matte_cache.py` (the `matte_template()` wrapper around `smm.source_prep.matte.matte_speaker` keyed by `sha256(template_bytes)[:12].mov` so re-runs skip the slow RVM pass). Both are pure building blocks that WS5's orchestrator + compositor will consume directly.

**Architecture:** Two new modules under `src/smm/format2/`:
- `splice.py` (~180 LOC) — `splice_name_clip(template, name_clip, output_path, *, run_dir)`, helpers `_probe_clip_duration()` and `SpliceBudget` (named tuple with `start=3.62`, `end=7.08`, `max_clip_dur=3.46`), and `Format2SpliceError`. Single ffmpeg `filter_complex` pass with `trim`/`atrim`/`concat` + `tpad`/`apad` for the freeze + silence tail. No intermediate files (ADR-001 compliance + format-1 convention).
- `matte_cache.py` (~110 LOC) — `matte_template(template, *, cache_dir=None) -> Path` + `template_sha()` + `Format2MatteError`. Computes `sha256(template.read_bytes())`, returns cached `<cache>/<sha[:12]>.mov` on hit, otherwise delegates to `smm.source_prep.matte.matte_speaker` (atomic-writes the result, the helper already does `.tmp + rename` internally) then re-validates and returns the cached path. Lazy import of torch via `matte_speaker`.

Both modules raise their own `RuntimeError` subclass (`Format2SpliceError`, `Format2MatteError`). WS5 will wrap both in `Format2Error("splice"|"matte", run_dir, cause)` at the orchestrator boundary.

**Tech Stack:** Python 3.11, dataclasses, `hashlib.sha256`, `subprocess.run` (argv lists; never `ffmpeg-python` per ADR-001), `os.replace` for atomic writes. Reuses `smm.source_prep.matte.matte_speaker` (RVM mobilenetv3 model loaded via `torch.hub`). No new third-party dependencies.

**Spec:** `docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md` (§"Splice rule (stage D)" lines 166–174, §"Asset contracts" lines 282–293, §"Manual asset setup" lines 295–304, §"Error handling" lines 306–312).

**Branch:** `smm-format2-ws3-splice`, off `aadb4d2` (WS2 merge commit on local main).

---

## Deliberate divergence from spec

Three divergences flagged so the spec-compliance reviewer does not bounce them:

1. **Error type names.** The spec uses a single umbrella `Format2Error(stage, run_dir, cause)` (lines 306–312). That class lives in WS5; WS3 ships **two peer exceptions** (`Format2SpliceError`, `Format2MatteError`) — modelled on WS2's `Format2PortraitError`, both subclass `RuntimeError`. WS5 will wrap them at the orchestrator boundary. This matches the user-supplied task brief and the precedent set by WS2 (which also ships `Format2PortraitError`, not `Format2Error`).

2. **Spec wording: "clip too long for budget".** Spec line 172 reads `Format2Error("splice", "clip too long for budget")`. The user-supplied task brief specifies the exact message **"name clip too long for splice budget; retry at higher heygen.speed"** so WS5's eventual retry-hint surfacing matches. The plan honors the user brief verbatim — both because the user is the source of truth for the WS5 contract, and because the spec message itself lacks the retry hint the spec also requires ("with suggestion to retry at higher heygen.speed"). The message text is asserted in `test_budget_overflow_raises_with_retry_hint`.

3. **Matte cache key on the template, not the celebrity (already in spec, made explicit here).** Spec line 73 says "Speaker matte is template-scoped, not celebrity-scoped." `matte_template()` therefore takes only `template: Path` (no celebrity name, no run_dir) and writes to a global cache under `assets/smm/format2_matte_cache/<sha[:12]>.mov`. WS5's orchestrator will pass the brief's `template.matte_path` to the compositor and ignore the global cache return value when the brief explicitly overrides; we leave that wiring to WS5. **Mechanical consequence:** spec asset table line 288 says the matte lives at `assets/smm/reel_format_2_speaker_template_matte.mov` while we cache at `assets/smm/format2_matte_cache/<sha[:12]>.mov`. We DO NOT touch `REEL2_TEMPLATE_MATTE` here — it remains the brief default; `matte_template()` returns the cache path and WS5 decides whether to symlink/copy.

4. **`matte_speaker` already has its own short-circuit-if-output-exists logic** at `src/smm/source_prep/matte.py:180-184`. Re-implementing the sha check inside `matte_cache.py` is intentional: (a) the existing short-circuit is keyed on output **path equality**, not content hash, so passing the same template under a different `out` path would rebuild; (b) our cache keys by *template bytes*, so re-recording the template to the same path correctly invalidates. The two layers compose cleanly — outer sha cache catches identical templates, inner path cache catches an already-built output for the same sha.

---

## File structure

**Created**
- `src/smm/format2/splice.py` — `splice_name_clip`, `SpliceBudget`, `_probe_clip_duration`, `Format2SpliceError`.
- `src/smm/format2/matte_cache.py` — `matte_template`, `template_sha`, `Format2MatteError`.
- `tests/test_smm_format2_splice.py` — budget math, ffprobe duration helper, ffmpeg argv shape, success path, budget-overflow error, padding math; one `RUN_FFMPEG=1` smoke at the end.
- `tests/test_smm_format2_matte.py` — sha helper, cache-hit returns immediately, cache-miss delegates to `matte_speaker`, atomic write, error wrapping; one `RUN_FFMPEG=1`-gated smoke.

**Modified**
- `src/smm/paths.py` — append 2 constants: `FORMAT2_MATTE_CACHE_DIR`, `FORMAT2_SPLICE_TMP_DIR` (the latter is the suggested parent for orchestrator-supplied run_dirs; the splice itself writes to its caller-supplied `output_path`, but tests use the constant as a default).
- `src/smm/format2/__init__.py` — re-export the new public surface (raises total names from 17 → 22).
- `tests/test_smm_format2_paths.py` — append 2 assertions for the new constants.

**Out of scope (handled by WS4 / WS5)**
- PIL overlay generation (WS4 — collage / reveal PNGs).
- The orchestrator that wires `matte_template()` + `splice_name_clip()` into stage C / stage D (WS5).
- `Format2Error(stage, run_dir, cause)` umbrella (WS5 introduces it and wraps both `Format2SpliceError` and `Format2MatteError`).
- Symlinking the cached matte to `REEL2_TEMPLATE_MATTE` for the brief-default code path (WS5).

---

## Task 1: `FORMAT2_MATTE_CACHE_DIR` + `FORMAT2_SPLICE_TMP_DIR` path constants + exception skeletons

**Files:**
- Modify: `src/smm/paths.py` (append 2 constants after line 39)
- Modify: `tests/test_smm_format2_paths.py` (append 2 tests)
- Create: `src/smm/format2/splice.py` (exception class + module skeleton)
- Create: `src/smm/format2/matte_cache.py` (exception class + module skeleton)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_paths.py`:

```python


def test_format2_matte_cache_dir_under_assets_smm():
    from smm.paths import FORMAT2_MATTE_CACHE_DIR
    assert FORMAT2_MATTE_CACHE_DIR.is_absolute()
    assert FORMAT2_MATTE_CACHE_DIR.name == "format2_matte_cache"
    assert FORMAT2_MATTE_CACHE_DIR.parent.name == "smm"
    assert PROJECT_ROOT in FORMAT2_MATTE_CACHE_DIR.parents


def test_format2_splice_tmp_dir_under_assets_smm():
    from smm.paths import FORMAT2_SPLICE_TMP_DIR
    assert FORMAT2_SPLICE_TMP_DIR.is_absolute()
    assert FORMAT2_SPLICE_TMP_DIR.name == "format2_splice_tmp"
    assert FORMAT2_SPLICE_TMP_DIR.parent.name == "smm"
```

Create `tests/test_smm_format2_splice.py` (skeleton only — body filled in later tasks):

```python
"""splice_name_clip + Format2SpliceError contract.

Workstream 3 implements the ffmpeg splice that replaces the template's
[3.62, 7.08) name window with a HeyGen-regenerated short clip, padded
to exactly fill the budget. Tests here exercise the math + argv shape
with mocked subprocess; one RUN_FFMPEG=1 smoke at the bottom of the file
exercises a real ffmpeg pass on a tiny lavfi-generated fixture.
"""
from __future__ import annotations

import pytest

from smm.format2.splice import Format2SpliceError, SpliceBudget


def test_format2_splice_error_is_runtime_error():
    assert issubclass(Format2SpliceError, RuntimeError)


def test_splice_budget_default_values_match_spec():
    """Spec §Splice rule: window [3.62, 7.08), max clip 3.46s."""
    b = SpliceBudget.default()
    assert b.start == pytest.approx(3.62, abs=1e-6)
    assert b.end == pytest.approx(7.08, abs=1e-6)
    assert b.max_clip_dur == pytest.approx(3.46, abs=1e-6)
    # Invariant: max_clip_dur == end - start
    assert b.max_clip_dur == pytest.approx(b.end - b.start, abs=1e-6)
```

Create `tests/test_smm_format2_matte.py` (skeleton only):

```python
"""matte_template + Format2MatteError contract.

Workstream 3 wraps smm.source_prep.matte.matte_speaker in a sha256-keyed
cache so re-runs against the same template skip the slow RVM ML step.
Tests mock matte_speaker for the cache-hit / cache-miss branches; one
RUN_FFMPEG=1-gated smoke exercises a real RVM pass.
"""
from __future__ import annotations

from smm.format2.matte_cache import Format2MatteError


def test_format2_matte_error_is_runtime_error():
    assert issubclass(Format2MatteError, RuntimeError)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_paths.py tests/test_smm_format2_splice.py tests/test_smm_format2_matte.py -v`
Expected: FAIL — `ImportError: cannot import name 'FORMAT2_MATTE_CACHE_DIR' from 'smm.paths'` (and similar for the splice / matte modules).

- [ ] **Step 3: Append path constants to `src/smm/paths.py`**

Append after the `FORMAT2_PORTRAITS_CACHE_DIR` block (after current line 39):

```python

# Format-2 matte cache (workstream 3). One ProRes 4444 MOV with alpha per
# template, keyed by sha256(template_bytes)[:12]. Gitignored on disk;
# rebuilds on first run via RVM mobilenetv3 (slow — multiple minutes for
# a 22 MB template on CPU). Lives separately from REEL2_TEMPLATE_MATTE
# (the brief default) so callers can opt into content-hash invalidation
# without touching the brief default path.
FORMAT2_MATTE_CACHE_DIR = ASSETS / "smm" / "format2_matte_cache"

# Format-2 splice tmp dir (workstream 3). Default parent for orchestrator-
# supplied run_dirs when the caller does not provide one. The splice
# itself writes to the caller-supplied output_path; this constant is the
# documented default landing pad. Gitignored.
FORMAT2_SPLICE_TMP_DIR = ASSETS / "smm" / "format2_splice_tmp"
```

- [ ] **Step 4: Create `src/smm/format2/splice.py` skeleton**

```python
"""ffmpeg splice pass for format-2: insert a HeyGen name clip into the
recorded speaker template inside the budget window [3.62, 7.08).

Public surface:
    splice_name_clip(template, name_clip, output_path, *, run_dir) -> Path
    SpliceBudget                                   # named tuple of (start, end, max_clip_dur)
    Format2SpliceError                             # raised on probe / ffmpeg / budget failures

The output is a single mp4 with the original template's audio + video
for [0, 3.62) and [7.08, end], the HeyGen clip inserted at t=3.62, and
a trailing freeze-frame + silence pad filling whatever gap remains
up to t=7.08. Cues 3-7 stay at their original SRT timestamps.

WS5 (orchestrator) calls this during stage D and feeds the result into
the compositor as the single source of truth for speaker video + audio.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)


class Format2SpliceError(RuntimeError):
    """Raised on probe failure, budget overflow, or ffmpeg subprocess failure.

    Workstream 5 will wrap this in `Format2Error("splice", run_dir, cause)`
    at the orchestrator boundary so retry hints surface to the CLI.
    """


@dataclass(frozen=True)
class SpliceBudget:
    """Splice window arithmetic. Spec §"Splice rule (stage D)".

    `start` and `end` are the budget window boundaries in the template's
    original timeline (seconds). `max_clip_dur = end - start` is the
    maximum allowed duration of the HeyGen name clip; longer clips raise
    Format2SpliceError because there is no silent-truncation fallback.
    """

    start: float
    end: float
    max_clip_dur: float

    @classmethod
    def default(cls) -> "SpliceBudget":
        """Spec defaults: cue 2 + 0.72s inter-cue pause = [3.62, 7.08), max 3.46s."""
        return cls(start=3.62, end=7.08, max_clip_dur=3.46)


def splice_name_clip(
    template: Path,
    name_clip: Path,
    output_path: Path,
    *,
    run_dir: Optional[Path] = None,
    budget: Optional[SpliceBudget] = None,
) -> Path:
    """Splice `name_clip` into `template` over the budget window.

    Args:
        template: the recorded speaker MP4 (typically REEL2_TEMPLATE).
        name_clip: the HeyGen-regenerated short clip (~2.7s expected).
        output_path: where the spliced MP4 lands. Caller owns lifecycle.
        run_dir: optional directory for ffmpeg log capture; defaults to
            output_path.parent if None.
        budget: SpliceBudget overriding the spec defaults (test injection).

    Returns:
        Absolute path to the spliced MP4 (same as `output_path`, resolved).

    Raises:
        Format2SpliceError: on ffprobe failure, ffmpeg failure, or if
            `name_clip` is longer than `budget.max_clip_dur` seconds.
    """
    raise NotImplementedError("filled in by Task 3 + Task 4")
```

- [ ] **Step 5: Create `src/smm/format2/matte_cache.py` skeleton**

```python
"""sha256-keyed cache wrapper around smm.source_prep.matte.matte_speaker.

Public surface:
    matte_template(template, *, cache_dir=None) -> Path
    template_sha(template) -> str
    Format2MatteError

The cache exists because RVM matting of the 22 MB template takes minutes
on CPU and is deterministic per template-bytes. Cache hits return in
milliseconds. WS5 (orchestrator) calls this during stage C.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)


class Format2MatteError(RuntimeError):
    """Raised on template read failure or RVM matting failure.

    Workstream 5 will wrap this in `Format2Error("matte", run_dir, cause)`
    at the orchestrator boundary.
    """


def template_sha(template: Path) -> str:
    """Return the SHA-256 hex digest of `template`'s raw bytes (64 chars)."""
    raise NotImplementedError("filled in by Task 5")


def matte_template(
    template: Path,
    *,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Return a cached ProRes 4444 matte MOV for `template`, building on miss.

    Args:
        template: path to the source MP4 to matte. Read for byte hash.
        cache_dir: where to look for and write cached MOVs. Defaults to
            FORMAT2_MATTE_CACHE_DIR (assets/smm/format2_matte_cache/).

    Returns:
        Absolute path to the cached matte MOV (cache_dir/<sha[:12]>.mov).

    Raises:
        Format2MatteError: on template-read failure, RVM/ffmpeg failure,
            or atomic-replace failure.
    """
    raise NotImplementedError("filled in by Task 6")
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_paths.py tests/test_smm_format2_splice.py tests/test_smm_format2_matte.py -v`
Expected: 7 + 2 + 1 = 10 passed (5 existing path tests + 2 new path tests + 2 new splice tests + 1 new matte test).

- [ ] **Step 7: Commit**

```bash
git add src/smm/paths.py \
        src/smm/format2/splice.py \
        src/smm/format2/matte_cache.py \
        tests/test_smm_format2_paths.py \
        tests/test_smm_format2_splice.py \
        tests/test_smm_format2_matte.py
git commit -m "feat(smm-format2): WS3 path constants + splice/matte skeletons"
```

---

## Task 2: `_probe_clip_duration` helper

**Files:**
- Modify: `src/smm/format2/splice.py` (add `_probe_clip_duration`)
- Modify: `tests/test_smm_format2_splice.py` (append tests)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_splice.py`:

```python


# ---------------------------------------------------------------------------
# _probe_clip_duration
# ---------------------------------------------------------------------------

from pathlib import Path
import subprocess
from unittest.mock import patch

from smm.format2.splice import _probe_clip_duration


def test_probe_clip_duration_parses_ffprobe_float(monkeypatch, tmp_path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\x00" * 8)  # placeholder; ffprobe is mocked

    called = {}

    def fake_run(argv, **kwargs):
        called["argv"] = argv
        return subprocess.CompletedProcess(
            args=argv, returncode=0,
            stdout="2.74\n", stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    dur = _probe_clip_duration(src)
    assert dur == pytest.approx(2.74, abs=1e-6)
    # Sanity-check the ffprobe argv shape (matches silence_trim convention).
    assert called["argv"][0] == "ffprobe"
    assert "format=duration" in called["argv"]
    assert str(src) in called["argv"]


def test_probe_clip_duration_raises_on_non_float_output(monkeypatch, tmp_path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\x00")

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            args=argv, returncode=0, stdout="N/A\n", stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(Format2SpliceError, match="non-float duration"):
        _probe_clip_duration(src)


def test_probe_clip_duration_raises_on_subprocess_failure(monkeypatch, tmp_path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\x00")

    def fake_run(argv, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=argv, stderr="ffprobe failed")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(Format2SpliceError, match="ffprobe failed"):
        _probe_clip_duration(src)


def test_probe_clip_duration_raises_on_missing_file(tmp_path):
    """ffprobe will fail before we even parse output; surface a useful message."""
    with pytest.raises(Format2SpliceError):
        _probe_clip_duration(tmp_path / "does-not-exist.mp4")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_splice.py -v -k probe_clip_duration`
Expected: FAIL — `ImportError: cannot import name '_probe_clip_duration' from 'smm.format2.splice'`.

- [ ] **Step 3: Add `_probe_clip_duration` to `src/smm/format2/splice.py`**

Insert after the `SpliceBudget` dataclass (before `splice_name_clip`):

```python
import subprocess


def _probe_clip_duration(path: Path) -> float:
    """Return clip duration in seconds via `ffprobe -show_entries format=duration`.

    Mirrors silence_trim.py's _probe_duration_s. Raises Format2SpliceError
    on any failure (subprocess error, missing file, malformed output).
    """
    p = Path(path)
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise Format2SpliceError(f"ffprobe failed for {p}: {e}") from e
    raw = out.stdout.strip()
    try:
        return float(raw)
    except ValueError as e:
        raise Format2SpliceError(
            f"ffprobe gave non-float duration for {p}: {raw!r}"
        ) from e
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_splice.py -v -k probe_clip_duration`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/splice.py tests/test_smm_format2_splice.py
git commit -m "feat(smm-format2): _probe_clip_duration helper for splice"
```

---

## Task 3: `splice_name_clip` — budget validation + argv construction (mocked subprocess)

**Files:**
- Modify: `src/smm/format2/splice.py` (replace `NotImplementedError` body)
- Modify: `tests/test_smm_format2_splice.py` (append tests)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_splice.py`:

```python


# ---------------------------------------------------------------------------
# splice_name_clip — budget + argv (mocked subprocess)
# ---------------------------------------------------------------------------

from smm.format2.splice import splice_name_clip


@pytest.fixture
def _splice_stub(monkeypatch, tmp_path):
    """Returns (template_path, name_clip_path, output_path, calls_dict).

    Mocks ffprobe to return durations the test sets, and ffmpeg to write
    `output_path` and report success.
    """
    template = tmp_path / "template.mp4"
    template.write_bytes(b"TEMPL")
    name_clip = tmp_path / "name.mp4"
    name_clip.write_bytes(b"NAMECLIP")
    output = tmp_path / "out" / "spliced.mp4"

    calls = {"argv": [], "name_clip_duration": 2.74}

    def fake_run(argv, **kwargs):
        calls["argv"].append(list(argv))
        if argv[0] == "ffprobe":
            target = Path(argv[-1])
            # Heuristic: the only ffprobe we care about is on the name clip.
            if target == name_clip:
                return subprocess.CompletedProcess(
                    args=argv, returncode=0,
                    stdout=f"{calls['name_clip_duration']}\n", stderr="",
                )
            # Default: probe template at a reasonable length.
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout="23.42\n", stderr="",
            )
        if argv[0] == "ffmpeg":
            # Simulate successful encode: write the output marker.
            out_path = Path(argv[-1])  # last positional in our argv = output
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"SPLICED")
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout="", stderr="",
            )
        raise AssertionError(f"unexpected subprocess argv[0]={argv[0]!r}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return template, name_clip, output, calls


def test_splice_name_clip_returns_resolved_output_path(_splice_stub):
    template, name_clip, output, _ = _splice_stub
    result = splice_name_clip(template, name_clip, output)
    assert result == output.resolve()
    assert result.is_file()


def test_splice_name_clip_invokes_ffmpeg_with_filter_complex(_splice_stub):
    template, name_clip, output, calls = _splice_stub
    splice_name_clip(template, name_clip, output)
    ffmpeg_calls = [a for a in calls["argv"] if a[0] == "ffmpeg"]
    assert len(ffmpeg_calls) == 1, ffmpeg_calls
    argv = ffmpeg_calls[0]
    # Both inputs must appear.
    assert str(template) in argv
    assert str(name_clip) in argv
    # filter_complex flag present.
    assert "-filter_complex" in argv
    fc_idx = argv.index("-filter_complex")
    fc = argv[fc_idx + 1]
    # The filter graph must reference both inputs ([0:v], [0:a], [1:v], [1:a])
    # and produce concat outputs [v] and [a].
    assert "[0:v]" in fc and "[0:a]" in fc
    assert "[1:v]" in fc and "[1:a]" in fc
    assert "concat=" in fc
    assert "[v]" in fc and "[a]" in fc


def test_splice_name_clip_uses_trim_and_atrim_on_template(_splice_stub):
    """Template segments must be cut with trim/atrim at budget boundaries."""
    template, name_clip, output, calls = _splice_stub
    splice_name_clip(template, name_clip, output)
    fc = next(
        argv[argv.index("-filter_complex") + 1]
        for argv in calls["argv"] if argv[0] == "ffmpeg"
    )
    # Head [0, 3.62) and tail [7.08, ...) of the template.
    assert "trim=" in fc
    assert "atrim=" in fc
    # Boundaries
    assert "3.62" in fc
    assert "7.08" in fc


def test_splice_name_clip_pads_with_tpad_and_apad(_splice_stub):
    """When name clip is shorter than budget.max_clip_dur, video pads via
    tpad (freeze last frame) and audio pads via apad (silence)."""
    template, name_clip, output, calls = _splice_stub
    # name_clip duration 2.74s ; budget 3.46s → need 0.72s of tail pad.
    splice_name_clip(template, name_clip, output)
    fc = next(
        argv[argv.index("-filter_complex") + 1]
        for argv in calls["argv"] if argv[0] == "ffmpeg"
    )
    assert "tpad=" in fc
    assert "apad=" in fc


def test_splice_name_clip_no_padding_when_clip_exactly_fills_budget(_splice_stub):
    """A clip of exactly max_clip_dur (3.46s) needs zero pad."""
    template, name_clip, output, calls = _splice_stub
    calls["name_clip_duration"] = 3.46
    splice_name_clip(template, name_clip, output)
    fc = next(
        argv[argv.index("-filter_complex") + 1]
        for argv in calls["argv"] if argv[0] == "ffmpeg"
    )
    # Implementation MAY emit tpad=stop_duration=0 / apad=pad_dur=0 as a no-op,
    # but we assert the more specific contract: the pad terms, if present,
    # must use a duration string starting with "0".
    if "tpad=" in fc:
        # extract substring after first "tpad=" up to next ","/";"/end
        i = fc.index("tpad=") + len("tpad=")
        j = min(
            (fc.find(sep, i) for sep in (",", ";", "[") if fc.find(sep, i) != -1),
            default=len(fc),
        )
        tpad_args = fc[i:j]
        assert "stop_duration=0" in tpad_args or "stop_duration=0.0" in tpad_args, tpad_args


def test_budget_overflow_raises_with_retry_hint(_splice_stub):
    """Spec §Splice rule failure mode: clip too long → no silent truncation."""
    template, name_clip, output, calls = _splice_stub
    calls["name_clip_duration"] = 3.50  # 0.04s over budget
    with pytest.raises(
        Format2SpliceError,
        match=r"name clip too long for splice budget; retry at higher heygen\.speed",
    ):
        splice_name_clip(template, name_clip, output)
    # No ffmpeg should have run.
    assert not any(a[0] == "ffmpeg" for a in calls["argv"])


def test_splice_name_clip_creates_output_parent_dir(_splice_stub):
    template, name_clip, output, _ = _splice_stub
    assert not output.parent.exists()
    splice_name_clip(template, name_clip, output)
    assert output.parent.is_dir()


def test_splice_name_clip_atomic_replace_uses_tmp_suffix(monkeypatch, tmp_path):
    """ffmpeg argv must point at <output>.tmp; final file appears via os.replace."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"T")
    name_clip = tmp_path / "name.mp4"
    name_clip.write_bytes(b"N")
    output = tmp_path / "spliced.mp4"

    seen_outputs: list[str] = []

    def fake_run(argv, **kwargs):
        if argv[0] == "ffprobe":
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout="2.74\n", stderr="",
            )
        # ffmpeg
        out_arg = argv[-1]
        seen_outputs.append(out_arg)
        Path(out_arg).write_bytes(b"X")
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    splice_name_clip(template, name_clip, output)
    assert seen_outputs == [str(output) + ".tmp"]
    assert output.is_file()
    assert not (Path(str(output) + ".tmp")).exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_splice.py -v`
Expected: 4 passed (probe tests from Task 2) + 8 failed with `NotImplementedError`.

- [ ] **Step 3: Implement `splice_name_clip`**

Replace the `NotImplementedError` body in `src/smm/format2/splice.py` with the full implementation. The complete updated file:

```python
"""ffmpeg splice pass for format-2: insert a HeyGen name clip into the
recorded speaker template inside the budget window [3.62, 7.08).

Public surface:
    splice_name_clip(template, name_clip, output_path, *, run_dir) -> Path
    SpliceBudget                                   # named tuple of (start, end, max_clip_dur)
    Format2SpliceError                             # raised on probe / ffmpeg / budget failures
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)


class Format2SpliceError(RuntimeError):
    """Raised on probe failure, budget overflow, or ffmpeg subprocess failure."""


@dataclass(frozen=True)
class SpliceBudget:
    """Splice window arithmetic. Spec §"Splice rule (stage D)"."""

    start: float
    end: float
    max_clip_dur: float

    @classmethod
    def default(cls) -> "SpliceBudget":
        """Spec defaults: cue 2 + 0.72s inter-cue pause = [3.62, 7.08), max 3.46s."""
        return cls(start=3.62, end=7.08, max_clip_dur=3.46)


def _probe_clip_duration(path: Path) -> float:
    """Return clip duration in seconds via `ffprobe -show_entries format=duration`."""
    p = Path(path)
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise Format2SpliceError(f"ffprobe failed for {p}: {e}") from e
    raw = out.stdout.strip()
    try:
        return float(raw)
    except ValueError as e:
        raise Format2SpliceError(
            f"ffprobe gave non-float duration for {p}: {raw!r}"
        ) from e


def _build_filter_complex(
    *,
    budget: SpliceBudget,
    name_clip_duration: float,
) -> str:
    """Build the single-pass filter_complex string.

    Layout (template = input 0, name clip = input 1):

        [0:v]trim=0:{start},setpts=PTS-STARTPTS[v_head]
        [0:a]atrim=0:{start},asetpts=PTS-STARTPTS[a_head]
        [1:v]setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={pad}[v_mid]
        [1:a]asetpts=PTS-STARTPTS,apad=pad_dur={pad}[a_mid]
        [0:v]trim={end},setpts=PTS-STARTPTS[v_tail]
        [0:a]atrim={end},asetpts=PTS-STARTPTS[a_tail]
        [v_head][v_mid][v_tail]concat=n=3:v=1:a=0[v]
        [a_head][a_mid][a_tail]concat=n=3:v=0:a=1[a]

    `pad` = budget.max_clip_dur - name_clip_duration (>=0).
    """
    pad = max(0.0, budget.max_clip_dur - name_clip_duration)
    # Use stop_mode=clone so the freeze frame is the LAST frame of the name
    # clip (the host's lips closed on the name); the alternative `add` mode
    # would emit black frames during the pad and the cross-fade window
    # would expose them. apad pads silence, which is the spec's directive.
    return (
        f"[0:v]trim=0:{budget.start},setpts=PTS-STARTPTS[v_head];"
        f"[0:a]atrim=0:{budget.start},asetpts=PTS-STARTPTS[a_head];"
        f"[1:v]setpts=PTS-STARTPTS,"
        f"tpad=stop_mode=clone:stop_duration={pad}[v_mid];"
        f"[1:a]asetpts=PTS-STARTPTS,apad=pad_dur={pad}[a_mid];"
        f"[0:v]trim={budget.end},setpts=PTS-STARTPTS[v_tail];"
        f"[0:a]atrim={budget.end},asetpts=PTS-STARTPTS[a_tail];"
        f"[v_head][v_mid][v_tail]concat=n=3:v=1:a=0[v];"
        f"[a_head][a_mid][a_tail]concat=n=3:v=0:a=1[a]"
    )


def splice_name_clip(
    template: Path,
    name_clip: Path,
    output_path: Path,
    *,
    run_dir: Optional[Path] = None,
    budget: Optional[SpliceBudget] = None,
) -> Path:
    """Splice `name_clip` into `template` over the budget window.

    Args:
        template: the recorded speaker MP4 (typically REEL2_TEMPLATE).
        name_clip: the HeyGen-regenerated short clip (~2.7s expected).
        output_path: where the spliced MP4 lands.
        run_dir: optional directory for ffmpeg log capture; defaults to
            output_path.parent if None.
        budget: SpliceBudget overriding the spec defaults (test injection).

    Returns:
        Absolute path to the spliced MP4 (same as `output_path`, resolved).

    Raises:
        Format2SpliceError: on ffprobe failure, ffmpeg failure, or if
            `name_clip` is longer than `budget.max_clip_dur` seconds.
    """
    template_p = Path(template)
    name_clip_p = Path(name_clip)
    output_p = Path(output_path)
    b = budget or SpliceBudget.default()

    if not template_p.is_file():
        raise Format2SpliceError(f"template does not exist: {template_p}")
    if not name_clip_p.is_file():
        raise Format2SpliceError(f"name_clip does not exist: {name_clip_p}")

    name_clip_dur = _probe_clip_duration(name_clip_p)
    if name_clip_dur > b.max_clip_dur + 1e-3:  # 1ms tolerance for ffprobe rounding
        raise Format2SpliceError(
            "name clip too long for splice budget; retry at higher heygen.speed"
        )

    fc = _build_filter_complex(budget=b, name_clip_duration=name_clip_dur)

    output_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_p.with_suffix(output_p.suffix + ".tmp")
    argv = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(template_p),
        "-i", str(name_clip_p),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-c:a", "aac",
        # `-f mp4` is required because tmp_out has a `.mp4.tmp` suffix; ffmpeg
        # cannot infer the muxer from `.tmp`. Same fix as silence_trim.
        "-f", "mp4",
        str(tmp_out),
    ]
    _log.info(
        "splice_name_clip: template=%s name_clip=%s (%.3fs) → %s",
        template_p, name_clip_p, name_clip_dur, output_p,
    )
    try:
        subprocess.run(argv, capture_output=True, text=True, check=True, timeout=600)
    except (subprocess.SubprocessError, OSError) as e:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise Format2SpliceError(f"ffmpeg splice failed for {template_p}: {e}") from e

    import os
    os.replace(tmp_out, output_p)
    return output_p.resolve()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_splice.py -v`
Expected: 2 (Task 1) + 4 (Task 2) + 8 (Task 3) = 14 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/splice.py tests/test_smm_format2_splice.py
git commit -m "feat(smm-format2): splice_name_clip filter_complex + budget guard"
```

---

## Task 4: Splice — real-ffmpeg smoke (RUN_FFMPEG=1 gated)

**Files:**
- Modify: `tests/test_smm_format2_splice.py` (append RUN_FFMPEG gate + smoke)

- [ ] **Step 1: Write the smoke test**

Append to `tests/test_smm_format2_splice.py`:

```python


# ---------------------------------------------------------------------------
# Real ffmpeg smoke (RUN_FFMPEG=1 gated)
# ---------------------------------------------------------------------------

import os
import shutil

requires_ffmpeg = pytest.mark.skipif(
    os.environ.get("RUN_FFMPEG") != "1"
    or shutil.which("ffmpeg") is None
    or shutil.which("ffprobe") is None,
    reason="set RUN_FFMPEG=1 and ensure ffmpeg+ffprobe on PATH",
)


def _make_lavfi_clip(out: Path, *, duration: float, sample_rate: int = 44100,
                    width: int = 320, height: int = 240) -> None:
    """Generate a synthetic MP4 of `duration` seconds at the given size."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sample_rate}:duration={duration}",
            "-f", "lavfi", "-i", f"color=c=blue:s={width}x{height}:r=25:d={duration}",
            "-map", "1:v", "-map", "0:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(out),
        ],
        check=True, capture_output=True, text=True, timeout=60,
    )


@requires_ffmpeg
def test_splice_name_clip_real_ffmpeg_smoke(tmp_path):
    """End-to-end with real ffmpeg on tiny lavfi fixtures.

    Template = 23.42s blue tone, name clip = 2.74s blue tone. Validate
    output exists, is a valid mp4, has the expected total duration
    (template duration is preserved by the splice).
    """
    template = tmp_path / "template.mp4"
    name_clip = tmp_path / "name.mp4"
    output = tmp_path / "spliced.mp4"
    _make_lavfi_clip(template, duration=23.42)
    _make_lavfi_clip(name_clip, duration=2.74)

    splice_name_clip(template, name_clip, output)

    # Probe the output and confirm total duration ≈ template duration
    # (budget preserves the [start, end) window length).
    out_dur = _probe_clip_duration(output)
    # Tolerance 100ms — libx264 + aac round to GOP boundaries.
    assert abs(out_dur - 23.42) < 0.15, f"out_dur={out_dur}"
```

- [ ] **Step 2: Run smoke test**

```bash
RUN_FFMPEG=1 PYTHONPATH=$PWD/src .venv/bin/pytest \
    tests/test_smm_format2_splice.py::test_splice_name_clip_real_ffmpeg_smoke -v
```
Expected: 1 passed (skipped without `RUN_FFMPEG=1`). Without the env var set, `pytest tests/test_smm_format2_splice.py -v` still shows 14 passed + 1 skipped.

- [ ] **Step 3: Commit**

```bash
git add tests/test_smm_format2_splice.py
git commit -m "test(smm-format2): WS3 splice real-ffmpeg smoke (RUN_FFMPEG=1 gated)"
```

---

## Task 5: `template_sha` helper

**Files:**
- Modify: `src/smm/format2/matte_cache.py` (implement `template_sha`)
- Modify: `tests/test_smm_format2_matte.py` (append tests)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_matte.py`:

```python


# ---------------------------------------------------------------------------
# template_sha
# ---------------------------------------------------------------------------

import hashlib
from pathlib import Path

import pytest

from smm.format2.matte_cache import template_sha


def test_template_sha_is_64_char_sha256_hex(tmp_path):
    src = tmp_path / "t.mp4"
    src.write_bytes(b"hello world")
    h = template_sha(src)
    assert isinstance(h, str)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_template_sha_matches_hashlib(tmp_path):
    src = tmp_path / "t.mp4"
    payload = b"hello world"
    src.write_bytes(payload)
    assert template_sha(src) == hashlib.sha256(payload).hexdigest()


def test_template_sha_deterministic_for_same_bytes(tmp_path):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"X" * 1024)
    b.write_bytes(b"X" * 1024)
    assert template_sha(a) == template_sha(b)


def test_template_sha_differs_across_files(tmp_path):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"AAA")
    b.write_bytes(b"BBB")
    assert template_sha(a) != template_sha(b)


def test_template_sha_raises_on_missing_file(tmp_path):
    with pytest.raises(Format2MatteError, match="not found"):
        template_sha(tmp_path / "nope.mp4")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_matte.py -v -k template_sha`
Expected: 5 failed with `NotImplementedError`.

- [ ] **Step 3: Implement `template_sha`**

Replace the `template_sha` stub in `src/smm/format2/matte_cache.py`:

```python
import hashlib


def template_sha(template: Path) -> str:
    """Return the SHA-256 hex digest of `template`'s raw bytes (64 chars).

    Hashes file bytes (not decoded frames) so re-encoding the same source
    even losslessly invalidates the cache, which is the desired behavior
    (the matte is keyed to the encoded template that the compositor will
    overlay against — any pixel drift breaks alignment).
    """
    p = Path(template)
    try:
        data = p.read_bytes()
    except FileNotFoundError as e:
        raise Format2MatteError(f"template not found: {p}") from e
    except OSError as e:
        raise Format2MatteError(f"cannot read template {p}: {e}") from e
    return hashlib.sha256(data).hexdigest()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_matte.py -v -k template_sha`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/matte_cache.py tests/test_smm_format2_matte.py
git commit -m "feat(smm-format2): template_sha helper for matte cache"
```

---

## Task 6: `matte_template` — cache-hit + cache-miss (mocked `matte_speaker`)

**Files:**
- Modify: `src/smm/format2/matte_cache.py` (implement `matte_template`)
- Modify: `tests/test_smm_format2_matte.py` (append tests)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_matte.py`:

```python


# ---------------------------------------------------------------------------
# matte_template — cache hit + miss (matte_speaker mocked)
# ---------------------------------------------------------------------------

from smm.format2.matte_cache import matte_template
from smm.paths import FORMAT2_MATTE_CACHE_DIR


def test_matte_template_cache_hit_skips_matte_speaker(monkeypatch, tmp_path):
    """If <cache_dir>/<sha[:12]>.mov exists and is non-empty, no RVM call."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"TEMPLATE-BYTES-FOR-SHA")

    sha = template_sha(template)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cached = cache_dir / f"{sha[:12]}.mov"
    cached.write_bytes(b"PROXY-PRORES-MOV-BYTES")

    called = {"count": 0}
    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        called["count"] += 1
        return out
    monkeypatch.setattr(
        "smm.source_prep.matte.matte_speaker", fake_matte_speaker,
    )

    result = matte_template(template, cache_dir=cache_dir)
    assert result == cached.resolve()
    assert called["count"] == 0


def test_matte_template_cache_miss_delegates_to_matte_speaker(monkeypatch, tmp_path):
    """No cached MOV → call matte_speaker → return its output path."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"BYTES-NEW")
    sha = template_sha(template)
    cache_dir = tmp_path / "cache"

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        # Caller is responsible for parent.mkdir, which matte_template does.
        Path(out).write_bytes(b"FAKE-MOV")
        return Path(out)

    monkeypatch.setattr(
        "smm.source_prep.matte.matte_speaker", fake_matte_speaker,
    )

    result = matte_template(template, cache_dir=cache_dir)
    expected = cache_dir / f"{sha[:12]}.mov"
    assert result == expected.resolve()
    assert expected.is_file()


def test_matte_template_cache_miss_creates_cache_dir(monkeypatch, tmp_path):
    """First-ever cache use: cache_dir must be created."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"X")
    cache_dir = tmp_path / "cache-not-yet-existing"
    assert not cache_dir.exists()

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        Path(out).write_bytes(b"MOV")
        return Path(out)
    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    matte_template(template, cache_dir=cache_dir)
    assert cache_dir.is_dir()


def test_matte_template_cache_hit_with_zero_byte_file_rebuilds(monkeypatch, tmp_path):
    """A 0-byte cached file is treated as corrupt → call matte_speaker."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"BYTES")
    sha = template_sha(template)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    corrupt = cache_dir / f"{sha[:12]}.mov"
    corrupt.touch()  # zero bytes
    assert corrupt.stat().st_size == 0

    called = {"count": 0}
    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        called["count"] += 1
        Path(out).write_bytes(b"FRESH")
        return Path(out)
    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    matte_template(template, cache_dir=cache_dir)
    assert called["count"] == 1
    assert corrupt.stat().st_size > 0  # rebuilt


def test_matte_template_default_cache_dir_is_format2_matte_cache_dir(monkeypatch):
    """When cache_dir=None, the default constant is used."""
    seen_caches: list[Path] = []

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        seen_caches.append(Path(out).parent)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"X")
        return Path(out)

    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    # Use a real, unique template under tmp so the sha doesn't collide with
    # any existing cache. We can't easily monkeypatch FORMAT2_MATTE_CACHE_DIR
    # without polluting the real cache; instead, run and clean up after.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(b"unique-bytes-for-default-cache-dir-test-" + os.urandom(16))
        tmpl = Path(f.name)
    try:
        result = matte_template(tmpl)  # no cache_dir kwarg
        assert FORMAT2_MATTE_CACHE_DIR in result.parents
        # Clean up the cached MOV we just wrote into the real cache.
        if result.is_file():
            result.unlink()
    finally:
        tmpl.unlink()


def test_matte_template_wraps_matte_speaker_error(monkeypatch, tmp_path):
    """A MatteError from matte_speaker must surface as Format2MatteError."""
    from smm.source_prep.matte import MatteError
    template = tmp_path / "template.mp4"
    template.write_bytes(b"BYTES")
    cache_dir = tmp_path / "cache"

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        raise MatteError("simulated RVM failure")
    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    with pytest.raises(Format2MatteError, match="simulated RVM failure"):
        matte_template(template, cache_dir=cache_dir)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_matte.py -v -k matte_template`
Expected: 6 failed with `NotImplementedError`.

- [ ] **Step 3: Implement `matte_template`**

Replace the `matte_template` stub. Full updated module:

```python
"""sha256-keyed cache wrapper around smm.source_prep.matte.matte_speaker.

Public surface:
    matte_template(template, *, cache_dir=None) -> Path
    template_sha(template) -> str
    Format2MatteError

The cache exists because RVM matting of the 22 MB template takes minutes
on CPU and is deterministic per template-bytes. Cache hits return in
milliseconds.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional

from smm.paths import FORMAT2_MATTE_CACHE_DIR

_log = logging.getLogger(__name__)


class Format2MatteError(RuntimeError):
    """Raised on template read failure or RVM matting failure."""


def template_sha(template: Path) -> str:
    """Return the SHA-256 hex digest of `template`'s raw bytes (64 chars)."""
    p = Path(template)
    try:
        data = p.read_bytes()
    except FileNotFoundError as e:
        raise Format2MatteError(f"template not found: {p}") from e
    except OSError as e:
        raise Format2MatteError(f"cannot read template {p}: {e}") from e
    return hashlib.sha256(data).hexdigest()


def matte_template(
    template: Path,
    *,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Return a cached ProRes 4444 matte MOV for `template`, building on miss.

    Args:
        template: path to the source MP4 to matte. Read for byte hash.
        cache_dir: where to look for / write cached MOVs. Defaults to
            FORMAT2_MATTE_CACHE_DIR.

    Returns:
        Absolute path to the cached matte MOV (cache_dir/<sha[:12]>.mov).

    Raises:
        Format2MatteError: on template-read failure, RVM/ffmpeg failure,
            or atomic-replace failure.
    """
    template_p = Path(template)
    cache_dir_p = Path(cache_dir) if cache_dir is not None else FORMAT2_MATTE_CACHE_DIR

    sha = template_sha(template_p)
    cached = (cache_dir_p / f"{sha[:12]}.mov").resolve()

    # Cache hit: non-empty file on disk → trust it.
    if cached.is_file() and cached.stat().st_size > 0:
        _log.info("matte_template: cache hit for %s → %s", template_p.name, cached)
        return cached

    cache_dir_p.mkdir(parents=True, exist_ok=True)
    _log.info("matte_template: cache miss for %s; running RVM → %s", template_p.name, cached)

    # Lazy import so that importing this module doesn't pull torch transitively
    # for the cache-hit case (mirrors the matte_speaker lazy-import pattern).
    from smm.source_prep.matte import MatteError, matte_speaker
    try:
        matte_speaker(src=template_p, out=cached, force=True)
    except MatteError as e:
        raise Format2MatteError(str(e)) from e
    except Exception as e:  # noqa: BLE001 — surface unexpected RVM/ffmpeg failures
        raise Format2MatteError(
            f"unexpected error matting {template_p}: {e}"
        ) from e

    if not cached.is_file() or cached.stat().st_size == 0:
        raise Format2MatteError(
            f"matte_speaker returned without producing output at {cached}"
        )
    return cached
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_matte.py -v`
Expected: 1 (Task 1) + 5 (Task 5) + 6 (Task 6) = 12 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/matte_cache.py tests/test_smm_format2_matte.py
git commit -m "feat(smm-format2): matte_template sha-keyed cache wrapper"
```

---

## Task 7: Matte real-RVM smoke (RUN_FFMPEG=1 gated) + public re-exports + final verification

**Files:**
- Modify: `tests/test_smm_format2_matte.py` (append RUN_FFMPEG smoke)
- Modify: `src/smm/format2/__init__.py` (re-exports)
- Modify: `tests/test_smm_format2_splice.py` and `tests/test_smm_format2_matte.py` (append re-export test)

- [ ] **Step 1: Write the smoke + re-export tests**

Append to `tests/test_smm_format2_matte.py`:

```python


# ---------------------------------------------------------------------------
# Real RVM smoke (RUN_FFMPEG=1 gated)
# ---------------------------------------------------------------------------

import os as _os
import shutil as _shutil


requires_rvm_smoke = pytest.mark.skipif(
    _os.environ.get("RUN_FFMPEG") != "1"
    or _shutil.which("ffmpeg") is None
    or _shutil.which("ffprobe") is None,
    reason="set RUN_FFMPEG=1 and ensure ffmpeg+ffprobe on PATH",
)


@requires_rvm_smoke
def test_matte_template_real_rvm_smoke(tmp_path):
    """Run a real RVM pass on a tiny synthetic source. Slow (10-30s) — RUN_FFMPEG only.

    Note: RVM on a synthetic color block typically yields a low-confidence
    matte (peak alpha well below the empty-mask threshold). matte_speaker
    LOGS a warning but does NOT raise for low-confidence on the video path,
    so the call should succeed and produce a non-empty MOV. We only assert
    the MOV exists and is non-empty — content correctness is out of scope
    for a smoke test.
    """
    src = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=1080x1920:r=25:d=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
        ],
        check=True, capture_output=True, text=True, timeout=60,
    )
    cache_dir = tmp_path / "cache"
    result = matte_template(src, cache_dir=cache_dir)
    assert result.is_file()
    assert result.stat().st_size > 0


# ---------------------------------------------------------------------------
# Public re-exports
# ---------------------------------------------------------------------------

def test_matte_public_reexports():
    import smm.format2 as f2
    assert f2.matte_template is matte_template
    assert f2.template_sha is template_sha
    assert f2.Format2MatteError is Format2MatteError
```

Append to `tests/test_smm_format2_splice.py`:

```python


def test_splice_public_reexports():
    import smm.format2 as f2
    assert f2.splice_name_clip is splice_name_clip
    assert f2.SpliceBudget is SpliceBudget
    assert f2.Format2SpliceError is Format2SpliceError
```

- [ ] **Step 2: Update `src/smm/format2/__init__.py`**

Replace the file with:

```python
"""Format-2 (seasonal-portrait reel) pipeline.

Workstream 1 (bootstrap): brief schema, seasons loader, CLI stub.
Workstream 2 (portrait gen): cache-keyed Gemini stylize → 4 seasonal portraits.
Workstream 3 (splice + matte): ffmpeg name-clip splice + sha-keyed RVM matte cache.
Subsequent workstreams add overlays, compositor, orchestrator.
See:
  docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
"""
from __future__ import annotations

from smm.format2.brief import (
    Format2Brief,
    Format2BriefError,
    load_brief,
    save_brief,
    validate_brief,
)
from smm.format2.matte_cache import (
    Format2MatteError,
    matte_template,
    template_sha,
)
from smm.format2.portrait_cache import (
    Format2PortraitCache,
    PortraitCacheEntry,
    PortraitCacheError,
)
from smm.format2.portrait_gen import (
    Format2PortraitError,
    generate_seasonal_portraits,
    photo_hash,
)
from smm.format2.seasons import (
    SEASON_ORDER,
    Season,
    SeasonsConfigError,
    get_seasons,
    load_seasons,
    prompt_version,
)
from smm.format2.splice import (
    Format2SpliceError,
    SpliceBudget,
    splice_name_clip,
)

__all__ = [
    # Brief schema
    "Format2Brief",
    "Format2BriefError",
    "load_brief",
    "save_brief",
    "validate_brief",
    # Seasons
    "SEASON_ORDER",
    "Season",
    "SeasonsConfigError",
    "get_seasons",
    "load_seasons",
    "prompt_version",
    # Portrait cache
    "Format2PortraitCache",
    "PortraitCacheEntry",
    "PortraitCacheError",
    # Portrait generation
    "Format2PortraitError",
    "generate_seasonal_portraits",
    "photo_hash",
    # Splice (WS3)
    "Format2SpliceError",
    "SpliceBudget",
    "splice_name_clip",
    # Matte (WS3)
    "Format2MatteError",
    "matte_template",
    "template_sha",
]
```

- [ ] **Step 3: Run the full WS3 suite + full SMM suite**

```bash
# WS3 tests
PYTHONPATH=$PWD/src .venv/bin/pytest \
    tests/test_smm_format2_splice.py \
    tests/test_smm_format2_matte.py \
    tests/test_smm_format2_paths.py -v
# Expected: 5 (paths existing) + 2 (paths new) + 14 (splice tasks 1-3) + 1 (splice smoke, skipped) + 1 (splice reexport) + 12 (matte tasks 1-6) + 1 (matte smoke, skipped) + 1 (matte reexport)
# = 5 + 2 + 16 + 14 = 37 tests collected, 35 passed + 2 skipped (the two RUN_FFMPEG smokes).

# Full SMM suite
PYTHONPATH=$PWD/src .venv/bin/pytest tests/ -k smm -q --tb=short
# Expected (no regression): ~558 + 32 new (35 - 3 already counted in paths) = ~590 passed, 21 skipped, 0 failed.

# Smoke import the public surface
PYTHONPATH=$PWD/src .venv/bin/python - <<'PY'
from smm.format2 import (
    splice_name_clip, SpliceBudget, Format2SpliceError,
    matte_template, template_sha, Format2MatteError,
)
print("ws3 public surface OK")
PY
```

- [ ] **Step 4: Commit**

```bash
git add src/smm/format2/__init__.py \
        tests/test_smm_format2_splice.py \
        tests/test_smm_format2_matte.py
git commit -m "feat(smm-format2): WS3 public re-exports + RVM/ffmpeg smoke tests"
```

---

## Public surface delta (for `src/smm/format2/__init__.py`)

- Adds:
  - `Format2SpliceError`
  - `SpliceBudget`
  - `splice_name_clip`
  - `Format2MatteError`
  - `matte_template`
  - `template_sha`
- Total: 17 → 23 names exposed (6 new — note 5 in the user task's estimate; the extra is `template_sha`, kept public so WS5's orchestrator can hash a template before deciding whether to invalidate downstream caches).

## Test count expectations

WS3 adds the following new tests (37 collected, 35 run by default + 2 skipped behind `RUN_FFMPEG=1`):

| File | Tests added | Notes |
|---|---|---|
| `tests/test_smm_format2_paths.py` | +2 | New constants |
| `tests/test_smm_format2_splice.py` | +14 default + 1 smoke + 1 reexport = 16 | Smoke skipped without RUN_FFMPEG |
| `tests/test_smm_format2_matte.py` | +12 default + 1 smoke + 1 reexport = 14 | Smoke skipped without RUN_FFMPEG |

SMM suite grows from 558 passed / 19 skipped → ~590 passed / 21 skipped (0 failed).

## Self-review checklist (run before returning)

- [x] Spec coverage: §"Splice rule" (window math + budget overflow + retry hint) maps to Tasks 1+3+4; §"Asset contracts" matte cache layout maps to Tasks 5+6; §"Error handling" no-silent-fallback maps to Format2SpliceError / Format2MatteError in every task.
- [x] No "TBD" / "implement later" / "add appropriate error handling" placeholders.
- [x] Type consistency: `splice_name_clip(template: Path, name_clip: Path, output_path: Path, *, run_dir: Optional[Path]=None, budget: Optional[SpliceBudget]=None) -> Path` and `matte_template(template: Path, *, cache_dir: Optional[Path]=None) -> Path` declared in Task 1 skeletons and unchanged in subsequent tasks.
- [x] Every code fence contains actual code (not "same as Task N").
- [x] All file paths are absolute (e.g. `/Users/.../tests/test_smm_format2_splice.py`) or repo-relative (e.g. `src/smm/format2/splice.py`).
- [x] Deliberate divergences are flagged at the top, with rationale (error type names, exact retry-hint message wording, sha cache key vs spec asset path).

## What does NOT ship (deferred to WS5)

- `Format2Error(stage, run_dir, cause)` umbrella — WS5 introduces it, wraps both `Format2SpliceError` and `Format2MatteError`.
- Orchestrator wiring that calls `splice_name_clip` after HeyGen stage A and `matte_template` after the matte stage C.
- Symlinking or copying the cached matte to `REEL2_TEMPLATE_MATTE` when the brief uses the default path.
- Compositor crop / overlay graph that consumes `spliced.mp4` and the cached matte (WS5's stage F).
