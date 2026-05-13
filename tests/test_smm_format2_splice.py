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
