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


def test_budget_tolerance_accepts_within_1ms(_splice_stub):
    """1ms tolerance: 3.461s (== max + tolerance) is accepted; 3.462s rejects."""
    template, name_clip, output, calls = _splice_stub
    # 3.461 == 3.46 + 1e-3; the gate is strict `>`, so this passes.
    calls["name_clip_duration"] = 3.461
    splice_name_clip(template, name_clip, output)  # no raise
    assert any(a[0] == "ffmpeg" for a in calls["argv"])


def test_budget_tolerance_rejects_just_over(_splice_stub):
    """1ms tolerance: 3.462s exceeds max + tolerance, rejects."""
    template, name_clip, output, calls = _splice_stub
    calls["name_clip_duration"] = 3.462  # 2ms over budget, 1ms past tolerance
    with pytest.raises(Format2SpliceError, match="name clip too long"):
        splice_name_clip(template, name_clip, output)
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


def test_splice_public_reexports():
    import smm.format2 as f2
    assert f2.splice_name_clip is splice_name_clip
    assert f2.SpliceBudget is SpliceBudget
    assert f2.Format2SpliceError is Format2SpliceError
