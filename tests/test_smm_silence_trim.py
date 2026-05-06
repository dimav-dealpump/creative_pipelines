"""Unit tests for src/smm/source_prep/silence_trim.py.

All tests use canned fixtures or monkeypatched subprocess. Real-ffmpeg
integration lives in tests/integration/test_smm_silence_trim_real.py.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from smm.heygen.srt import SrtCue, parse_srt, write_srt
from smm.source_prep import silence_trim as st_mod
from smm.source_prep.silence_trim import (
    TrimError,
    TrimResult,
    invert_to_speech_regions,
    parse_silencedetect_stderr,
    retime_cues,
    trim_silence,
)

FIXTURES = Path(__file__).parent / "fixtures" / "smm" / "silence_trim"


# -- silencedetect stderr parser --------------------------------------------

def test_parse_silencedetect_two_regions():
    stderr = (FIXTURES / "silencedetect_two_regions.txt").read_text()
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert regions == [(4.0, 5.0), (7.5, 8.2)]


def test_parse_silencedetect_no_silence():
    stderr = (FIXTURES / "silencedetect_no_silence.txt").read_text()
    assert parse_silencedetect_stderr(stderr, total_duration_s=10.0) == []


def test_parse_silencedetect_trailing_open_uses_total_duration():
    """silence_start without matching silence_end → silence runs to EOF."""
    stderr = (FIXTURES / "silencedetect_trailing_open.txt").read_text()
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert regions == [(8.5, 10.0)]


def test_parse_silencedetect_invalid_orders_raise():
    """A silence_end before silence_start is malformed and should raise."""
    bad = (
        "[silencedetect] silence_end: 3.0 | silence_duration: 1.0\n"
        "[silencedetect] silence_start: 5.0\n"
    )
    with pytest.raises(TrimError):
        parse_silencedetect_stderr(bad, total_duration_s=10.0)


def test_parse_silencedetect_handles_scientific_notation():
    """ffmpeg may emit short regions in scientific notation; parser must not truncate."""
    stderr = (
        "[silencedetect] silence_start: 1e-7\n"
        "[silencedetect] silence_end: 0.4 | silence_duration: 0.4\n"
    )
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert len(regions) == 1
    assert regions[0][0] == pytest.approx(1e-7)
    assert regions[0][1] == pytest.approx(0.4)


def test_parse_silencedetect_trailing_open_past_duration_raises():
    """Trailing silence_start past total_duration_s indicates stale duration; raise."""
    stderr = "[silencedetect] silence_start: 8.5\n"
    with pytest.raises(TrimError, match="past total_duration_s"):
        parse_silencedetect_stderr(stderr, total_duration_s=5.0)


# -- write_srt round-trip ---------------------------------------------------

def test_write_srt_roundtrip(tmp_path):
    cues = [
        SrtCue(index=1, start_s=0.0, end_s=1.5, text="Hello world"),
        SrtCue(index=2, start_s=2.0, end_s=3.25, text="Line two\nwith newline"),
    ]
    out = tmp_path / "out.srt"
    write_srt(cues, out)
    parsed = parse_srt(out)
    assert parsed == cues


def test_write_srt_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        write_srt([], tmp_path / "x.srt")


def test_write_srt_cleans_tmp_on_replace_failure(monkeypatch, tmp_path):
    """If Path.replace fails, the .tmp file must be cleaned up."""
    cues = [SrtCue(index=1, start_s=0.0, end_s=1.0, text="x")]
    out = tmp_path / "out.srt"

    def boom_replace(self, target):
        raise OSError("simulated cross-device move failure")

    monkeypatch.setattr(Path, "replace", boom_replace)
    with pytest.raises(OSError):
        write_srt(cues, out)

    # The .tmp must be gone, and the final path must not exist
    assert not out.exists()
    assert not out.with_suffix(".srt.tmp").exists()


# -- speech-region inversion ------------------------------------------------

def test_invert_no_silence_returns_full_range():
    assert invert_to_speech_regions([], 10.0) == [(0.0, 10.0)]


def test_invert_silence_in_middle():
    assert invert_to_speech_regions([(4.0, 5.0)], 10.0) == [
        (0.0, 4.0), (5.0, 10.0),
    ]


def test_invert_silence_at_start():
    assert invert_to_speech_regions([(0.0, 2.0)], 10.0) == [(2.0, 10.0)]


def test_invert_silence_at_end():
    assert invert_to_speech_regions([(8.0, 10.0)], 10.0) == [(0.0, 8.0)]


def test_invert_multiple_silences():
    silences = [(1.0, 2.0), (4.0, 5.0), (7.0, 8.5)]
    assert invert_to_speech_regions(silences, 10.0) == [
        (0.0, 1.0), (2.0, 4.0), (5.0, 7.0), (8.5, 10.0),
    ]


def test_invert_silence_covers_entire_video_returns_empty():
    assert invert_to_speech_regions([(0.0, 10.0)], 10.0) == []


def test_invert_adjacent_silences_merged_implicitly():
    """Adjacent silences (end_a == start_b) collapse the speech gap to empty."""
    # invert([(0, 2), (2, 4)], 10) → [(4, 10)] (the (2, 2) zero-length gap is dropped)
    assert invert_to_speech_regions([(0.0, 2.0), (2.0, 4.0)], 10.0) == [(4.0, 10.0)]


def test_invert_rejects_unsorted_or_overlapping():
    with pytest.raises(TrimError):
        invert_to_speech_regions([(5.0, 6.0), (4.0, 4.5)], 10.0)
    with pytest.raises(TrimError):
        invert_to_speech_regions([(2.0, 5.0), (4.0, 6.0)], 10.0)


def test_invert_rejects_silence_past_duration():
    with pytest.raises(TrimError):
        invert_to_speech_regions([(8.0, 11.0)], 10.0)


# -- cue re-timing ----------------------------------------------------------

def _cue(idx: int, start: float, end: float, text: str = "x") -> SrtCue:
    return SrtCue(index=idx, start_s=start, end_s=end, text=text)


def test_retime_cues_simple_shift_after_silence():
    """Cue starts after a 1s silence → both timestamps shift back by 1s."""
    cues = [_cue(1, 5.0, 6.0)]
    speech = [(0.0, 4.0), (5.0, 10.0)]  # 1s silence at [4, 5]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    assert len(retimed) == 1
    assert retimed[0].index == 1
    assert retimed[0].start_s == pytest.approx(4.0)
    assert retimed[0].end_s == pytest.approx(5.0)
    assert retimed[0].text == "x"


def test_retime_cues_no_silence_passthrough():
    cues = [_cue(1, 0.5, 1.0), _cue(2, 1.5, 2.0)]
    speech = [(0.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    assert retimed == cues


def test_retime_cues_inside_silence_is_dropped():
    cues = [
        _cue(1, 0.5, 1.0),
        _cue(2, 4.2, 4.8),  # entirely inside silence [4, 5]
        _cue(3, 6.0, 7.0),
    ]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == [2]
    assert [c.index for c in retimed] == [1, 3]
    # cue 1 untouched (before silence)
    assert retimed[0].start_s == pytest.approx(0.5)
    assert retimed[0].end_s == pytest.approx(1.0)
    # cue 3 shifts back by 1.0s (cumulative silence before it = 1)
    assert retimed[1].start_s == pytest.approx(5.0)
    assert retimed[1].end_s == pytest.approx(6.0)


def test_retime_cues_overlapping_silence_is_clipped():
    """Cue spanning a gap → clipped to the speech region around it.

    Cue [3.5, 5.5] with silence [4, 5]:
      - start 3.5 is in speech region (0,4) — no shift before, becomes 3.5
      - end 5.5 is in speech region (5,10) — shift back by 1.0s, becomes 4.5
    """
    cues = [_cue(1, 3.5, 5.5)]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    assert len(retimed) == 1
    assert retimed[0].index == 1
    assert retimed[0].start_s == pytest.approx(3.5)
    assert retimed[0].end_s == pytest.approx(4.5)


def test_retime_cues_starting_in_silence_clipped_to_speech_start():
    """Cue starting inside silence → start clipped forward to next speech region."""
    cues = [_cue(1, 4.5, 6.0)]  # starts in silence [4,5], ends in speech [5,10]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    # start clipped to 5.0; new timeline: 5.0 - 1.0 = 4.0
    # end 6.0 - 1.0 = 5.0
    assert retimed[0].start_s == pytest.approx(4.0)
    assert retimed[0].end_s == pytest.approx(5.0)


def test_retime_cues_preserves_original_index_after_drop():
    """Surviving cues keep original 1-based indices (extractor cue_range contract)."""
    cues = [_cue(1, 0.5, 1.0), _cue(2, 4.2, 4.8), _cue(3, 6.0, 7.0)]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, _ = retime_cues(cues, speech)
    assert [c.index for c in retimed] == [1, 3]  # NOT renumbered to [1, 2]


def test_retime_cues_wrapping_whole_speech_region_is_clipped():
    """Cue both endpoints in silence but wrapping a whole speech region → clipped, not dropped.

    Cue [4.5, 11.0] with speech [(0,4), (5,10)]:
      - start 4.5 is in silence [4,5] → clip forward to 5.0 → trimmed 4.0
      - end 11.0 is past last speech → clip back to 10.0 → trimmed 9.0
    Cue spans the whole [5,10] speech region, so it must NOT be dropped.
    """
    cues = [_cue(1, 4.5, 11.0)]
    speech = [(0.0, 4.0), (5.0, 10.0)]
    retimed, dropped = retime_cues(cues, speech)
    assert dropped == []
    assert len(retimed) == 1
    assert retimed[0].index == 1
    assert retimed[0].start_s == pytest.approx(4.0)
    assert retimed[0].end_s == pytest.approx(9.0)


# -- _probe_duration_s -------------------------------------------------------

def test_probe_duration_parses_ffprobe_output(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="12.345\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    assert st_mod._probe_duration_s(Path("/x")) == pytest.approx(12.345)


def test_probe_duration_subprocess_error_raises_trim_error(monkeypatch):
    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "ffprobe", stderr="boom")
    monkeypatch.setattr(st_mod.subprocess, "run", boom)
    with pytest.raises(TrimError):
        st_mod._probe_duration_s(Path("/x"))


def test_probe_duration_non_float_raises(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="N/A\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    with pytest.raises(TrimError):
        st_mod._probe_duration_s(Path("/x"))


# -- _probe_has_audio --------------------------------------------------------

def test_probe_has_audio_true(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="audio\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    assert st_mod._probe_has_audio(Path("/x")) is True


def test_probe_has_audio_false_when_empty(monkeypatch):
    fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="\n", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", lambda *a, **k: fake)
    assert st_mod._probe_has_audio(Path("/x")) is False


# -- _run_silencedetect ------------------------------------------------------

def test_run_silencedetect_invokes_ffmpeg_with_filter(monkeypatch):
    captured: dict = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        captured["kw"] = kw
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="",
            stderr="[silencedetect] silence_start: 4.0\n"
                   "[silencedetect] silence_end: 5.0 | silence_duration: 1.0\n",
        )
    monkeypatch.setattr(st_mod.subprocess, "run", fake_run)

    regions = st_mod._run_silencedetect(
        Path("/in.mp4"), threshold_db=-30.0, min_silence_s=0.4,
        total_duration_s=10.0,
    )
    assert regions == [(4.0, 5.0)]
    cmd = captured["cmd"]
    assert "ffmpeg" in cmd[0]
    assert "-af" in cmd
    af_idx = cmd.index("-af")
    assert "silencedetect" in cmd[af_idx + 1]
    assert "n=-30" in cmd[af_idx + 1] or "n=-30.0" in cmd[af_idx + 1]
    assert "d=0.4" in cmd[af_idx + 1]
    assert "-f" in cmd and "null" in cmd
    # subprocess kwargs sanity
    assert captured["kw"].get("capture_output") is True
    assert captured["kw"].get("text") is True
    assert captured["kw"].get("check") is True
    assert captured["kw"].get("timeout") == 60


def test_run_silencedetect_propagates_ffmpeg_failure(monkeypatch):
    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr="ffmpeg error")
    monkeypatch.setattr(st_mod.subprocess, "run", boom)
    with pytest.raises(TrimError):
        st_mod._run_silencedetect(
            Path("/in.mp4"), threshold_db=-30.0, min_silence_s=0.4,
            total_duration_s=10.0,
        )


# -- _run_trim_concat --------------------------------------------------------

def test_run_trim_concat_builds_select_filter(monkeypatch, tmp_path):
    captured: dict = {}
    out = tmp_path / "trimmed.mp4"

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        # Production passes the .tmp path as the final argv element; write
        # there so the subsequent .replace() finds it (atomic-write contract).
        Path(cmd[-1]).write_bytes(b"\x00" * 1024)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
    monkeypatch.setattr(st_mod.subprocess, "run", fake_run)

    st_mod._run_trim_concat(
        src=Path("/in.mp4"),
        speech_regions=[(0.0, 4.0), (5.0, 10.0)],
        out=out,
    )
    # Atomic-rename succeeded → final output exists, .tmp gone
    assert out.exists()
    assert not out.with_suffix(".mp4.tmp").exists()
    cmd = captured["cmd"]
    fc_idx = cmd.index("-filter_complex")
    fc = cmd[fc_idx + 1]
    # Filter references both speech regions exactly (substring is the rendered
    # float form so a future format change is caught).
    assert "between(t,0.0,4.0)" in fc
    assert "between(t,5.0,10.0)" in fc
    assert "select=" in fc and "aselect=" in fc
    assert "setpts=" in fc and "asetpts=" in fc
    # Codec flags per spec
    assert "-c:v" in cmd and "libx264" in cmd
    assert "-c:a" in cmd and "aac" in cmd
    # Explicit `-f mp4` muxer (atomic-write writes to .mp4.tmp first; ffmpeg
    # can't infer the format from `.tmp`).
    f_idx = cmd.index("-f")
    assert cmd[f_idx + 1] == "mp4"


def test_run_trim_concat_failure_raises(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise subprocess.CalledProcessError(2, "ffmpeg", stderr="bad")
    monkeypatch.setattr(st_mod.subprocess, "run", boom)
    with pytest.raises(TrimError):
        st_mod._run_trim_concat(
            src=Path("/in.mp4"),
            speech_regions=[(0.0, 5.0)],
            out=tmp_path / "out.mp4",
        )


def test_run_trim_concat_rejects_empty_regions(tmp_path):
    with pytest.raises(TrimError):
        st_mod._run_trim_concat(
            src=Path("/in.mp4"), speech_regions=[], out=tmp_path / "out.mp4",
        )


# -- trim_silence end-to-end (mocked) ---------------------------------------

@pytest.fixture
def fake_input(tmp_path):
    """Write a placeholder mp4 + 3-cue SRT in tmp_path."""
    src_video = tmp_path / "source.mp4"
    src_srt = tmp_path / "source.srt"
    src_video.write_bytes(b"\x00" * 1024)
    src_srt.write_text(
        "1\n00:00:00,500 --> 00:00:01,000\nCue one\n\n"
        "2\n00:00:06,000 --> 00:00:07,000\nCue two\n\n"
        "3\n00:00:08,500 --> 00:00:09,000\nCue three\n",
        encoding="utf-8",
    )
    return src_video, src_srt


def _patch_pipeline(monkeypatch, *, duration_s, has_audio, silence_regions, new_duration_s):
    monkeypatch.setattr(st_mod, "_probe_has_audio", lambda p: has_audio)
    durations = [duration_s, new_duration_s]
    monkeypatch.setattr(st_mod, "_probe_duration_s", lambda p: durations.pop(0))
    monkeypatch.setattr(
        st_mod, "_run_silencedetect",
        lambda src, *, threshold_db, min_silence_s, total_duration_s: silence_regions,
    )

    def fake_concat(*, src, speech_regions, out, audio_speedup=1.0):
        out.write_bytes(b"\x00" * 2048)
    monkeypatch.setattr(st_mod, "_run_trim_concat", fake_concat)


def test_trim_silence_end_to_end(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    out_video = tmp_path / "trimmed.mp4"
    out_srt = tmp_path / "retimed.srt"
    _patch_pipeline(
        monkeypatch, duration_s=10.0, has_audio=True,
        silence_regions=[(4.0, 5.0)], new_duration_s=9.0,
    )

    result = trim_silence(src_video, src_srt, out_video, out_srt)

    assert isinstance(result, TrimResult)
    assert result.out_video == out_video
    assert result.out_srt == out_srt
    assert result.removed_total_s == pytest.approx(1.0)
    assert result.new_duration_s == pytest.approx(9.0)
    assert result.speech_regions == [(0.0, 4.0), (5.0, 10.0)]
    assert result.dropped_cue_indices == []
    # Output SRT exists and parses; cue 1 unchanged, cue 2 shifted back 1s
    cues = parse_srt(out_srt)
    assert [c.index for c in cues] == [1, 2, 3]
    assert cues[0].start_s == pytest.approx(0.5)
    assert cues[1].start_s == pytest.approx(5.0)
    assert cues[2].start_s == pytest.approx(7.5)


def test_trim_silence_no_silence_short_circuits(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    out_video = tmp_path / "trimmed.mp4"
    out_srt = tmp_path / "retimed.srt"

    monkeypatch.setattr(st_mod, "_probe_has_audio", lambda p: True)
    monkeypatch.setattr(st_mod, "_probe_duration_s", lambda p: 10.0)
    monkeypatch.setattr(
        st_mod, "_run_silencedetect",
        lambda src, *, threshold_db, min_silence_s, total_duration_s: [],
    )

    def must_not_call(**kw):
        raise AssertionError("_run_trim_concat should not be invoked when no silence")
    monkeypatch.setattr(st_mod, "_run_trim_concat", must_not_call)

    result = trim_silence(src_video, src_srt, out_video, out_srt)

    assert result.removed_total_s == 0.0
    assert result.new_duration_s == pytest.approx(10.0)
    assert result.speech_regions == [(0.0, 10.0)]
    assert result.dropped_cue_indices == []
    # Output files are byte-identical copies of the inputs
    assert out_video.read_bytes() == src_video.read_bytes()
    assert out_srt.read_bytes() == src_srt.read_bytes()


def test_trim_silence_over_threshold_raises(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    _patch_pipeline(
        monkeypatch, duration_s=10.0, has_audio=True,
        silence_regions=[(0.0, 6.0)],  # 60% silence
        new_duration_s=4.0,
    )
    with pytest.raises(TrimError, match="exceeds max_remove_ratio"):
        trim_silence(src_video, src_srt, tmp_path / "x.mp4", tmp_path / "x.srt")


def test_trim_silence_custom_max_remove_ratio_allows_high_silence(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    _patch_pipeline(
        monkeypatch, duration_s=10.0, has_audio=True,
        silence_regions=[(0.0, 6.0)], new_duration_s=4.0,
    )
    result = trim_silence(
        src_video, src_srt, tmp_path / "x.mp4", tmp_path / "x.srt",
        max_remove_ratio=0.9,
    )
    assert result.removed_total_s == pytest.approx(6.0)


def test_trim_silence_no_audio_raises(monkeypatch, fake_input, tmp_path):
    src_video, src_srt = fake_input
    monkeypatch.setattr(st_mod, "_probe_has_audio", lambda p: False)
    monkeypatch.setattr(st_mod, "_probe_duration_s", lambda p: 10.0)
    with pytest.raises(TrimError, match="no audio"):
        trim_silence(src_video, src_srt, tmp_path / "x.mp4", tmp_path / "x.srt")


def test_trim_silence_missing_input_raises(tmp_path):
    with pytest.raises(TrimError, match="src_video"):
        trim_silence(
            tmp_path / "missing.mp4", tmp_path / "x.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
        )


def test_trim_silence_missing_srt_raises(tmp_path):
    src = tmp_path / "src.mp4"
    src.write_bytes(b"\x00")
    with pytest.raises(TrimError, match="src_srt"):
        trim_silence(
            src, tmp_path / "missing.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
        )


# -- FB2 T3: audio_speedup / atempo -----------------------------------------

def test_build_filter_complex_with_audio_speedup_appends_atempo():
    """FB2: audio_speedup > 1.0 appends `atempo=X` to the audio filter chain."""
    from smm.source_prep.silence_trim import _build_filter_complex
    fc = _build_filter_complex([(0.0, 1.0), (2.0, 3.0)], audio_speedup=1.15)
    # Audio chain should end with `atempo=1.15[a]`
    assert ",atempo=1.15[a]" in fc
    # Video chain unchanged (atempo is audio-only)
    audio_part = fc.split("[0:a]")[1]
    video_part = fc.split("[0:v]")[1].split(";")[0]
    assert "atempo" not in video_part


def test_build_filter_complex_speedup_default_omits_atempo():
    """FB2: audio_speedup=1.0 → no atempo (pass-through)."""
    from smm.source_prep.silence_trim import _build_filter_complex
    fc = _build_filter_complex([(0.0, 1.0)], audio_speedup=1.0)
    assert "atempo" not in fc


def test_trim_silence_rejects_audio_speedup_outside_range(tmp_path):
    """FB2: 0.5x is below 1.0 (slowdown unsupported); 2.5x exceeds atempo's 0.5-2.0."""
    from smm.source_prep.silence_trim import TrimError, trim_silence
    # Argument validation happens before file checks.
    with pytest.raises(TrimError, match="audio_speedup"):
        trim_silence(
            tmp_path / "in.mp4", tmp_path / "in.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
            audio_speedup=0.5,
        )
    with pytest.raises(TrimError, match="audio_speedup"):
        trim_silence(
            tmp_path / "in.mp4", tmp_path / "in.srt",
            tmp_path / "out.mp4", tmp_path / "out.srt",
            audio_speedup=2.5,
        )


def test_retime_cues_with_audio_speedup_compresses_timestamps():
    """FB2: with audio_speedup > 1.0, every cue's start/end divides by speedup."""
    from smm.heygen.srt import SrtCue
    from smm.source_prep.silence_trim import retime_cues

    # 3-cue SRT, no silence (speech regions span entire timeline).
    cues = [
        SrtCue(index=1, start_s=0.0, end_s=2.0, text="A"),
        SrtCue(index=2, start_s=2.0, end_s=4.0, text="B"),
        SrtCue(index=3, start_s=4.0, end_s=6.0, text="C"),
    ]
    speech_regions = [(0.0, 6.0)]
    retimed, dropped = retime_cues(cues, speech_regions, audio_speedup=1.15)
    assert dropped == []
    # Original (0.0, 2.0, 4.0, 6.0) → divided by 1.15 → (0.0, 1.739, 3.478, 5.217)
    assert retimed[0].start_s == pytest.approx(0.0, abs=0.001)
    assert retimed[0].end_s == pytest.approx(2.0 / 1.15, abs=0.001)
    assert retimed[1].start_s == pytest.approx(2.0 / 1.15, abs=0.001)
    assert retimed[2].end_s == pytest.approx(6.0 / 1.15, abs=0.001)
