"""Real-ffmpeg integration smoke for the orchestrator.

Mocks the network seams (HeyGen client, LLM extractor) but lets silence_trim
and render_brief run under real ffmpeg. Verifies:
    1. The full run-dir layout is produced (source/trimmed/brief/reel).
    2. The brief.yaml validates against the palette.
    3. The reel.mp4 is non-trivial.

Gated behind RUN_FFMPEG=1 because it generates a fresh sample mp4 via lavfi
and runs three ffmpeg passes (silencedetect, trim+concat, compose).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

requires_ffmpeg = pytest.mark.skipif(
    os.environ.get("RUN_FFMPEG") != "1"
    or shutil.which("ffmpeg") is None
    or shutil.which("ffprobe") is None,
    reason="set RUN_FFMPEG=1 and ensure ffmpeg+ffprobe on PATH",
)


def _make_source_fixture(out_dir: Path) -> tuple[Path, Path]:
    """Generate source.mp4 + source.srt at out_dir.

    4s tone, 1s silence, 5s tone (matches the silence_trim integration fixture).
    SRT cues align with the speech regions and reference palette colors so the
    fake LLM can produce a valid extraction result.
    """
    src_video = out_dir / "source.mp4"
    src_srt = out_dir / "source.srt"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-filter_complex",
        "sine=frequency=440:sample_rate=44100:duration=4[a0];"
        "anullsrc=r=44100:cl=mono:duration=1[a1];"
        "sine=frequency=440:sample_rate=44100:duration=5[a2];"
        "[a0][a1][a2]concat=n=3:v=0:a=1[aout];"
        "color=c=black:s=1080x1920:r=25:d=10[vout]",
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(src_video),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    src_srt.write_text(
        "1\n00:00:00,500 --> 00:00:03,500\nRed and black is bold.\n\n"
        "2\n00:00:06,000 --> 00:00:09,000\nFind your style.\n",
        encoding="utf-8",
    )
    return src_video, src_srt


@requires_ffmpeg
def test_orchestrator_full_run_real_ffmpeg(monkeypatch, tmp_path):
    import smm.orchestrator as orch
    from smm.brief import Half, Outro, Segment, load_brief, validate_brief
    from smm.extraction import ExtractionResult
    from smm.heygen.client import HeygenArtifacts
    from smm.heygen.srt import parse_srt
    from smm.pantone import load_palette

    run_dir = tmp_path / "run"

    def fake_heygen_render(script, avatar, voice, out_dir, **kw):
        v, s = _make_source_fixture(Path(out_dir))
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(v)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=float(out.stdout.strip()))

    monkeypatch.setattr(orch, "_heygen_render", fake_heygen_render)

    def fake_extract(script, cues, palette, *, llm):
        return ExtractionResult(
            segments=[
                Segment(cue_range=[1, 1], base="red",
                        halves=[Half(contrast="black", adj="bold"),
                                Half(contrast="cream", adj="elegant")]),
            ],
            outro=Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                        cta_subtitle='COMMENT "QUIZ" → BIO'),
        )
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())

    script = tmp_path / "color-combos.txt"
    script.write_text(
        "Red and black is bold.\nFind your style.", encoding="utf-8",
    )
    out = tmp_path / "reel.mp4"

    result = orch.reel(
        script, out,
        avatar_id="avatar_x", voice_id="voice_y", run_dir=run_dir,
    )
    assert result == out

    assert (run_dir / "script.txt").exists()
    assert (run_dir / "source.mp4").exists()
    assert (run_dir / "source.srt").exists()
    assert (run_dir / "trimmed.mp4").exists()
    assert (run_dir / "trimmed.srt").exists()
    assert (run_dir / "brief.yaml").exists()
    assert (run_dir / "orchestrator.log").exists()
    assert out.exists() and out.stat().st_size > 1000

    brief = load_brief(run_dir / "brief.yaml")
    cues = parse_srt(brief.source.artifacts.srt_path)
    palette = load_palette()
    validate_brief(brief, palette=palette, srt_cues=cues)
    assert brief.source.artifacts.video_path.endswith("trimmed.mp4")
    assert brief.trim is not None and brief.trim.applied is True


@requires_ffmpeg
def test_orchestrator_resume_skips_completed_stages(monkeypatch, tmp_path):
    """Re-running with the same run_dir + no `--no-cache` skips finished stages."""
    import smm.orchestrator as orch
    from smm.brief import Half, Outro, Segment
    from smm.extraction import ExtractionResult
    from smm.heygen.client import HeygenArtifacts

    run_dir = tmp_path / "run"
    out = tmp_path / "reel.mp4"
    script = tmp_path / "x.txt"
    script.write_text("Red and black. Find your style.")

    heygen_calls = []

    def fake_heygen_render(script, avatar, voice, out_dir, **kw):
        v, s = _make_source_fixture(Path(out_dir))
        heygen_calls.append(1)
        out_p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(v)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return HeygenArtifacts(video_path=v, srt_path=s,
                               duration_s=float(out_p.stdout.strip()))

    extract_calls = []

    def fake_extract(script, cues, palette, *, llm):
        extract_calls.append(1)
        return ExtractionResult(
            segments=[Segment(cue_range=[1, 1], base="red",
                              halves=[Half(contrast="black", adj="bold"),
                                      Half(contrast="cream", adj="elegant")])],
            outro=Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                        cta_subtitle='COMMENT "QUIZ" → BIO'),
        )

    monkeypatch.setattr(orch, "_heygen_render", fake_heygen_render)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())

    orch.reel(script, out, avatar_id="a", voice_id="b", run_dir=run_dir)
    assert heygen_calls == [1] and extract_calls == [1]

    out.unlink()
    orch.reel(script, out, avatar_id="a", voice_id="b", run_dir=run_dir)
    assert heygen_calls == [1], "render-source should have been skipped"
    assert extract_calls == [1], "extract should have been skipped"
    assert out.exists()
