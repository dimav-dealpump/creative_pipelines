"""Tests for `smm render-source` subcommand."""
from __future__ import annotations

import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

from smm.cli_render_source import render_source_cmd
from smm.heygen.client import HeygenArtifacts
from smm.source_prep import TrimResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_render_source_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "render-source", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "script" in r.stdout
    assert "--avatar" in r.stdout
    assert "--voice" in r.stdout


def test_render_source_cmd_invokes_heygen_then_optional_trim(monkeypatch, tmp_path):
    """render-source runs HeyGen + (by default) silence trim, but NOT extract or compose."""
    calls = {"heygen": 0, "trim": 0}

    def fake_render(script, avatar, voice, out_dir, **kw):
        calls["heygen"] += 1
        out_dir = Path(out_dir)
        v = out_dir / "source.mp4"
        s = out_dir / "source.srt"
        v.write_bytes(b"\x00")
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,000\nx\n", encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=1.0)

    def fake_trim(src_v, src_s, out_v, out_s, **kw):
        calls["trim"] += 1
        Path(out_v).write_bytes(b"\x00")
        Path(out_s).write_text(Path(src_s).read_text(), encoding="utf-8")
        return TrimResult(
            out_video=Path(out_v), out_srt=Path(out_s),
            removed_total_s=0.0, speech_regions=[(0.0, 1.0)],
            new_duration_s=1.0, dropped_cue_indices=[],
        )

    monkeypatch.setattr("smm.cli_render_source._heygen_render", fake_render)
    monkeypatch.setattr("smm.cli_render_source._trim_silence", fake_trim)

    script = tmp_path / "x.txt"
    script.write_text("Red.", encoding="utf-8")
    out_dir = tmp_path / "rd"
    args = Namespace(
        script=str(script), out=str(out_dir),
        avatar="a", voice="b", skip_silence_trim=False,
    )
    rc = render_source_cmd(args)
    assert rc == 0
    assert calls == {"heygen": 1, "trim": 1}


def test_render_source_skip_silence_trim_flag(monkeypatch, tmp_path):
    calls = {"trim": 0}

    def fake_render(script, avatar, voice, out_dir, **kw):
        out_dir = Path(out_dir)
        v = out_dir / "source.mp4"
        v.write_bytes(b"\x00")
        s = out_dir / "source.srt"
        s.write_text("1\n00:00:00,500 --> 00:00:01,000\nx\n", encoding="utf-8")
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=1.0)

    def fake_trim(*a, **k):
        calls["trim"] += 1
    monkeypatch.setattr("smm.cli_render_source._heygen_render", fake_render)
    monkeypatch.setattr("smm.cli_render_source._trim_silence", fake_trim)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    args = Namespace(
        script=str(script), out=str(tmp_path / "rd"),
        avatar="a", voice="b", skip_silence_trim=True,
    )
    assert render_source_cmd(args) == 0
    assert calls == {"trim": 0}
