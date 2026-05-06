"""Tests for `smm reel` subcommand."""
from __future__ import annotations

import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

from smm.cli_reel import reel_cmd
from smm.orchestrator import OrchestratorError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_reel_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "reel", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "script" in r.stdout
    assert "--out" in r.stdout or "-o" in r.stdout
    assert "--no-cache" in r.stdout
    assert "--skip-silence-trim" in r.stdout


def test_reel_cmd_invokes_orchestrator(monkeypatch, tmp_path):
    """The reel CLI should call orchestrator.reel with the parsed args."""
    captured = {}

    def fake_reel(script_path, out_path, **kw):
        captured["script_path"] = script_path
        captured["out_path"] = out_path
        captured.update(kw)
        return out_path

    monkeypatch.setattr("smm.cli_reel.reel", fake_reel)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    out = tmp_path / "reel.mp4"
    args = Namespace(
        script=str(script), out=str(out),
        avatar=None, voice=None, run_dir=None,
        skip_silence_trim=False, no_cache=False,
        speed=1.0, audio_speedup=1.0,
    )
    rc = reel_cmd(args)
    assert rc == 0
    assert captured["script_path"] == Path(str(script))
    assert captured["out_path"] == Path(str(out))
    assert captured["avatar_id"] is None
    assert captured["skip_silence_trim"] is False
    assert captured["no_cache"] is False


def test_reel_cmd_propagates_orchestrator_error(monkeypatch, tmp_path):
    """OrchestratorError → exit 1 with message on stderr; no traceback."""
    def boom(*a, **k):
        raise OrchestratorError(
            stage="extract", run_dir=tmp_path,
            cause=RuntimeError("LLM down"),
        )
    monkeypatch.setattr("smm.cli_reel.reel", boom)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    args = Namespace(
        script=str(script), out=str(tmp_path / "out.mp4"),
        avatar=None, voice=None, run_dir=None,
        skip_silence_trim=False, no_cache=False,
        speed=1.0, audio_speedup=1.0,
    )
    rc = reel_cmd(args)
    assert rc == 1


def test_reel_cmd_missing_script_returns_2(tmp_path):
    args = Namespace(
        script=str(tmp_path / "missing.txt"),
        out=str(tmp_path / "out.mp4"),
        avatar=None, voice=None, run_dir=None,
        skip_silence_trim=False, no_cache=False,
        speed=1.0, audio_speedup=1.0,
    )
    assert reel_cmd(args) == 2


def _orchestrator_args(tmp_path):
    script = tmp_path / "x.txt"
    script.write_text("Red.")
    return Namespace(
        script=str(script), out=str(tmp_path / "out.mp4"),
        avatar=None, voice=None, run_dir=None,
        skip_silence_trim=False, no_cache=False,
        speed=1.0, audio_speedup=1.0,
    )


def test_reel_cmd_recolor_error_returns_5(monkeypatch, tmp_path):
    """OrchestratorError(cause=RecolorError) → exit 5 (parity with smm render)."""
    from smm.recolor import RecolorError

    def boom(*a, **k):
        raise OrchestratorError(
            stage="compose", run_dir=tmp_path,
            cause=RecolorError("Gemini quota exhausted"),
        )
    monkeypatch.setattr("smm.cli_reel.reel", boom)
    rc = reel_cmd(_orchestrator_args(tmp_path))
    assert rc == 5


def test_reel_cmd_compositor_error_returns_6(monkeypatch, tmp_path):
    """OrchestratorError(cause=CompositorError) → exit 6 (parity with smm render)."""
    from smm.compositor.ffmpeg_graph import CompositorError

    def boom(*a, **k):
        raise OrchestratorError(
            stage="compose", run_dir=tmp_path,
            cause=CompositorError("SFX library missing"),
        )
    monkeypatch.setattr("smm.cli_reel.reel", boom)
    rc = reel_cmd(_orchestrator_args(tmp_path))
    assert rc == 6
