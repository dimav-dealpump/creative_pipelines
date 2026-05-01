import os
import subprocess
import sys
from pathlib import Path

import pytest


# Project quirk: the source layout requires PYTHONPATH=src for
# `python -m smm` invocations. All subprocess CLI tests need this.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "render" in r.stdout


def test_smm_render_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "render", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "brief" in r.stdout
    assert "--out" in r.stdout or "-o" in r.stdout


def test_smm_render_help_shows_legacy_rng():
    r = subprocess.run([sys.executable, "-m", "smm", "render", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "--legacy-rng" in r.stdout


def test_smm_render_missing_brief_fails(tmp_path):
    out = tmp_path / "out.mp4"
    r = subprocess.run(
        [sys.executable, "-m", "smm", "render", "/nonexistent.yaml",
         "-o", str(out)],
        capture_output=True, text=True, env=ENV,
        cwd=str(PROJECT_ROOT),
    )
    assert r.returncode != 0


def test_render_cmd_validates_brief(monkeypatch, tmp_path):
    """The CLI should call validate_brief; injecting a bad brief fails fast."""
    from smm.cli_render import render_cmd
    from argparse import Namespace

    # Use a brief with an invalid color
    fix = Path("tests/fixtures/smm/sample_brief.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text(fix.read_text().replace("base: red", "base: chartreuse"))

    args = Namespace(
        brief=str(bad), out=str(tmp_path / "out.mp4"),
        rebuild_matte=False, rebuild_overlays=False, legacy_rng=False,
    )
    rc = render_cmd(args)
    assert rc != 0
