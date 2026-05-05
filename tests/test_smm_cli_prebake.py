"""Tests for the `smm prebake` subcommand stub.

Per sub-spec 07 plan Q2: prebake is wired but returns rc=2 with a clear
'not implemented in v1' message. Sub-spec 05 (color-matched models)
shipped the recolor cache itself but deferred the offline batch-fill CLI;
full prebake implementation is parked for a future sub-spec.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}


def test_smm_prebake_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "prebake", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "colors" in r.stdout.lower()


def test_smm_prebake_returns_not_implemented(tmp_path):
    """Running prebake currently returns 2 + stderr message."""
    colors = tmp_path / "colors.txt"
    colors.write_text("red black\n")
    r = subprocess.run(
        [sys.executable, "-m", "smm", "prebake", str(colors)],
        capture_output=True, text=True, env=ENV,
        cwd=str(PROJECT_ROOT),
    )
    assert r.returncode == 2
    assert "not implemented" in r.stderr.lower()
    # Stub message points operators at the lazy-fill workaround
    assert "smm reel" in r.stderr
