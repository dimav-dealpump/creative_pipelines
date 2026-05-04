"""Tests for `smm extract` subcommand."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(PROJECT_ROOT / "src")
ENV = {**os.environ, "PYTHONPATH": SRC_PATH}
FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "smm"
EXTRACTION_FIX = FIXTURE_DIR / "extraction"


def test_smm_extract_help_runs():
    r = subprocess.run([sys.executable, "-m", "smm", "extract", "--help"],
                       capture_output=True, text=True, env=ENV,
                       cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    assert "script" in r.stdout
    assert "srt" in r.stdout.lower()


def test_extract_cmd_writes_yaml_with_segments_and_outro(tmp_path, monkeypatch):
    """Inject a fake LLM and verify the CLI emits valid segments+outro YAML."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    canned = (EXTRACTION_FIX / "canned_response_happy.json").read_text()

    class FakeLLM:
        def complete(self, *, system: str, user: str) -> str:
            return canned

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: FakeLLM()
    )

    out_path = tmp_path / "extracted.yaml"
    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=str(out_path),
    )
    rc = extract_cmd(args)
    assert rc == 0
    assert out_path.exists()
    data = yaml.safe_load(out_path.read_text())
    assert "segments" in data
    assert len(data["segments"]) == 6
    assert data["segments"][0]["base"] == "red"
    assert "outro" in data
    assert data["outro"]["text"] == "FIND YOUR STYLE"


def test_extract_cmd_stdout_when_no_out_arg(tmp_path, monkeypatch, capsys):
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    canned = (EXTRACTION_FIX / "canned_response_happy.json").read_text()

    class FakeLLM:
        def complete(self, *, system: str, user: str) -> str:
            return canned

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: FakeLLM()
    )

    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=None,
    )
    rc = extract_cmd(args)
    assert rc == 0
    captured = capsys.readouterr()
    data = yaml.safe_load(captured.out)
    assert "segments" in data


def test_extract_cmd_propagates_extraction_error(tmp_path, monkeypatch):
    """A malformed LLM response surfaces as a non-zero exit."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    class BrokenLLM:
        def complete(self, *, system: str, user: str) -> str:
            return "not json"

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: BrokenLLM()
    )

    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=str(tmp_path / "out.yaml"),
    )
    rc = extract_cmd(args)
    assert rc == 1


def test_extract_cmd_missing_script_returns_2(tmp_path):
    """Missing script file → exit 2 (input error)."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace
    args = Namespace(
        script=str(tmp_path / "no_such.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=None,
    )
    assert extract_cmd(args) == 2


def test_extract_cmd_missing_srt_returns_2(tmp_path):
    """Missing SRT file → exit 2 (input error)."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace
    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(tmp_path / "no_such.srt"),
        out=None,
    )
    assert extract_cmd(args) == 2


def test_extract_cmd_omits_outro_when_no_outro(tmp_path, monkeypatch):
    """When LLM emits no outro, YAML has no `outro:` key."""
    import json
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    # Build a canned response with all 8 cues as segments and no outro.
    canned = json.dumps({
        "segments": [
            {"cue_range": [i, i], "base": "red",
             "halves": [{"contrast": "black", "adj": "x"},
                        {"contrast": "cream", "adj": "y"}]}
            for i in range(1, 9)
        ]
    })

    class FakeLLM:
        def complete(self, *, system: str, user: str) -> str:
            return canned

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: FakeLLM()
    )

    out_path = tmp_path / "extracted.yaml"
    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=str(out_path),
    )
    rc = extract_cmd(args)
    assert rc == 0
    data = yaml.safe_load(out_path.read_text())
    assert "outro" not in data
    assert len(data["segments"]) == 8


def test_extract_cmd_unexpected_exception_returns_1(tmp_path, monkeypatch):
    """LLM raising a bare Exception (e.g. SDK APIError before our wrap) → rc=1, no traceback."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace

    class WeirdLLM:
        def complete(self, *, system: str, user: str) -> str:
            raise Exception("totally unexpected SDK error")

    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client", lambda: WeirdLLM()
    )

    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=str(tmp_path / "out.yaml"),
    )
    rc = extract_cmd(args)
    assert rc == 1


def test_extract_cmd_missing_api_key_returns_1(tmp_path, monkeypatch):
    """Missing GEMINI_API_KEY → ValueError caught → exit 1 with clean message."""
    from smm.cli_extract import extract_cmd
    from argparse import Namespace
    from smm.extraction.gemini_client import GeminiClient

    # Force the default factory to return a client with no api_key.
    monkeypatch.setattr(
        "smm.cli_extract._build_default_llm_client",
        lambda: GeminiClient(api_key=""),
    )

    args = Namespace(
        script=str(EXTRACTION_FIX / "sample_script.txt"),
        srt=str(FIXTURE_DIR / "full_sample.srt"),
        out=str(tmp_path / "out.yaml"),
    )
    rc = extract_cmd(args)
    assert rc == 1
