"""Unit tests for src/smm/orchestrator.py.

All tests use mocked stage boundaries — no HeyGen network, no ffmpeg subprocess,
no LLM calls. Real-pipeline smoke lives in tests/integration/test_smm_orchestrator_real.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.orchestrator import (
    OrchestratorError,
    _default_run_dir,
    _slugify,
)


# -- OrchestratorError ------------------------------------------------------

def test_orchestrator_error_is_runtime_error():
    assert issubclass(OrchestratorError, RuntimeError)


def test_orchestrator_error_carries_stage_run_dir_and_cause():
    cause = ValueError("boom")
    e = OrchestratorError(stage="render-source", run_dir=Path("/runs/x"), cause=cause)
    assert e.stage == "render-source"
    assert e.run_dir == Path("/runs/x")
    assert e.cause is cause


def test_orchestrator_error_message_includes_stage_run_dir_and_cause():
    e = OrchestratorError(
        stage="extract", run_dir=Path("/runs/abc"), cause=RuntimeError("LLM 503"),
    )
    s = str(e)
    assert "extract" in s
    assert "/runs/abc" in s
    assert "LLM 503" in s
    assert "smm reel" in s.lower()  # actionable next step


def test_orchestrator_error_from_raise_preserves_cause():
    """Raising with `from` preserves __cause__ so traceback users see the chain."""
    inner = RuntimeError("inner failure")
    try:
        raise OrchestratorError(
            stage="silence-trim", run_dir=Path("/r"), cause=inner,
        ) from inner
    except OrchestratorError as e:
        assert e.__cause__ is inner


# -- _slugify ----------------------------------------------------------------

def test_slugify_basic_lowercases_and_dashes():
    assert _slugify("Color Combos") == "color-combos"


def test_slugify_strips_punctuation():
    assert _slugify("hello, world! v2.mp4") == "hello-world-v2-mp4"


def test_slugify_collapses_runs_of_separators():
    assert _slugify("a   b___c---d") == "a-b-c-d"


def test_slugify_strips_leading_trailing_separators():
    assert _slugify("___red and black___") == "red-and-black"


def test_slugify_empty_or_pure_punctuation_raises():
    with pytest.raises(ValueError):
        _slugify("")
    with pytest.raises(ValueError):
        _slugify("!!!")


def test_slugify_truncates_long_input():
    long = "a" * 200
    out = _slugify(long, max_len=60)
    assert len(out) <= 60
    assert out == "a" * 60


# -- _default_run_dir --------------------------------------------------------

def test_default_run_dir_uses_date_and_script_stem(tmp_path, monkeypatch):
    """Default layout: <HEYGEN_RUNS_DIR>/<YYYY-MM-DD>_<slug>/."""
    monkeypatch.setattr(
        "smm.orchestrator._today_iso", lambda: "2026-05-04",
    )
    script = tmp_path / "Color_Combos_v2.txt"
    script.write_text("hello", encoding="utf-8")
    rd = _default_run_dir(script)
    # Anchored under HEYGEN_RUNS_DIR (PROJECT_ROOT/assets/smm/runs/)
    from smm.paths import HEYGEN_RUNS_DIR
    assert rd.parent == HEYGEN_RUNS_DIR
    assert rd.name == "2026-05-04_color-combos-v2"


def test_default_run_dir_handles_punctuated_stem(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "smm.orchestrator._today_iso", lambda: "2026-05-04",
    )
    script = tmp_path / "Pink, White & Navy!.txt"
    script.write_text("hi", encoding="utf-8")
    rd = _default_run_dir(script)
    assert rd.name == "2026-05-04_pink-white-navy"
