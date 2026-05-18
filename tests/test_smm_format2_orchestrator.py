"""Format-2 orchestrator — Format2Error + helpers + stage glue.

WS5 orchestrator wires stages A-F (heygen, portraits, matte, splice,
overlays, compose) via _run_stage with artifact-presence-gated resume
and Format2Error wrapping for any non-Format2 peer exception.

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

import logging
from unittest import mock

import pytest

from smm.format2.orchestrator import (
    Format2Error,
    _attach_run_log,
    _default_run_dir,
    _run_stage,
    _slugify,
)


# ---------------------------------------------------------------------------
# Format2Error
# ---------------------------------------------------------------------------

def test_format2_error_is_runtime_error():
    assert issubclass(Format2Error, RuntimeError)


def test_format2_error_attrs(tmp_path):
    cause = ValueError("boom")
    e = Format2Error(stage="splice", run_dir=tmp_path, cause=cause)
    assert e.stage == "splice"
    assert e.run_dir == tmp_path
    assert e.cause is cause


def test_format2_error_message_contains_stage_and_run_dir(tmp_path):
    e = Format2Error(stage="overlays", run_dir=tmp_path, cause=RuntimeError("x"))
    msg = str(e)
    assert "overlays" in msg
    assert str(tmp_path) in msg
    assert "Inspect artifacts" in msg


# ---------------------------------------------------------------------------
# _slugify
# ---------------------------------------------------------------------------

def test_slugify_lowercase_and_dash_collapse():
    assert _slugify("Jessica Alba") == "jessica-alba"
    assert _slugify("  Multiple   spaces  ") == "multiple-spaces"
    assert _slugify("With/punct! and?") == "with-punct-and"


def test_slugify_truncates_to_max_len():
    long_name = "a" * 200
    out = _slugify(long_name, max_len=80)
    assert len(out) == 80


def test_slugify_raises_on_empty_or_pure_punct():
    with pytest.raises(ValueError, match="slug-able"):
        _slugify("!!!")
    with pytest.raises(ValueError, match="slug-able"):
        _slugify("")


# ---------------------------------------------------------------------------
# _default_run_dir
# ---------------------------------------------------------------------------

def test_default_run_dir_format(monkeypatch):
    from smm import paths as smm_paths
    monkeypatch.setattr(
        "smm.format2.orchestrator._today_iso",
        lambda: "2026-05-14",
    )
    out = _default_run_dir("Jessica Alba")
    assert out == smm_paths.HEYGEN_RUNS_DIR / "2026-05-14_format2_jessica-alba"


# ---------------------------------------------------------------------------
# _run_stage — skip on artifacts present
# ---------------------------------------------------------------------------

def test_run_stage_skips_when_all_artifacts_exist(tmp_path):
    a1 = tmp_path / "a"
    a1.write_text("x")
    a2 = tmp_path / "b"
    a2.write_text("x")
    fn = mock.Mock(return_value="should-not-run")
    result = _run_stage(name="t", artifacts=[a1, a2],
                       run_dir=tmp_path, no_cache=False, fn=fn)
    assert result is None
    fn.assert_not_called()


def test_run_stage_runs_when_any_artifact_missing(tmp_path):
    a1 = tmp_path / "a"
    a1.write_text("x")
    a2 = tmp_path / "b"  # missing
    fn = mock.Mock(return_value="ran")
    result = _run_stage(name="t", artifacts=[a1, a2],
                       run_dir=tmp_path, no_cache=False, fn=fn)
    assert result == "ran"
    fn.assert_called_once()


def test_run_stage_runs_when_no_cache_even_if_artifacts_exist(tmp_path):
    a1 = tmp_path / "a"
    a1.write_text("x")
    fn = mock.Mock(return_value="ran")
    result = _run_stage(name="t", artifacts=[a1],
                       run_dir=tmp_path, no_cache=True, fn=fn)
    assert result == "ran"
    fn.assert_called_once()


def test_run_stage_runs_when_artifacts_list_empty(tmp_path):
    """Empty artifacts list = always run (no resume signal)."""
    fn = mock.Mock(return_value="ran")
    result = _run_stage(name="t", artifacts=[],
                       run_dir=tmp_path, no_cache=False, fn=fn)
    assert result == "ran"
    fn.assert_called_once()


# ---------------------------------------------------------------------------
# _run_stage — exception wrapping
# ---------------------------------------------------------------------------

def test_run_stage_wraps_unexpected_exception_in_format2_error(tmp_path):
    def boom():
        raise ValueError("kaboom")
    with pytest.raises(Format2Error) as exc:
        _run_stage(name="splice", artifacts=[], run_dir=tmp_path,
                   no_cache=False, fn=boom)
    assert exc.value.stage == "splice"
    assert exc.value.run_dir == tmp_path
    assert isinstance(exc.value.cause, ValueError)


def test_run_stage_passes_through_format2_error(tmp_path):
    inner = Format2Error(stage="other", run_dir=tmp_path,
                         cause=RuntimeError("pre-wrapped"))
    def boom():
        raise inner
    with pytest.raises(Format2Error) as exc:
        _run_stage(name="splice", artifacts=[], run_dir=tmp_path,
                   no_cache=False, fn=boom)
    # Pass-through: stage stays "other", not "splice".
    assert exc.value is inner


def test_run_stage_wraps_peer_format2_error_types(tmp_path):
    """Format2*Error peer types (Format2BriefError, Format2SpliceError, etc)
    are NOT subclasses of Format2Error — they get wrapped just like any other
    exception. The peer type stays accessible via .cause."""
    from smm.format2.splice import Format2SpliceError
    def boom():
        raise Format2SpliceError("clip too long")
    with pytest.raises(Format2Error) as exc:
        _run_stage(name="splice", artifacts=[], run_dir=tmp_path,
                   no_cache=False, fn=boom)
    assert exc.value.stage == "splice"
    assert isinstance(exc.value.cause, Format2SpliceError)


# ---------------------------------------------------------------------------
# _attach_run_log
# ---------------------------------------------------------------------------

def test_attach_run_log_writes_orchestrator_log(tmp_path):
    log_path = tmp_path / "orchestrator.log"
    smm_logger = logging.getLogger("smm.test_attach")
    with _attach_run_log(tmp_path):
        smm_logger.info("hello world")
    assert log_path.is_file()
    content = log_path.read_text()
    assert "hello world" in content
    assert "smm.test_attach" in content


def test_attach_run_log_detaches_on_exit(tmp_path):
    smm_logger = logging.getLogger("smm.test_detach")
    with _attach_run_log(tmp_path):
        pass
    smm_logger.info("after exit — should NOT land in orchestrator.log")
    content = (tmp_path / "orchestrator.log").read_text()
    assert "after exit" not in content


def test_attach_run_log_creates_run_dir(tmp_path):
    nested = tmp_path / "nested" / "run"
    with _attach_run_log(nested):
        pass
    assert nested.is_dir()
    assert (nested / "orchestrator.log").is_file()
