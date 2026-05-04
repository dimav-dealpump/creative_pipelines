"""Unit tests for src/smm/orchestrator.py.

All tests use mocked stage boundaries — no HeyGen network, no ffmpeg subprocess,
no LLM calls. Real-pipeline smoke lives in tests/integration/test_smm_orchestrator_real.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.brief import (
    Brief,
    CompositorConfig,
    Half,
    Outro,
    Segment,
)
from smm.extraction import ExtractionResult
from smm.orchestrator import (
    OrchestratorError,
    _assemble_brief,
    _default_run_dir,
    _run_stage,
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


# -- _assemble_brief --------------------------------------------------------

def _make_extraction_result_with_outro() -> ExtractionResult:
    segs = [
        Segment(cue_range=[1, 1], base="red",
                halves=[Half(contrast="black", adj="bold"),
                        Half(contrast="cream", adj="elegant")]),
    ]
    outro = Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                  cta_subtitle='COMMENT "QUIZ" → BIO')
    return ExtractionResult(segments=segs, outro=outro)


def test_assemble_brief_minimum_fields():
    """Without trim, schema_version=1, source/heygen/artifacts populated."""
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="Red and black is bold. FIND YOUR STYLE.",
        avatar_id="abc", voice_id="xyz",
        video_path=Path("/runs/x/source.mp4"),
        srt_path=Path("/runs/x/source.srt"),
        duration_s=12.5,
        trim_result=None,
        extraction=er,
    )
    assert isinstance(brief, Brief)
    assert brief.schema_version == 1
    assert brief.source.script.startswith("Red and black")
    assert brief.source.heygen.avatar_id == "abc"
    assert brief.source.heygen.voice_id == "xyz"
    assert brief.source.heygen.aspect_ratio == "9:16"
    assert brief.source.artifacts.video_path == "/runs/x/source.mp4"
    assert brief.source.artifacts.srt_path == "/runs/x/source.srt"
    assert brief.source.artifacts.duration_s == 12.5
    assert brief.trim is None
    assert brief.segments == er.segments
    assert brief.outro == er.outro
    assert isinstance(brief.compositor, CompositorConfig)


def test_assemble_brief_with_trim_result():
    """With a TrimResult, brief.trim is populated and source.artifacts points at trimmed paths."""
    from smm.source_prep import TrimResult
    er = _make_extraction_result_with_outro()
    tr = TrimResult(
        out_video=Path("/runs/x/trimmed.mp4"),
        out_srt=Path("/runs/x/trimmed.srt"),
        removed_total_s=2.1,
        speech_regions=[(0.0, 5.0), (6.0, 10.0)],
        new_duration_s=9.0,
        dropped_cue_indices=[],
    )
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/runs/x/source.mp4"),
        srt_path=Path("/runs/x/source.srt"),
        duration_s=12.5, trim_result=tr, extraction=er,
    )
    assert brief.trim is not None
    assert brief.trim.applied is True
    assert brief.trim.removed_total_s == 2.1
    assert brief.trim.trimmed_video_path == "/runs/x/trimmed.mp4"
    assert brief.trim.retimed_srt_path == "/runs/x/trimmed.srt"
    # Downstream (compositor) reads source.artifacts — must point at trimmed paths
    assert brief.source.artifacts.video_path == "/runs/x/trimmed.mp4"
    assert brief.source.artifacts.srt_path == "/runs/x/trimmed.srt"
    assert brief.source.artifacts.duration_s == 9.0


def test_assemble_brief_no_outro():
    """ExtractionResult with outro=None → brief.outro is None."""
    er = ExtractionResult(
        segments=[Segment(cue_range=[1, 1], base="red",
                          halves=[Half(contrast="black", adj="b"),
                                  Half(contrast="cream", adj="c")])],
        outro=None,
    )
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
    )
    assert brief.outro is None


def test_assemble_brief_aspect_ratio_kw_overrides_default():
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
        aspect_ratio="16:9",
    )
    assert brief.source.heygen.aspect_ratio == "16:9"


# -- _run_stage -------------------------------------------------------------

def test_run_stage_invokes_callable_when_artifacts_missing(tmp_path):
    """Artifact missing → callable runs; return value propagates."""
    art = tmp_path / "out.mp4"
    calls = []

    def stage_fn():
        art.write_bytes(b"x")
        calls.append(1)
        return "stage-output"

    result = _run_stage(
        name="render-source",
        artifacts=[art],
        run_dir=tmp_path,
        no_cache=False,
        fn=stage_fn,
    )
    assert calls == [1]
    assert result == "stage-output"


def test_run_stage_skips_when_all_artifacts_exist(tmp_path):
    """All artifacts present + no_cache=False → fn never called, returns None."""
    art = tmp_path / "out.mp4"
    art.write_bytes(b"x")
    calls = []

    def stage_fn():
        calls.append(1)
        return "should-not-see-this"

    result = _run_stage(
        name="render-source",
        artifacts=[art],
        run_dir=tmp_path,
        no_cache=False,
        fn=stage_fn,
    )
    assert calls == []
    assert result is None


def test_run_stage_runs_when_only_some_artifacts_present(tmp_path):
    """If any required artifact is missing → run."""
    art1 = tmp_path / "a.mp4"
    art2 = tmp_path / "b.srt"
    art1.write_bytes(b"x")
    # art2 missing
    calls = []

    def stage_fn():
        art2.write_bytes(b"y")
        calls.append(1)
        return "ran"

    result = _run_stage(
        name="silence-trim", artifacts=[art1, art2],
        run_dir=tmp_path, no_cache=False, fn=stage_fn,
    )
    assert calls == [1]
    assert result == "ran"


def test_run_stage_no_cache_forces_rerun(tmp_path):
    """no_cache=True → fn always called regardless of artifact existence."""
    art = tmp_path / "out.mp4"
    art.write_bytes(b"x")
    calls = []

    def stage_fn():
        calls.append(1)
        return "rerun"

    result = _run_stage(
        name="extract", artifacts=[art],
        run_dir=tmp_path, no_cache=True, fn=stage_fn,
    )
    assert calls == [1]
    assert result == "rerun"


def test_run_stage_wraps_exceptions_in_orchestrator_error(tmp_path):
    """Any exception from fn becomes OrchestratorError(stage=name, run_dir=run_dir)."""
    def boom():
        raise RuntimeError("HeyGen 500")

    with pytest.raises(OrchestratorError) as ei:
        _run_stage(
            name="render-source",
            artifacts=[tmp_path / "missing.mp4"],
            run_dir=tmp_path, no_cache=False, fn=boom,
        )
    assert ei.value.stage == "render-source"
    assert ei.value.run_dir == tmp_path
    assert isinstance(ei.value.cause, RuntimeError)
    assert "HeyGen 500" in str(ei.value)


def test_run_stage_does_not_wrap_orchestrator_error(tmp_path):
    """Already-wrapped errors propagate unchanged (no double-wrapping)."""
    inner = OrchestratorError(stage="x", run_dir=tmp_path, cause=RuntimeError("y"))

    def boom():
        raise inner

    with pytest.raises(OrchestratorError) as ei:
        _run_stage(
            name="extract", artifacts=[tmp_path / "missing.yaml"],
            run_dir=tmp_path, no_cache=False, fn=boom,
        )
    assert ei.value is inner
