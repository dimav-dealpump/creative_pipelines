"""Unit tests for src/smm/orchestrator.py.

All tests use mocked stage boundaries — no HeyGen network, no ffmpeg subprocess,
no LLM calls. Real-pipeline smoke lives in tests/integration/test_smm_orchestrator_real.py.
"""
from __future__ import annotations

import shutil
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
from smm.heygen.client import HeygenArtifacts
from smm.orchestrator import (
    OrchestratorError,
    _assemble_brief,
    _default_run_dir,
    _run_stage,
    _slugify,
    reel,
)
from smm.source_prep import TrimResult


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


def test_assemble_brief_populates_outro_template_defaults_when_outro_present():
    """Sub-spec 06: when extraction.outro is present, brief.compositor.outro_template
    must point at the canonical endcard clips so validate_brief passes — orchestrator
    can't ship null paths."""
    from smm.paths import ENDCARD_CLOTHES_CLIP, ENDCARD_QUIZ_CLIP
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
    )
    ot = brief.compositor.outro_template
    assert ot.clothes_clip_path == str(ENDCARD_CLOTHES_CLIP)
    assert ot.quiz_clip_path == str(ENDCARD_QUIZ_CLIP)


def test_assemble_brief_outro_template_kw_overrides_default():
    """Callers can pass explicit clothes/quiz paths to override the canonical defaults."""
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
        clothes_clip_path="/custom/clothes.mp4",
        quiz_clip_path="/custom/quiz.mp4",
    )
    ot = brief.compositor.outro_template
    assert ot.clothes_clip_path == "/custom/clothes.mp4"
    assert ot.quiz_clip_path == "/custom/quiz.mp4"


def test_assemble_brief_defaults_to_demo_slide_transitions():
    """Sub-spec 06b: orchestrator default is the demo slide pattern, not the
    schema's conservative all-alpha_fade. Regression: cobalt.mp4 looked
    transition-less 2026-05-12 because the orchestrator never set slides."""
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
    )
    t = brief.compositor.transitions
    assert t.left_card == "slide_left"
    assert t.right_card == "slide_right"
    assert t.model_row == "slide_down"
    assert t.caption == "alpha_fade"


def test_assemble_brief_transitions_kw_overrides_default():
    """Callers can pass an explicit TransitionsConfig to override the slide default."""
    from smm.brief import TransitionsConfig
    er = _make_extraction_result_with_outro()
    custom = TransitionsConfig(
        left_card="alpha_fade", right_card="alpha_fade",
        model_row="alpha_fade", caption="alpha_fade",
        segment_boundary="alpha_fade",
    )
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
        transitions=custom,
    )
    assert brief.compositor.transitions.left_card == "alpha_fade"
    assert brief.compositor.transitions.model_row == "alpha_fade"


def test_resolve_transition_style_known_names():
    from smm.orchestrator import _resolve_transition_style
    slides = _resolve_transition_style("slides")
    assert slides.left_card == "slide_left"
    assert slides.right_card == "slide_right"
    assert slides.model_row == "slide_down"
    assert slides.caption == "alpha_fade"

    fade = _resolve_transition_style("fade")
    assert fade.left_card == "alpha_fade"
    assert fade.model_row == "alpha_fade"


def test_assemble_brief_defaults_sfx_enabled():
    """SFX is ON by default at the orchestrator level so end-to-end runs have
    boundary whooshes out of the box. The schema default (SfxConfig.enabled=False)
    is for hand-crafted briefs that opt in explicitly."""
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
    )
    assert brief.compositor.sfx.enabled is True


def test_assemble_brief_sfx_enabled_false_disables():
    """sfx_enabled=False threads through to the brief — no whooshes in compose."""
    er = _make_extraction_result_with_outro()
    brief = _assemble_brief(
        script="x", avatar_id="a", voice_id="b",
        video_path=Path("/x.mp4"), srt_path=Path("/x.srt"),
        duration_s=1.0, trim_result=None, extraction=er,
        sfx_enabled=False,
    )
    assert brief.compositor.sfx.enabled is False


def test_resolve_transition_style_unknown_raises():
    from smm.orchestrator import _resolve_transition_style
    with pytest.raises(ValueError, match="unknown transition_style"):
        _resolve_transition_style("zoom_in")


def test_assemble_brief_skips_outro_template_when_no_outro():
    """No outro → no need to populate template defaults (validator only checks
    paths when an outro is present)."""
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
    ot = brief.compositor.outro_template
    assert ot.clothes_clip_path is None
    assert ot.quiz_clip_path is None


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


# -- reel() end-to-end (mocked) ---------------------------------------------

@pytest.fixture
def mocked_stages(monkeypatch, tmp_path):
    """Patch every stage at orchestrator's module boundary.

    Returns a dict carrying per-stage call counts so tests can verify which
    stages ran and which were skipped.
    """
    import smm.orchestrator as orch

    calls = {"render": 0, "trim": 0, "extract": 0, "render_brief": 0}

    def fake_render(script, avatar_id, voice_id, out_dir, *, aspect_ratio="9:16",
                    resolution="1080p", speed=1.0):
        calls["render"] += 1
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"
        s = out_dir / "source.srt"
        v.write_bytes(b"\x00" * 16)
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
            encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=4.0)

    def fake_trim(src_video, src_srt, out_video, out_srt, **kw):
        calls["trim"] += 1
        out_video = Path(out_video)
        out_srt = Path(out_srt)
        out_video.write_bytes(b"\x00" * 16)
        shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.5,
            speech_regions=[(0.0, 1.5), (2.0, 4.0)],
            new_duration_s=3.5,
            dropped_cue_indices=[],
        )

    def fake_extract(script, srt_cues, palette, *, llm):
        calls["extract"] += 1
        return ExtractionResult(
            segments=[
                Segment(cue_range=[1, 1], base="red",
                        halves=[Half(contrast="black", adj="bold"),
                                Half(contrast="cream", adj="elegant")]),
            ],
            outro=Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                        cta_subtitle='COMMENT "QUIZ" → BIO'),
        )

    def fake_render_brief(brief_path, out_path, **kw):
        calls["render_brief"] += 1
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x00" * 32)
        return out_path

    monkeypatch.setattr(orch, "_heygen_render", fake_render)
    monkeypatch.setattr(orch, "_trim_silence", fake_trim)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_render_brief", fake_render_brief)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    # Stub the duration probe used on resume paths (cached MP4s in tests
    # are zero-byte placeholders that real ffprobe rejects).
    monkeypatch.setattr(
        "smm.source_prep.silence_trim._probe_duration_s", lambda p: 4.0,
    )
    return calls


def test_reel_full_run_creates_all_artifacts(mocked_stages, tmp_path):
    script = tmp_path / "color-combos.txt"
    script.write_text("Red and black is bold. FIND YOUR STYLE.")
    run_dir = tmp_path / "run"
    out = tmp_path / "reel.mp4"

    result = reel(
        script, out,
        avatar_id="a", voice_id="b", run_dir=run_dir,
    )
    assert result == out
    assert (run_dir / "source.mp4").exists()
    assert (run_dir / "source.srt").exists()
    assert (run_dir / "trimmed.mp4").exists()
    assert (run_dir / "trimmed.srt").exists()
    assert (run_dir / "brief.yaml").exists()
    assert (run_dir / "script.txt").exists()
    assert out.exists()
    assert mocked_stages == {"render": 1, "trim": 1, "extract": 1, "render_brief": 1}


def test_reel_skips_stages_with_existing_artifacts(mocked_stages, tmp_path):
    """If source.mp4 + source.srt already exist, render-source is skipped."""
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir)
    assert mocked_stages["render"] == 0
    assert mocked_stages["trim"] == 1
    assert mocked_stages["extract"] == 1
    assert mocked_stages["render_brief"] == 1


def test_reel_re_composes_when_brief_is_newer_than_out_mp4(mocked_stages, tmp_path):
    """If brief.yaml mtime > out.mp4 mtime, compose must re-run even though the
    output already exists. Regression: cobalt run 2026-05-12 silently kept
    serving the stale alpha_fade mp4 after the brief was regenerated with
    slide transitions, because compose's cache check was 'does out_path
    exist?' with no mtime comparison."""
    import os
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    (run_dir / "trimmed.mp4").write_bytes(b"\x00")
    (run_dir / "trimmed.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    out = tmp_path / "reel.mp4"
    out.write_bytes(b"\x00")  # older mp4
    brief_path = run_dir / "brief.yaml"
    # Brief is newer than the cached mp4 by 100 seconds
    brief_path.write_text("schema_version: 1\n")
    out_mtime = out.stat().st_mtime
    os.utime(brief_path, (out_mtime + 100, out_mtime + 100))

    reel(script, out, avatar_id="a", voice_id="b", run_dir=run_dir)
    # extract may be skipped (brief.yaml predates a touch), but compose MUST re-run
    assert mocked_stages["render_brief"] == 1, (
        "compose stage skipped despite brief.yaml being newer than out.mp4"
    )


def test_reel_does_not_recompose_when_out_mp4_is_newer_than_brief(mocked_stages, tmp_path):
    """Normal cache hit path: if out.mp4 is newer than brief.yaml, compose is
    skipped (no work to do)."""
    import os
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    (run_dir / "trimmed.mp4").write_bytes(b"\x00")
    (run_dir / "trimmed.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    brief_path = run_dir / "brief.yaml"
    brief_path.write_text("schema_version: 1\n")
    out = tmp_path / "reel.mp4"
    out.write_bytes(b"\x00")
    brief_mtime = brief_path.stat().st_mtime
    os.utime(out, (brief_mtime + 100, brief_mtime + 100))  # out is newer

    reel(script, out, avatar_id="a", voice_id="b", run_dir=run_dir)
    assert mocked_stages["render_brief"] == 0, (
        "compose ran unnecessarily — out.mp4 was already newer than brief.yaml"
    )


def test_reel_no_cache_forces_rerun_of_all_stages(mocked_stages, tmp_path):
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    (run_dir / "trimmed.mp4").write_bytes(b"\x00")
    (run_dir / "trimmed.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
        encoding="utf-8",
    )
    (run_dir / "brief.yaml").write_text("schema_version: 1\n")
    (tmp_path / "reel.mp4").write_bytes(b"\x00")

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir, no_cache=True)
    assert mocked_stages == {"render": 1, "trim": 1, "extract": 1, "render_brief": 1}


def test_reel_skip_silence_trim_bypasses_trim_stage(mocked_stages, tmp_path):
    """skip_silence_trim=True → no trimmed.mp4/srt; brief points at raw source."""
    import yaml
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"
    out = tmp_path / "reel.mp4"

    reel(script, out, avatar_id="a", voice_id="b",
         run_dir=run_dir, skip_silence_trim=True)
    assert mocked_stages["trim"] == 0
    assert not (run_dir / "trimmed.mp4").exists()
    brief_data = yaml.safe_load((run_dir / "brief.yaml").read_text())
    assert brief_data["source"]["artifacts"]["video_path"].endswith("source.mp4")
    assert brief_data["trim"] is None


def test_reel_failure_in_extract_stage_wraps_with_run_dir(monkeypatch, tmp_path):
    """An extraction failure surfaces as OrchestratorError(stage='extract')."""
    import smm.orchestrator as orch
    from smm.extraction import ExtractionError

    monkeypatch.setattr(orch, "_heygen_render",
                        lambda *a, **k: HeygenArtifacts(
                            video_path=tmp_path / "src.mp4",
                            srt_path=tmp_path / "src.srt",
                            duration_s=4.0))
    monkeypatch.setattr(orch, "_trim_silence", lambda *a, **k: None)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(
        "smm.source_prep.silence_trim._probe_duration_s", lambda p: 4.0,
    )

    def boom(*a, **k):
        raise ExtractionError("LLM returned garbage")
    monkeypatch.setattr(orch, "_extract", boom)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed\n", encoding="utf-8",
    )
    (run_dir / "trimmed.mp4").write_bytes(b"\x00")
    (run_dir / "trimmed.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed\n", encoding="utf-8",
    )

    with pytest.raises(OrchestratorError) as ei:
        reel(script, tmp_path / "reel.mp4",
             avatar_id="a", voice_id="b", run_dir=run_dir)
    assert ei.value.stage == "extract"
    assert ei.value.run_dir == run_dir
    assert "LLM returned garbage" in str(ei.value)


def test_reel_default_run_dir_uses_slug(monkeypatch, tmp_path):
    """When run_dir=None, _default_run_dir picks <date>_<slug> under HEYGEN_RUNS_DIR."""
    import smm.orchestrator as orch

    captured = {}

    def fake_default(script_path):
        rd = tmp_path / "auto-run-dir"
        captured["called_with"] = script_path
        return rd

    monkeypatch.setattr(orch, "_default_run_dir", fake_default)
    monkeypatch.setattr(orch, "_heygen_render",
                        lambda *a, **k: HeygenArtifacts(
                            video_path=tmp_path / "auto-run-dir" / "source.mp4",
                            srt_path=tmp_path / "auto-run-dir" / "source.srt",
                            duration_s=1.0))
    monkeypatch.setattr(orch, "_trim_silence", lambda *a, **k: TrimResult(
        out_video=tmp_path / "auto-run-dir" / "trimmed.mp4",
        out_srt=tmp_path / "auto-run-dir" / "trimmed.srt",
        removed_total_s=0.0,
        speech_regions=[(0.0, 1.0)], new_duration_s=1.0, dropped_cue_indices=[],
    ))
    monkeypatch.setattr(orch, "_extract", lambda *a, **k: ExtractionResult(
        segments=[], outro=None))
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(orch, "_render_brief", lambda *a, **k: a[1])

    script = tmp_path / "auto.txt"
    script.write_text("Red.")
    out = tmp_path / "out.mp4"

    with pytest.raises(OrchestratorError):
        reel(script, out, avatar_id="a", voice_id="b")
    assert captured["called_with"] == script.resolve()


def test_reel_avatar_voice_required(tmp_path, monkeypatch):
    """Both None and no defaults configured → OrchestratorError(stage='config')."""
    import smm.orchestrator as orch
    monkeypatch.setattr(orch, "_DEFAULT_AVATAR_ID", None)
    monkeypatch.setattr(orch, "_DEFAULT_VOICE_ID", None)
    script = tmp_path / "x.txt"
    script.write_text("Red.")
    with pytest.raises(OrchestratorError) as ei:
        reel(script, tmp_path / "out.mp4", run_dir=tmp_path / "rd")
    assert ei.value.stage == "config"
    assert "avatar_id" in str(ei.value).lower()


def test_reel_copies_script_into_run_dir(mocked_stages, tmp_path):
    script = tmp_path / "color-combos.txt"
    script.write_text("Red and black is bold.", encoding="utf-8")
    run_dir = tmp_path / "run"
    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir)
    copied = run_dir / "script.txt"
    assert copied.exists()
    assert copied.read_text(encoding="utf-8") == "Red and black is bold."


# -- orchestrator.log -------------------------------------------------------

def test_reel_writes_log_to_run_dir(mocked_stages, tmp_path):
    """Each stage's start/done is recorded in <run_dir>/orchestrator.log."""
    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir = tmp_path / "run"
    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir)
    log = (run_dir / "orchestrator.log").read_text(encoding="utf-8")
    assert "[render-source] start" in log or "[render-source] skip" in log
    assert "[silence-trim]" in log
    assert "[extract]" in log
    assert "[compose]" in log


def test_reel_log_handler_is_detached_after_run(mocked_stages, tmp_path):
    """The per-run FileHandler is removed after `reel` returns; subsequent
    runs use a fresh handler (no duplicate writes to the previous log)."""
    import logging
    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir_1 = tmp_path / "run1"
    run_dir_2 = tmp_path / "run2"

    logger = logging.getLogger("smm")
    handlers_before = list(logger.handlers)

    reel(script, tmp_path / "r1.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir_1)
    reel(script, tmp_path / "r2.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir_2)

    handlers_after = list(logger.handlers)
    assert handlers_after == handlers_before  # cleaned up

    log_1 = (run_dir_1 / "orchestrator.log").read_text(encoding="utf-8")
    log_2 = (run_dir_2 / "orchestrator.log").read_text(encoding="utf-8")
    assert "run1" not in log_2 or log_1 != log_2


def test_reel_log_includes_stage_failure_message(monkeypatch, tmp_path):
    """A stage failure produces a log line before the OrchestratorError raise."""
    import smm.orchestrator as orch

    monkeypatch.setattr(orch, "_heygen_render",
                        lambda *a, **k: HeygenArtifacts(
                            video_path=tmp_path / "src.mp4",
                            srt_path=tmp_path / "src.srt",
                            duration_s=4.0))
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(
        "smm.source_prep.silence_trim._probe_duration_s", lambda p: 4.0,
    )

    def boom(*a, **k):
        raise RuntimeError("LLM 503")
    monkeypatch.setattr(orch, "_extract", boom)

    def trim_with_files(src_v, src_s, out_v, out_s, **kw):
        Path(out_v).write_bytes(b"\x00")
        Path(out_s).write_text(
            Path(src_s).read_text() if Path(src_s).exists()
            else "1\n00:00:00,500 --> 00:00:01,500\nx\n",
            encoding="utf-8",
        )
        return TrimResult(
            out_video=Path(out_v), out_srt=Path(out_s),
            removed_total_s=0.0, speech_regions=[(0.0, 4.0)],
            new_duration_s=4.0, dropped_cue_indices=[],
        )
    monkeypatch.setattr(orch, "_trim_silence", trim_with_files)

    script = tmp_path / "x.txt"
    script.write_text("Red.")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "source.mp4").write_bytes(b"\x00")
    (run_dir / "source.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nRed\n", encoding="utf-8",
    )

    with pytest.raises(OrchestratorError):
        reel(script, tmp_path / "out.mp4",
             avatar_id="a", voice_id="b", run_dir=run_dir)

    log = (run_dir / "orchestrator.log").read_text(encoding="utf-8")
    assert "[extract] start" in log


# -- FB2: speed + audio_speedup threading ------------------------------------

def _make_full_mocked_stages(monkeypatch, tmp_path):
    """Set up fully mocked stages and return dicts for captured kwargs and call counts."""
    import smm.orchestrator as orch

    calls = {"render": 0, "trim": 0, "extract": 0, "render_brief": 0}
    captured = {"render_kwargs": {}, "trim_kwargs": {}}

    def fake_render(script, avatar_id, voice_id, out_dir, *, aspect_ratio="9:16",
                    resolution="1080p", speed=1.0):
        calls["render"] += 1
        captured["render_kwargs"]["speed"] = speed
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"
        s = out_dir / "source.srt"
        v.write_bytes(b"\x00" * 16)
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,500\nRed and black\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nFind your style\n",
            encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=4.0)

    def fake_trim(src_video, src_srt, out_video, out_srt, **kw):
        calls["trim"] += 1
        captured["trim_kwargs"].update(kw)
        out_video = Path(out_video)
        out_srt = Path(out_srt)
        out_video.write_bytes(b"\x00" * 16)
        shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.5,
            speech_regions=[(0.0, 1.5), (2.0, 4.0)],
            new_duration_s=3.5,
            dropped_cue_indices=[],
        )

    def fake_extract(script, srt_cues, palette, *, llm):
        calls["extract"] += 1
        return ExtractionResult(
            segments=[
                Segment(cue_range=[1, 1], base="red",
                        halves=[Half(contrast="black", adj="bold"),
                                Half(contrast="cream", adj="elegant")]),
            ],
            outro=Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                        cta_subtitle='COMMENT "QUIZ" → BIO'),
        )

    def fake_render_brief(brief_path, out_path, **kw):
        calls["render_brief"] += 1
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x00" * 32)
        return out_path

    monkeypatch.setattr(orch, "_heygen_render", fake_render)
    monkeypatch.setattr(orch, "_trim_silence", fake_trim)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_render_brief", fake_render_brief)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(
        "smm.source_prep.silence_trim._probe_duration_s", lambda p: 4.0,
    )
    return calls, captured


def test_reel_threads_speed_to_heygen_render(monkeypatch, tmp_path):
    """FB2: reel(speed=1.15) must forward speed=1.15 to the HeyGen render stage."""
    calls, captured = _make_full_mocked_stages(monkeypatch, tmp_path)
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir, speed=1.15)

    assert calls["render"] == 1
    assert captured["render_kwargs"]["speed"] == 1.15


def test_reel_threads_audio_speedup_to_trim_silence(monkeypatch, tmp_path):
    """FB2: reel(audio_speedup=1.15) must forward audio_speedup=1.15 to silence_trim."""
    calls, captured = _make_full_mocked_stages(monkeypatch, tmp_path)
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir, audio_speedup=1.15)

    assert calls["trim"] == 1
    assert captured["trim_kwargs"]["audio_speedup"] == 1.15


def test_assembled_brief_records_speed_for_provenance(monkeypatch, tmp_path):
    """FB2: After reel(speed=1.15), the produced brief.yaml has source.heygen.speed=1.15."""
    import yaml
    _make_full_mocked_stages(monkeypatch, tmp_path)
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir, speed=1.15)

    brief_data = yaml.safe_load((run_dir / "brief.yaml").read_text())
    assert brief_data["source"]["heygen"]["speed"] == pytest.approx(1.15)


def test_assembled_brief_records_audio_speedup_for_provenance(monkeypatch, tmp_path):
    """FB2: After reel(audio_speedup=1.15), brief.yaml has trim.audio_speedup=1.15."""
    import yaml
    _make_full_mocked_stages(monkeypatch, tmp_path)
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir, audio_speedup=1.15)

    brief_data = yaml.safe_load((run_dir / "brief.yaml").read_text())
    assert brief_data["trim"]["audio_speedup"] == pytest.approx(1.15)


def test_reel_combined_speed_and_audio_speedup_threads_both(monkeypatch, tmp_path):
    """FB2: reel(speed=1.15, audio_speedup=1.15) threads both knobs independently
    AND records both in brief.yaml. Pins the stacking-multiplicatively contract."""
    import yaml
    calls, captured = _make_full_mocked_stages(monkeypatch, tmp_path)
    script = tmp_path / "x.txt"
    script.write_text("Red and black.")
    run_dir = tmp_path / "run"

    reel(script, tmp_path / "reel.mp4",
         avatar_id="a", voice_id="b", run_dir=run_dir,
         speed=1.15, audio_speedup=1.15)

    # Both stage seams received the right kwarg
    assert captured["render_kwargs"]["speed"] == 1.15
    assert captured["trim_kwargs"]["audio_speedup"] == 1.15
    # Both fields recorded on the assembled brief for provenance
    brief_data = yaml.safe_load((run_dir / "brief.yaml").read_text())
    assert brief_data["source"]["heygen"]["speed"] == pytest.approx(1.15)
    assert brief_data["trim"]["audio_speedup"] == pytest.approx(1.15)


# -- FB8: brief.trim readback --------------------------------------------------

def test_reel_reads_audio_speedup_from_existing_brief(monkeypatch, tmp_path):
    """FB8: when run_dir/brief.yaml exists with a trim block, orchestrator reads
    audio_speedup, silence_threshold_db and silence_min_s from it and passes them
    to _trim_silence instead of using function defaults.
    """
    import yaml
    import smm.orchestrator as orch

    captured: dict = {}

    def fake_render(script, avatar_id, voice_id, out_dir, *, aspect_ratio="9:16",
                    resolution="1080p", speed=1.0):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"
        s = out_dir / "source.srt"
        v.write_bytes(b"\x00" * 16)
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,500\nfoo\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nbar\n",
            encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=4.0)

    def fake_trim(src_video, src_srt, out_video, out_srt, **kw):
        captured["trim_kwargs"] = dict(kw)
        out_video = Path(out_video)
        out_srt = Path(out_srt)
        out_video.write_bytes(b"\x00" * 16)
        shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.5,
            speech_regions=[(0.0, 1.5), (2.0, 4.0)],
            new_duration_s=3.5,
            dropped_cue_indices=[],
        )

    def fake_extract(script, srt_cues, palette, *, llm):
        return ExtractionResult(
            segments=[
                Segment(cue_range=[1, 1], base="red",
                        halves=[Half(contrast="black", adj="bold"),
                                Half(contrast="cream", adj="elegant")]),
            ],
            outro=Outro(cue_range=[2, 2], text="X", cta_subtitle="Y"),
        )

    def fake_render_brief(brief_path, out_path, **kw):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x00" * 32)
        return out_path

    monkeypatch.setattr(orch, "_heygen_render", fake_render)
    monkeypatch.setattr(orch, "_trim_silence", fake_trim)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_render_brief", fake_render_brief)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(
        "smm.source_prep.silence_trim._probe_duration_s", lambda p: 4.0,
    )

    run_dir = tmp_path / "2026-05-08_test"
    run_dir.mkdir()
    pre_existing = run_dir / "brief.yaml"
    pre_existing.write_text(yaml.safe_dump({
        "trim": {
            "applied": True,
            "silence_threshold_db": -25.0,
            "silence_min_s": 0.15,
            "audio_speedup": 1.25,
        },
    }))

    script = tmp_path / "s.txt"
    script.write_text("foo bar")

    reel(
        script, tmp_path / "out.mp4",
        avatar_id="a", voice_id="b", run_dir=run_dir,
        # NO explicit audio_speedup — falls through to brief value.
    )

    kw = captured["trim_kwargs"]
    assert kw.get("audio_speedup") == 1.25, (
        f"orchestrator did not read audio_speedup from existing brief.trim; "
        f"got {kw.get('audio_speedup')!r}"
    )
    assert kw.get("min_silence_s") == 0.15, (
        f"orchestrator did not read silence_min_s from existing brief.trim; "
        f"got {kw.get('min_silence_s')!r}"
    )
    assert kw.get("threshold_db") == -25.0, (
        f"orchestrator did not read silence_threshold_db from existing brief.trim; "
        f"got {kw.get('threshold_db')!r}"
    )


def test_reel_cli_audio_speedup_overrides_existing_brief(monkeypatch, tmp_path):
    """FB8: explicit audio_speedup CLI arg wins over brief.trim.audio_speedup.
    Other brief.trim values (silence_min_s, silence_threshold_db) still apply
    because they have no CLI-exposed override.
    """
    import yaml
    import smm.orchestrator as orch

    captured: dict = {}

    def fake_render(script, avatar_id, voice_id, out_dir, *, aspect_ratio="9:16",
                    resolution="1080p", speed=1.0):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"
        s = out_dir / "source.srt"
        v.write_bytes(b"\x00" * 16)
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,500\nfoo\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nbar\n",
            encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=4.0)

    def fake_trim(src_video, src_srt, out_video, out_srt, **kw):
        captured["trim_kwargs"] = dict(kw)
        out_video = Path(out_video)
        out_srt = Path(out_srt)
        out_video.write_bytes(b"\x00" * 16)
        shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.5,
            speech_regions=[(0.0, 1.5), (2.0, 4.0)],
            new_duration_s=3.5,
            dropped_cue_indices=[],
        )

    def fake_extract(script, srt_cues, palette, *, llm):
        return ExtractionResult(
            segments=[
                Segment(cue_range=[1, 1], base="red",
                        halves=[Half(contrast="black", adj="bold"),
                                Half(contrast="cream", adj="elegant")]),
            ],
            outro=Outro(cue_range=[2, 2], text="X", cta_subtitle="Y"),
        )

    def fake_render_brief(brief_path, out_path, **kw):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x00" * 32)
        return out_path

    monkeypatch.setattr(orch, "_heygen_render", fake_render)
    monkeypatch.setattr(orch, "_trim_silence", fake_trim)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_render_brief", fake_render_brief)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(
        "smm.source_prep.silence_trim._probe_duration_s", lambda p: 4.0,
    )

    run_dir = tmp_path / "2026-05-08_test"
    run_dir.mkdir()
    pre_existing = run_dir / "brief.yaml"
    pre_existing.write_text(yaml.safe_dump({
        "trim": {
            "applied": True,
            "silence_threshold_db": -25.0,
            "silence_min_s": 0.15,
            "audio_speedup": 1.25,
        },
    }))

    script = tmp_path / "s.txt"
    script.write_text("foo bar")

    reel(
        script, tmp_path / "out.mp4",
        avatar_id="a", voice_id="b", run_dir=run_dir,
        audio_speedup=1.5,  # explicit CLI arg — should win over brief's 1.25
    )

    kw = captured["trim_kwargs"]
    assert kw.get("audio_speedup") == 1.5, (
        f"CLI audio_speedup=1.5 did not override brief.trim.audio_speedup=1.25; "
        f"got {kw.get('audio_speedup')!r}"
    )
    assert kw.get("min_silence_s") == 0.15, (
        f"orchestrator did not read silence_min_s from existing brief.trim; "
        f"got {kw.get('min_silence_s')!r}"
    )
    assert kw.get("threshold_db") == -25.0, (
        f"orchestrator did not read silence_threshold_db from existing brief.trim; "
        f"got {kw.get('threshold_db')!r}"
    )


# -- Task 7: speedup persisted into brief.yaml ----------------------------------

def _assemble_kwargs() -> dict:
    """Minimum kwargs for _assemble_brief(), copied from test_assemble_brief_minimum_fields."""
    from smm.extraction import ExtractionResult
    from smm.brief import Half, Outro, Segment
    segs = [
        Segment(cue_range=[1, 1], base="red",
                halves=[Half(contrast="black", adj="bold"),
                        Half(contrast="cream", adj="elegant")]),
    ]
    outro = Outro(cue_range=[2, 2], text="FIND YOUR STYLE",
                  cta_subtitle='COMMENT "QUIZ" → BIO')
    er = ExtractionResult(segments=segs, outro=outro)
    return dict(
        script="Red and black is bold. FIND YOUR STYLE.",
        avatar_id="abc", voice_id="xyz",
        video_path=Path("/runs/x/source.mp4"),
        srt_path=Path("/runs/x/source.srt"),
        duration_s=12.5,
        trim_result=None,
        extraction=er,
    )


def test_assemble_brief_persists_speedup():
    brief = _assemble_brief(**_assemble_kwargs(), speedup=1.5)
    assert brief.compositor.speedup == 1.5


def test_assemble_brief_speedup_defaults_to_one():
    brief = _assemble_brief(**_assemble_kwargs())
    assert brief.compositor.speedup == 1.0


def test_reel_brief_records_actually_applied_trim_params(monkeypatch, tmp_path):
    """FB8 reproducibility: brief.yaml's trim block records the values that
    were actually fed to trim_silence, not hardcoded historical defaults.

    Without this guarantee, a fresh run records 0.4/-30.0 (the OLD defaults),
    a subsequent re-run reads those back via _read_existing_brief_trim, and
    the new 0.2 default is silently undone.
    """
    import yaml
    import smm.orchestrator as orch
    from smm.brief import Half, Outro, Segment
    from smm.extraction import ExtractionResult
    from smm.heygen.client import HeygenArtifacts
    from smm.source_prep import TrimResult

    # Same fakes as the readback test — copy them verbatim, no captures needed.
    def fake_render(script, avatar_id, voice_id, out_dir, *,
                    aspect_ratio="9:16", resolution="1080p", speed=1.0):
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"; s = out_dir / "source.srt"
        v.write_bytes(b"\x00" * 16)
        s.write_text(
            "1\n00:00:00,500 --> 00:00:01,500\nfoo\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nbar\n",
            encoding="utf-8",
        )
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=4.0)

    def fake_trim(src_video, src_srt, out_video, out_srt, **kw):
        out_video = Path(out_video); out_srt = Path(out_srt)
        out_video.write_bytes(b"\x00" * 16)
        import shutil; shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.5,
            speech_regions=[(0.0, 1.5), (2.0, 4.0)],
            new_duration_s=3.5,
            dropped_cue_indices=[],
        )

    def fake_extract(script, srt_cues, palette, *, llm):
        return ExtractionResult(
            segments=[Segment(cue_range=[1, 1], base="red",
                              halves=[Half(contrast="black", adj="bold"),
                                      Half(contrast="cream", adj="elegant")])],
            outro=Outro(cue_range=[2, 2], text="X", cta_subtitle="Y"),
        )

    def fake_render_brief(brief_path, out_path, **kw):
        out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x00" * 32)
        return out_path

    monkeypatch.setattr(orch, "_heygen_render", fake_render)
    monkeypatch.setattr(orch, "_trim_silence", fake_trim)
    monkeypatch.setattr(orch, "_extract", fake_extract)
    monkeypatch.setattr(orch, "_render_brief", fake_render_brief)
    monkeypatch.setattr(orch, "_build_default_llm_client", lambda: object())
    monkeypatch.setattr(
        "smm.source_prep.silence_trim._probe_duration_s", lambda p: 4.0,
    )

    run_dir = tmp_path / "run"
    script = tmp_path / "s.txt"
    script.write_text("foo bar")

    from smm.orchestrator import reel
    reel(
        script, tmp_path / "out.mp4",
        avatar_id="a", voice_id="b", run_dir=run_dir,
        audio_speedup=1.5,  # explicit non-default
    )

    brief = yaml.safe_load((run_dir / "brief.yaml").read_text())
    trim = brief["trim"]
    # Post-FB8 defaults must be recorded (NOT the historical 0.4 / -30.0).
    assert trim["silence_min_s"] == 0.2, (
        f"brief recorded silence_min_s={trim['silence_min_s']!r}; expected 0.2 "
        "(the post-FB8 default that trim_silence actually applied)"
    )
    assert trim["silence_threshold_db"] == -30.0, (
        f"brief recorded silence_threshold_db={trim['silence_threshold_db']!r}; "
        "expected -30.0 (default)"
    )
    # Honest CLI override:
    assert trim["audio_speedup"] == 1.5, (
        f"brief recorded audio_speedup={trim['audio_speedup']!r}; expected 1.5 (CLI)"
    )
