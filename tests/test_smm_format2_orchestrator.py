"""Format-2 orchestrator — Format2Error + helpers + stage glue.

WS5 orchestrator wires stages A-F (heygen, portraits, matte, splice,
overlays, compose) via _run_stage with artifact-presence-gated resume
and Format2Error wrapping for any non-Format2 peer exception.

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

import logging
from pathlib import Path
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


# ---------------------------------------------------------------------------
# orchestrator.reel — stage glue
# ---------------------------------------------------------------------------

import shutil  # noqa: E402,F401 (mid-file import; kept for plan fidelity)

from smm.format2.brief import (  # noqa: E402
    Format2Brief, CelebrityConfig, TemplateConfig,
)
from smm.format2.orchestrator import reel  # noqa: E402


def _make_brief(tmp_path: Path) -> Format2Brief:
    """Brief whose template + photo paths exist (validate_brief passes)."""
    photo = tmp_path / "photo.jpg"
    Image_open_writeable_png(photo)  # see helper below
    template = tmp_path / "template.mp4"
    template.write_bytes(b"\x00")
    srt = tmp_path / "template.srt"
    srt.write_text(_SRT_TEXT)
    matte = tmp_path / "matte.mov"
    matte.write_bytes(b"\x00")
    return Format2Brief(
        schema_version=1,
        celebrity=CelebrityConfig(name="Jessica Alba", photo=str(photo)),
        template=TemplateConfig(
            video_path=str(template), srt_path=str(srt),
            matte_path=str(matte), name_cue_index=2,
        ),
    )


_SRT_TEXT = """\
1
00:00:00,000 --> 00:00:03,040
cue1

2
00:00:03,620 --> 00:00:06,360
cue2

3
00:00:07,080 --> 00:00:11,560
cue3

4
00:00:12,580 --> 00:00:14,980
cue4

5
00:00:15,520 --> 00:00:16,920
cue5

6
00:00:17,900 --> 00:00:20,960
cue6

7
00:00:21,400 --> 00:00:23,420
cue7
"""


def Image_open_writeable_png(path: Path) -> None:
    """Touch a real 1x1 PNG so brief.validate_brief's PIL.verify accepts it."""
    from PIL import Image
    Image.new("RGB", (1, 1)).save(path)


def _patch_all_stages(monkeypatch, tmp_path: Path):
    """Patch every external dep so reel() runs purely in-process."""
    def fake_heygen(script, look_id, voice_id, out_dir, **kw):
        from smm.heygen.client import HeygenArtifacts
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        v = out_dir / "source.mp4"
        v.write_bytes(b"\x00")
        s = out_dir / "source.srt"
        s.write_text(_SRT_TEXT)
        return HeygenArtifacts(video_path=v, srt_path=s, duration_s=2.7)

    def fake_portraits(photo, **kw):
        return {s: tmp_path / f"portrait_{s}.png" for s in
                ("summer", "spring", "autumn", "winter")}

    def fake_matte(template, **kw):
        m = tmp_path / "matte_cached.mov"
        m.write_bytes(b"\x00")
        return m

    def fake_splice(template, name_clip, output_path, **kw):
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path).resolve()

    def fake_render_collage(*, portraits, name, output_path):
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path)

    def fake_render_reveal(*, portrait_path, season, output_path):
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path)

    def fake_compose(*, spliced, matte, overlays_dir, brief, srt_cues, out_path):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"\x00")
        return Path(out_path).resolve()

    monkeypatch.setattr("smm.format2.orchestrator._heygen_render", fake_heygen)
    monkeypatch.setattr("smm.format2.orchestrator.generate_seasonal_portraits",
                        fake_portraits)
    monkeypatch.setattr("smm.format2.orchestrator.matte_template", fake_matte)
    monkeypatch.setattr("smm.format2.orchestrator.splice_name_clip", fake_splice)
    monkeypatch.setattr("smm.format2.orchestrator.render_collage", fake_render_collage)
    monkeypatch.setattr("smm.format2.orchestrator.render_reveal", fake_render_reveal)
    monkeypatch.setattr("smm.format2.orchestrator.compose_reel", fake_compose)


def test_reel_writes_out_path_with_default_run_dir(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    monkeypatch.setattr("smm.format2.orchestrator._today_iso", lambda: "2026-05-14")
    monkeypatch.setattr("smm.format2.orchestrator.HEYGEN_RUNS_DIR", tmp_path / "runs")
    brief = _make_brief(tmp_path)
    out = tmp_path / "reel.mp4"
    result = reel(brief, out)
    assert result == out.resolve()
    assert out.is_file()
    assert (tmp_path / "runs" / "2026-05-14_format2_jessica-alba").is_dir()


def test_reel_writes_out_path_with_explicit_run_dir(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    assert (rd / "name_clip.mp4").exists()
    assert (rd / "name_clip.srt").exists()
    assert (rd / "spliced.mp4").exists()
    assert (rd / "overlays" / "collage.png").exists()
    for s in ("summer", "spring", "autumn", "winter"):
        assert (rd / "overlays" / f"reveal_{s}.png").exists()
    assert (rd / "brief.yaml").exists()
    assert (rd / "orchestrator.log").exists()


def test_reel_no_cache_re_runs_every_stage(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    # Patch splice to track calls.
    splice_calls = []
    def tracking_splice(template, name_clip, output_path, **kw):
        splice_calls.append(output_path)
        Path(output_path).write_bytes(b"\x00")
        return Path(output_path).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.splice_name_clip", tracking_splice)
    reel(brief, out, run_dir=rd, no_cache=True)
    assert len(splice_calls) == 1, "no_cache=True should re-run splice"


def test_reel_resumes_after_partial_failure(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    # First run fails at overlays.
    def bad_collage(**kw):
        raise RuntimeError("boom-collage")
    monkeypatch.setattr("smm.format2.orchestrator.render_collage", bad_collage)
    with pytest.raises(Format2Error) as exc:
        reel(brief, out, run_dir=rd)
    assert exc.value.stage == "overlays"
    # Stages A,B,C,D ran and left artifacts.
    assert (rd / "name_clip.mp4").exists()
    assert (rd / "spliced.mp4").exists()

    # Second run with a fixed render_collage skips A-D, retries E and F.
    splice_calls = []
    def tracking_splice(*a, **kw):
        splice_calls.append(1)
        return Path(a[2]).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.splice_name_clip", tracking_splice)
    monkeypatch.setattr(
        "smm.format2.orchestrator.render_collage",
        lambda **kw: Path(kw["output_path"]).write_bytes(b"\x00") or Path(kw["output_path"]),
    )
    reel(brief, out, run_dir=rd)
    assert len(splice_calls) == 0, "splice should be skipped on resume"
    assert out.is_file()


def test_reel_validates_brief_first_and_wraps_in_format2_error(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    # Break brief: photo path no longer exists.
    Path(brief.celebrity.photo).unlink()
    with pytest.raises(Format2Error) as exc:
        reel(brief, tmp_path / "reel.mp4")
    assert exc.value.stage == "validate"
    from smm.format2.brief import Format2BriefError
    assert isinstance(exc.value.cause, Format2BriefError)


def test_reel_recompose_when_brief_yaml_newer_than_out_path(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    # Touch brief.yaml so its mtime is newer than out.
    import time
    time.sleep(0.05)
    (rd / "brief.yaml").touch()
    compose_calls = []
    def tracking_compose(**kw):
        compose_calls.append(1)
        Path(kw["out_path"]).write_bytes(b"\x01")
        return Path(kw["out_path"]).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.compose_reel", tracking_compose)
    reel(brief, out, run_dir=rd)
    assert len(compose_calls) == 1, "stage F must re-run when brief.yaml is newer than out"


def test_reel_writes_brief_yaml_provenance_copy(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=rd)
    yaml_text = (rd / "brief.yaml").read_text()
    assert "Jessica Alba" in yaml_text
    assert "name_cue_index" in yaml_text


def test_reel_stage_failure_in_compose_wraps_with_compose_label(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    def bad_compose(**kw):
        from smm.format2.compositor import Format2ComposeError
        raise Format2ComposeError("ffmpeg returned 1")
    monkeypatch.setattr("smm.format2.orchestrator.compose_reel", bad_compose)
    with pytest.raises(Format2Error) as exc:
        reel(brief, tmp_path / "reel.mp4", run_dir=rd)
    assert exc.value.stage == "compose"
    from smm.format2.compositor import Format2ComposeError
    assert isinstance(exc.value.cause, Format2ComposeError)


def test_reel_name_clip_aliased_in_run_dir_root(tmp_path, monkeypatch):
    """Stage A's _heygen/source.{mp4,srt} are linked/copied to <run_dir>/name_clip.{mp4,srt}."""
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    rd = tmp_path / "myrun"
    reel(brief, tmp_path / "reel.mp4", run_dir=rd)
    assert (rd / "_heygen" / "source.mp4").is_file()
    assert (rd / "name_clip.mp4").is_file()
    assert (rd / "name_clip.srt").is_file()


# ---------------------------------------------------------------------------
# _alias_or_copy — hardlink happy path + cross-device copyfile fallback
# (plan "Deliberate divergence" #2 promised both paths are covered)
# ---------------------------------------------------------------------------

import os  # noqa: E402

from smm.format2.orchestrator import _alias_or_copy  # noqa: E402


def test_alias_or_copy_hardlinks_when_supported(tmp_path):
    src = tmp_path / "source.mp4"
    src.write_bytes(b"clip-bytes")
    dst = tmp_path / "name_clip.mp4"
    _alias_or_copy(src, dst)
    assert dst.is_file()
    assert dst.read_bytes() == b"clip-bytes"
    # A hardlink shares the inode with the source.
    assert os.stat(src).st_ino == os.stat(dst).st_ino


def test_alias_or_copy_falls_back_to_copyfile_on_oserror(tmp_path, monkeypatch):
    """EXDEV (cross-device) / unsupported-FS: os.link raises OSError → copyfile."""
    src = tmp_path / "source.srt"
    src.write_bytes(b"1\n00:00:00,000 --> 00:00:01,000\nhi\n")
    dst = tmp_path / "name_clip.srt"

    def _boom(*_a, **_k):
        raise OSError(18, "Invalid cross-device link")  # errno.EXDEV

    monkeypatch.setattr(os, "link", _boom)
    _alias_or_copy(src, dst)
    assert dst.is_file()
    assert dst.read_bytes() == src.read_bytes()
    # Copy, not link: distinct inodes.
    assert os.stat(src).st_ino != os.stat(dst).st_ino


def test_alias_or_copy_is_idempotent_when_dst_exists(tmp_path):
    src = tmp_path / "source.mp4"
    src.write_bytes(b"new")
    dst = tmp_path / "name_clip.mp4"
    dst.write_bytes(b"already-there")
    _alias_or_copy(src, dst)  # must be a no-op, not overwrite
    assert dst.read_bytes() == b"already-there"


# ---------------------------------------------------------------------------
# Regression: the matte is a GENERATED artifact (stage C), not a required
# input. reel()'s validate stage must NOT fail when brief.template.matte_path
# does not exist on disk — real prod uses the REEL2_TEMPLATE_MATTE default,
# which the pipeline never writes (it writes the sha-keyed FORMAT2_MATTE_CACHE).
# Pre-fix this raised Format2Error(stage="validate"); the mocked suite missed
# it only because _make_brief() fabricates an existing matte file.
# ---------------------------------------------------------------------------

def test_reel_does_not_require_preexisting_matte(tmp_path, monkeypatch):
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    missing_matte = tmp_path / "does_not_exist_matte.mov"
    assert not missing_matte.exists()
    brief.template.matte_path = str(missing_matte)  # mirrors real prod default

    out = tmp_path / "reel.mp4"
    # Must complete: stage C (mocked matte_template) supplies the matte.
    result = reel(brief, out, run_dir=tmp_path / "rd")
    assert result == out.resolve()
    assert out.is_file()
    # And the missing file must NOT have been spuriously required/created.
    assert not missing_matte.exists()


def test_reel_validate_failure_still_raises_for_real_brief_errors(tmp_path, monkeypatch):
    """Sanity: relaxing the matte check must not gut validation. A blank
    celebrity name still fails at the validate stage."""
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    brief.celebrity.name = "   "
    with pytest.raises(Format2Error) as ei:
        reel(brief, tmp_path / "reel.mp4", run_dir=tmp_path / "rd")
    assert ei.value.stage == "validate"


# ---------------------------------------------------------------------------
# Stage G: cta_append (2026-05-20)
# ---------------------------------------------------------------------------

def test_reel_skips_cta_append_when_cta_clip_path_none(tmp_path, monkeypatch):
    """Default brief has cta_clip_path=None → stage G never invokes append_cta."""
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    assert brief.compositor.cta_clip_path is None  # sanity

    cta_calls = []
    def tracking_append(**kw):
        cta_calls.append(kw)
        return Path(kw["out_path"]).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.append_cta", tracking_append)

    reel(brief, tmp_path / "reel.mp4", run_dir=tmp_path / "rd")
    assert cta_calls == [], "append_cta must not be invoked when cta_clip_path is None"


def test_reel_invokes_cta_append_when_cta_clip_path_set(tmp_path, monkeypatch):
    """When cta_clip_path is set, stage G runs append_cta over the compose output."""
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    cta = tmp_path / "cta.mp4"
    cta.write_bytes(b"\x00")
    brief.compositor.cta_clip_path = str(cta)

    cta_calls = []
    def tracking_append(*, reel_path, cta_path, out_path):
        cta_calls.append((Path(reel_path), Path(cta_path), Path(out_path)))
        return Path(out_path).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.append_cta", tracking_append)

    out = tmp_path / "reel.mp4"
    reel(brief, out, run_dir=tmp_path / "rd")
    assert len(cta_calls) == 1
    reel_p, cta_p, out_p = cta_calls[0]
    # The reel path == out_path (in-place overwrite).
    assert reel_p.resolve() == out.resolve()
    assert out_p.resolve() == out.resolve()
    assert cta_p.resolve() == cta.resolve()


def test_reel_skips_cta_append_when_compose_skipped(tmp_path, monkeypatch):
    """Resume rule: when stage F is cached/skipped, stage G also skips because
    the on-disk reel already had the CTA appended on a previous run.

    Note: save_brief touches brief.yaml on every reel() invocation, which by
    default forces stage F to re-run via its mtime gate. To exercise the
    "stage F skipped" branch we push out_path's mtime into the future so the
    fresh brief.yaml is older than the existing reel.
    """
    import os
    import time

    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    cta = tmp_path / "cta.mp4"
    cta.write_bytes(b"\x00")
    brief.compositor.cta_clip_path = str(cta)

    cta_calls = []
    def tracking_append(**kw):
        cta_calls.append(kw)
        return Path(kw["out_path"]).resolve()
    monkeypatch.setattr("smm.format2.orchestrator.append_cta", tracking_append)

    rd = tmp_path / "rd"
    out = tmp_path / "reel.mp4"
    # First run: stage F runs → stage G runs.
    reel(brief, out, run_dir=rd)
    assert len(cta_calls) == 1

    # Make the reel arbitrarily newer than any brief.yaml save_brief will write,
    # so the mtime gate decides stage F is up-to-date.
    future = time.time() + 60
    os.utime(out, (future, future))

    reel(brief, out, run_dir=rd)
    assert len(cta_calls) == 1, "stage G must not re-run when stage F was skipped"


def test_reel_cta_append_failure_wraps_as_format2_error(tmp_path, monkeypatch):
    """Stage G failures surface as Format2Error(stage='cta_append')."""
    _patch_all_stages(monkeypatch, tmp_path)
    brief = _make_brief(tmp_path)
    cta = tmp_path / "cta.mp4"
    cta.write_bytes(b"\x00")
    brief.compositor.cta_clip_path = str(cta)

    from smm.format2.compositor import Format2ComposeError
    def boom_append(**kw):
        raise Format2ComposeError("ffmpeg returned 1 during concat")
    monkeypatch.setattr("smm.format2.orchestrator.append_cta", boom_append)

    with pytest.raises(Format2Error) as exc:
        reel(brief, tmp_path / "reel.mp4", run_dir=tmp_path / "rd")
    assert exc.value.stage == "cta_append"
    assert isinstance(exc.value.cause, Format2ComposeError)
