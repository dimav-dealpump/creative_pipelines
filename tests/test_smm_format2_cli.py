"""smm format2 CLI: argparse contract + validate-only stub.

The end-to-end render pipeline lives in workstreams 2-5; this task only
verifies that arg parsing is wired correctly and the validate-only stub
exits with the right return code for each failure mode.
"""
from pathlib import Path
from unittest import mock

import pytest

from smm.cli import main as smm_main

FIXTURE_DIR = Path("tests/fixtures/smm/format2")
SAMPLE_YAML = FIXTURE_DIR / "sample_inputs.yaml"
SAMPLE_PHOTO = FIXTURE_DIR / "sample_photo.jpg"


def test_smm_format2_help_does_not_crash(capsys):
    with pytest.raises(SystemExit) as exc:
        smm_main(["format2", "--help"])
    # argparse exits 0 on --help
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "format2" in out
    assert "<name>" in out or "name" in out


def test_smm_format2_rejects_inputs_and_positional_combo(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(SAMPLE_PHOTO),
        "--inputs", str(SAMPLE_YAML),
        "-o", str(out),
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "mutually exclusive" in err


def test_smm_format2_rejects_no_inputs_at_all(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main(["format2", "-o", str(out)])
    assert rc == 2


def test_smm_format2_validate_only_stub_returns_zero(capsys, tmp_path, monkeypatch):
    """Valid positional inputs + --rebuild-matte → validation passes,
    orchestrator dispatched (mocked to succeed) and returns 0."""
    import smm.format2.cli as cli_mod
    monkeypatch.setattr(cli_mod, "reel", mock.Mock(return_value=(tmp_path / "reel.mp4").resolve()))
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(SAMPLE_PHOTO),
        "-o", str(out),
        "--rebuild-matte",  # tell validate_brief to skip the matte check
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Jessica Alba" in stdout or "rendered" in stdout


def test_smm_format2_validate_only_stub_rejects_missing_photo(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(tmp_path / "nope.jpg"),
        "-o", str(out),
        "--rebuild-matte",
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert "does not exist" in err


def test_smm_format2_validate_only_stub_rejects_overlong_name(capsys, tmp_path):
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "x" * 100, str(SAMPLE_PHOTO),
        "-o", str(out),
        "--rebuild-matte",
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert "40" in err or "exceeds" in err


def test_smm_format2_yaml_inputs_path(capsys, tmp_path, monkeypatch):
    """--inputs <yaml> loads the brief from disk and validates."""
    import smm.format2.cli as cli_mod
    monkeypatch.setattr(cli_mod, "reel", mock.Mock(return_value=(tmp_path / "reel.mp4").resolve()))
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "--inputs", str(SAMPLE_YAML),
        "-o", str(out),
        "--rebuild-matte",
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Jessica Alba" in stdout or "rendered" in stdout


def test_smm_format2_cli_overrides_apply_to_brief(capsys, tmp_path, monkeypatch):
    """--look-id, --voice-id, --heygen-speed, --burn-captions reach the brief."""
    captured = {}

    # Monkey-patch validate_brief so we can inspect the assembled brief,
    # and mock reel so the orchestrator never runs.
    import smm.format2.cli as cli_mod

    def fake_validate(brief, *, require_matte):
        captured["look_id"] = brief.heygen.look_id
        captured["voice_id"] = brief.heygen.voice_id
        captured["speed"] = brief.heygen.speed
        captured["burned_enabled"] = brief.compositor.burned_captions.enabled

    monkeypatch.setattr(cli_mod, "validate_brief", fake_validate)
    monkeypatch.setattr(cli_mod, "reel", mock.Mock(return_value=(tmp_path / "reel.mp4").resolve()))

    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(SAMPLE_PHOTO),
        "-o", str(out),
        "--look-id", "OVR_LOOK",
        "--voice-id", "OVR_VOICE",
        "--heygen-speed", "1.15",
        "--burn-captions", "off",
        "--rebuild-matte",
    ])
    assert rc == 0
    assert captured == {
        "look_id": "OVR_LOOK",
        "voice_id": "OVR_VOICE",
        "speed": 1.15,
        "burned_enabled": False,
    }


# ---------------------------------------------------------------------------
# Task 9: CLI dispatches to orchestrator
# ---------------------------------------------------------------------------

import argparse as _argparse  # noqa: E402


def _make_args(**kw) -> _argparse.Namespace:
    """Build a Namespace-like object for format2_cmd. Avoids mock.Mock(name=...)
    which sets the Mock's internal repr name rather than args.name."""
    defaults = dict(
        name=None, photo=None, inputs=None, out="/tmp/out.mp4",
        run_dir=None, no_cache=False, rebuild_matte=False,
        look_id=None, voice_id=None, heygen_speed=None, burn_captions=None,
        # CTA + speed flags (2026-05-21).
        cta_clip=None, no_cta=False, speed=None,
    )
    defaults.update(kw)
    return _argparse.Namespace(**defaults)


def test_cli_success_path_invokes_orchestrator_and_returns_zero(
    tmp_path, monkeypatch, capsys,
):
    """`smm format2 "Name" photo.jpg -o reel.mp4` runs reel() and exits 0."""
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)  # noqa: E702
    out = tmp_path / "reel.mp4"

    fake_reel = mock.Mock(return_value=out.resolve())
    monkeypatch.setattr("smm.format2.cli.reel", fake_reel)

    from smm.format2.cli import format2_cmd
    # rebuild_matte=True so CLI's validate_brief skips matte-existence check.
    args = _make_args(name="Name", photo=str(photo), out=str(out), rebuild_matte=True)
    rc = format2_cmd(args)
    assert rc == 0
    fake_reel.assert_called_once()
    call_kwargs = fake_reel.call_args.kwargs
    assert call_kwargs["no_cache"] is False
    assert call_kwargs["run_dir"] is None


def test_cli_format2_error_returns_one_with_stage_on_stderr(
    tmp_path, monkeypatch, capsys,
):
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)  # noqa: E702
    out = tmp_path / "reel.mp4"

    from smm.format2 import Format2Error
    err = Format2Error(stage="splice", run_dir=tmp_path, cause=RuntimeError("boom"))
    monkeypatch.setattr("smm.format2.cli.reel", mock.Mock(side_effect=err))

    from smm.format2.cli import format2_cmd
    # rebuild_matte=True so CLI's validate_brief skips matte-existence check.
    args = _make_args(name="Name", photo=str(photo), out=str(out), rebuild_matte=True)
    rc = format2_cmd(args)
    assert rc == 1
    captured = capsys.readouterr()
    assert "splice" in captured.err
    assert str(tmp_path) in captured.err


def test_cli_no_cache_flag_propagates(tmp_path, monkeypatch):
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)  # noqa: E702
    fake_reel = mock.Mock(return_value=Path("/tmp/x"))
    monkeypatch.setattr("smm.format2.cli.reel", fake_reel)
    from smm.format2.cli import format2_cmd
    # rebuild_matte=True so CLI's validate_brief skips matte-existence check.
    args = _make_args(name="Name", photo=str(photo), out="/tmp/x", no_cache=True, rebuild_matte=True)
    format2_cmd(args)
    assert fake_reel.call_args.kwargs["no_cache"] is True


def test_cli_rebuild_matte_deletes_cached_matte_first(tmp_path, monkeypatch):
    """--rebuild-matte deletes the sha-keyed matte cache file before running reel."""
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)  # noqa: E702
    template = tmp_path / "tpl.mp4"
    template.write_bytes(b"\x00")
    srt = tmp_path / "tpl.srt"
    srt.write_text(_FAKE_SRT_FOR_CLI)
    matte = tmp_path / "tpl_matte.mov"
    matte.write_bytes(b"\x00")
    cache_dir = tmp_path / "matte_cache"
    cache_dir.mkdir()
    sha_short = "abc123def456"
    cached = cache_dir / f"{sha_short}.mov"
    cached.write_bytes(b"\x00")

    monkeypatch.setattr("smm.format2.cli.FORMAT2_MATTE_CACHE_DIR", cache_dir)
    monkeypatch.setattr("smm.format2.cli.template_sha", lambda p: sha_short + "0" * 52)
    monkeypatch.setattr("smm.format2.cli.reel", mock.Mock(return_value=Path("/tmp/x")))

    from smm.format2.cli import format2_cmd
    args = _make_args(
        inputs=str(_make_inputs_yaml(tmp_path, photo, template, srt, matte)),
        out="/tmp/x", rebuild_matte=True,
    )
    format2_cmd(args)
    assert not cached.exists(), "--rebuild-matte must delete the cached matte"


_FAKE_SRT_FOR_CLI = """\
1
00:00:00,000 --> 00:00:03,040
cue1

2
00:00:03,620 --> 00:00:06,360
cue2
"""


def _make_inputs_yaml(tmp_path, photo, template, srt, matte):
    """Helper: write a complete brief YAML so load_brief succeeds."""
    import yaml
    p = tmp_path / "inputs.yaml"
    p.write_text(yaml.safe_dump({
        "schema_version": 1,
        "celebrity": {"name": "Test", "photo": str(photo)},
        "template": {
            "video_path": str(template), "srt_path": str(srt),
            "matte_path": str(matte), "name_cue_index": 2,
        },
    }))
    return p


def test_cli_o_flag_honored(tmp_path, monkeypatch):
    photo = tmp_path / "p.jpg"
    from PIL import Image; Image.new("RGB", (1, 1)).save(photo)  # noqa: E702
    out = tmp_path / "custom_out.mp4"
    fake_reel = mock.Mock(return_value=out.resolve())
    monkeypatch.setattr("smm.format2.cli.reel", fake_reel)
    from smm.format2.cli import format2_cmd
    # rebuild_matte=True so CLI's validate_brief skips matte-existence check.
    args = _make_args(name="Name", photo=str(photo), out=str(out), rebuild_matte=True)
    format2_cmd(args)
    # Second positional arg of fake_reel call is out_path.
    assert fake_reel.call_args.args[1] == Path(str(out))


# ---------------------------------------------------------------------------
# Task 9: __init__.py public re-exports
# ---------------------------------------------------------------------------

def test_format2_init_exposes_ws5_names():
    import smm.format2 as f2
    expected = {
        "reel", "Format2Error",
        "compose_reel", "Format2ComposeError",
        "NAME_CLIP_SCRIPT", "SPEAKER_PIP_CROP", "PHASE_TIMINGS", "PhaseSpec",
    }
    missing = expected - set(f2.__all__)
    assert not missing, f"format2.__all__ missing WS5 names: {sorted(missing)}"
    for name in expected:
        assert hasattr(f2, name), f"smm.format2 missing attribute {name!r}"


# ---------------------------------------------------------------------------
# CTA + speed flags (2026-05-21)
# ---------------------------------------------------------------------------

def _patch_reel(monkeypatch, out: Path) -> mock.Mock:
    """Stub the orchestrator.reel call so format2_cmd dispatches without I/O."""
    fake = mock.Mock(return_value=out.resolve())
    monkeypatch.setattr("smm.format2.cli.reel", fake)
    return fake


def _photo_at(tmp_path) -> Path:
    photo = tmp_path / "p.jpg"
    from PIL import Image
    Image.new("RGB", (1, 1)).save(photo)
    return photo


def test_cta_clip_flag_overrides_brief_field(tmp_path, monkeypatch):
    """--cta-clip wins over whatever the brief default would be."""
    from smm.format2.cli import format2_cmd
    photo = _photo_at(tmp_path)
    out = tmp_path / "out.mp4"
    cta = tmp_path / "my_cta.mp4"
    cta.write_bytes(b"x")  # existence-only — validate_brief checks is_file()
    fake_reel = _patch_reel(monkeypatch, out)

    args = _make_args(name="N", photo=str(photo), out=str(out),
                      rebuild_matte=True, cta_clip=str(cta))
    rc = format2_cmd(args)
    assert rc == 0
    brief_passed = fake_reel.call_args.args[0]
    assert brief_passed.compositor.cta_clip_path == str(cta)


def test_no_cta_flag_disables_cta_even_when_default_exists(
    tmp_path, monkeypatch,
):
    """--no-cta wins over the convenience default + explicit --cta-clip."""
    from smm.format2.cli import format2_cmd
    photo = _photo_at(tmp_path)
    out = tmp_path / "out.mp4"
    # Pretend the default CTA exists.
    default_cta = tmp_path / "format2_cta.mp4"
    default_cta.write_bytes(b"x")
    monkeypatch.setattr(
        "smm.format2.cli.DEFAULT_CTA_CLIP_PATH", str(default_cta),
    )
    fake_reel = _patch_reel(monkeypatch, out)

    args = _make_args(name="N", photo=str(photo), out=str(out),
                      rebuild_matte=True, no_cta=True)
    rc = format2_cmd(args)
    assert rc == 0
    brief_passed = fake_reel.call_args.args[0]
    assert brief_passed.compositor.cta_clip_path is None


def test_positional_mode_auto_picks_default_cta_when_present(
    tmp_path, monkeypatch,
):
    """Bare positional run auto-populates cta_clip_path if the default exists."""
    from smm.format2.cli import format2_cmd
    photo = _photo_at(tmp_path)
    out = tmp_path / "out.mp4"
    default_cta = tmp_path / "format2_cta.mp4"
    default_cta.write_bytes(b"x")
    monkeypatch.setattr(
        "smm.format2.cli.DEFAULT_CTA_CLIP_PATH", str(default_cta),
    )
    fake_reel = _patch_reel(monkeypatch, out)

    args = _make_args(name="N", photo=str(photo), out=str(out),
                      rebuild_matte=True)
    rc = format2_cmd(args)
    assert rc == 0
    brief_passed = fake_reel.call_args.args[0]
    assert brief_passed.compositor.cta_clip_path == str(default_cta)


def test_positional_mode_no_default_when_file_missing(
    tmp_path, monkeypatch,
):
    """If the convention path doesn't exist, leave cta_clip_path as None."""
    from smm.format2.cli import format2_cmd
    photo = _photo_at(tmp_path)
    out = tmp_path / "out.mp4"
    missing = tmp_path / "does_not_exist.mp4"  # not written
    monkeypatch.setattr(
        "smm.format2.cli.DEFAULT_CTA_CLIP_PATH", str(missing),
    )
    fake_reel = _patch_reel(monkeypatch, out)

    args = _make_args(name="N", photo=str(photo), out=str(out),
                      rebuild_matte=True)
    rc = format2_cmd(args)
    assert rc == 0
    brief_passed = fake_reel.call_args.args[0]
    assert brief_passed.compositor.cta_clip_path is None


def test_inputs_mode_does_not_auto_apply_default_cta(
    tmp_path, monkeypatch,
):
    """--inputs run respects the brief's cta_clip_path (None) — convenience
    default only fires for positional mode where the user can't author one."""
    from smm.format2.cli import format2_cmd
    photo = _photo_at(tmp_path)
    template = tmp_path / "t.mp4"; template.write_bytes(b"x")
    srt = tmp_path / "t.srt"; srt.write_text(_FAKE_SRT_FOR_CLI)
    matte = tmp_path / "m.mov"; matte.write_bytes(b"x")
    out = tmp_path / "out.mp4"
    inputs = _make_inputs_yaml(tmp_path, photo, template, srt, matte)
    default_cta = tmp_path / "format2_cta.mp4"
    default_cta.write_bytes(b"x")  # exists, but inputs-mode ignores it.
    monkeypatch.setattr(
        "smm.format2.cli.DEFAULT_CTA_CLIP_PATH", str(default_cta),
    )
    fake_reel = _patch_reel(monkeypatch, out)

    args = _make_args(inputs=str(inputs), out=str(out), rebuild_matte=True)
    rc = format2_cmd(args)
    assert rc == 0
    brief_passed = fake_reel.call_args.args[0]
    assert brief_passed.compositor.cta_clip_path is None


def test_speed_flag_overrides_brief_default(tmp_path, monkeypatch):
    """--speed updates brief.compositor.speed before dispatch."""
    from smm.format2.cli import format2_cmd
    photo = _photo_at(tmp_path)
    out = tmp_path / "out.mp4"
    fake_reel = _patch_reel(monkeypatch, out)

    args = _make_args(name="N", photo=str(photo), out=str(out),
                      rebuild_matte=True, speed=1.2)
    rc = format2_cmd(args)
    assert rc == 0
    brief_passed = fake_reel.call_args.args[0]
    assert brief_passed.compositor.speed == pytest.approx(1.2)


def test_speed_out_of_range_rejected_by_validate(tmp_path, monkeypatch):
    """--speed=3.0 fails validate_brief; CLI returns 1 with brief error."""
    from smm.format2.cli import format2_cmd
    photo = _photo_at(tmp_path)
    out = tmp_path / "out.mp4"
    fake_reel = _patch_reel(monkeypatch, out)

    args = _make_args(name="N", photo=str(photo), out=str(out),
                      rebuild_matte=True, speed=3.0)
    rc = format2_cmd(args)
    assert rc == 1
    fake_reel.assert_not_called()
