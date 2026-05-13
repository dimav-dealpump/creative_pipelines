"""smm format2 CLI: argparse contract + validate-only stub.

The end-to-end render pipeline lives in workstreams 2-5; this task only
verifies that arg parsing is wired correctly and the validate-only stub
exits with the right return code for each failure mode.
"""
import sys
from pathlib import Path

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


def test_smm_format2_validate_only_stub_returns_zero(capsys, tmp_path):
    """Valid positional inputs + --rebuild-matte → validation passes,
    stub prints 'not implemented' and returns 0."""
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "Jessica Alba", str(SAMPLE_PHOTO),
        "-o", str(out),
        "--rebuild-matte",  # tell validate_brief to skip the matte check
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "not yet implemented" in stdout
    assert "Jessica Alba" in stdout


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


def test_smm_format2_yaml_inputs_path(capsys, tmp_path):
    """--inputs <yaml> loads the brief from disk and validates."""
    out = tmp_path / "reel.mp4"
    rc = smm_main([
        "format2", "--inputs", str(SAMPLE_YAML),
        "-o", str(out),
        "--rebuild-matte",
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Jessica Alba" in stdout


def test_smm_format2_cli_overrides_apply_to_brief(capsys, tmp_path, monkeypatch):
    """--look-id, --voice-id, --heygen-speed, --burn-captions reach the brief."""
    captured = {}

    # Monkey-patch validate_brief so we can inspect the assembled brief.
    import smm.format2.cli as cli_mod

    def fake_validate(brief, *, require_matte):
        captured["look_id"] = brief.heygen.look_id
        captured["voice_id"] = brief.heygen.voice_id
        captured["speed"] = brief.heygen.speed
        captured["burned_enabled"] = brief.compositor.burned_captions.enabled

    monkeypatch.setattr(cli_mod, "validate_brief", fake_validate)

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
