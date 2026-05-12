"""Verify that smm.paths exposes the 4 format-2 constants and they
resolve to absolute paths under assets/smm/."""
from smm.paths import (
    REEL2_TEMPLATE,
    REEL2_TEMPLATE_SRT,
    REEL2_TEMPLATE_MATTE,
    SEASON_PROMPTS_PATH,
    PROJECT_ROOT,
)


def test_reel2_template_path_under_assets_smm():
    assert REEL2_TEMPLATE.is_absolute()
    assert REEL2_TEMPLATE.name == "reel_format_2_speaker_template.mp4"
    assert REEL2_TEMPLATE.parent.name == "smm"
    assert PROJECT_ROOT in REEL2_TEMPLATE.parents


def test_reel2_template_srt_path_under_assets_smm():
    assert REEL2_TEMPLATE_SRT.name == "reel_format_2_speaker_template.srt"
    assert REEL2_TEMPLATE_SRT.parent == REEL2_TEMPLATE.parent


def test_reel2_template_matte_path_under_assets_smm():
    assert REEL2_TEMPLATE_MATTE.name == "reel_format_2_speaker_template_matte.mov"
    assert REEL2_TEMPLATE_MATTE.parent == REEL2_TEMPLATE.parent


def test_seasons_json_path_under_assets_smm():
    assert SEASON_PROMPTS_PATH.name == "seasons.json"
    assert SEASON_PROMPTS_PATH.parent == REEL2_TEMPLATE.parent


def test_existing_template_video_present_on_disk():
    """The .mp4 was committed previously; this guards against accidental deletion."""
    assert REEL2_TEMPLATE.is_file(), f"missing committed asset: {REEL2_TEMPLATE}"
