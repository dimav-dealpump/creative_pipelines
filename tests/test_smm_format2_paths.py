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
    """Guard against accidental deletion when the asset is locally present.

    The .mp4 is gitignored (22 MB local-only asset; see design spec
    docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
    for fetch instructions). On fresh clones this test is skipped — the file
    must be manually placed at the canonical path before workstream-3+
    rendering tests can run.
    """
    import pytest
    if not REEL2_TEMPLATE.is_file():
        pytest.skip(
            f"manual asset missing: {REEL2_TEMPLATE} — "
            f"copy from a source checkout or re-record the template; "
            f"see design spec for details"
        )
    # File exists; spot-check it is a real, non-empty video file.
    assert REEL2_TEMPLATE.stat().st_size > 0


def test_format2_matte_cache_dir_under_assets_smm():
    from smm.paths import FORMAT2_MATTE_CACHE_DIR
    assert FORMAT2_MATTE_CACHE_DIR.is_absolute()
    assert FORMAT2_MATTE_CACHE_DIR.name == "format2_matte_cache"
    assert FORMAT2_MATTE_CACHE_DIR.parent.name == "smm"
    assert PROJECT_ROOT in FORMAT2_MATTE_CACHE_DIR.parents


def test_format2_splice_tmp_dir_under_assets_smm():
    from smm.paths import FORMAT2_SPLICE_TMP_DIR
    assert FORMAT2_SPLICE_TMP_DIR.is_absolute()
    assert FORMAT2_SPLICE_TMP_DIR.name == "format2_splice_tmp"
    assert FORMAT2_SPLICE_TMP_DIR.parent.name == "smm"
