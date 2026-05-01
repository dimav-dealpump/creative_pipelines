from pathlib import Path

from smm.paths import PROJECT_ROOT, ASSETS, PALETTE_JSON, MATTED_MOV, OVERLAYS_DIR, CUTOUTS_DIR, CARDS_DIR


def test_project_root_contains_pyproject():
    """PROJECT_ROOT should point at the actual repo root."""
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_assets_under_project_root():
    assert ASSETS == PROJECT_ROOT / "assets"


def test_palette_json_under_assets():
    assert PALETTE_JSON.is_relative_to(ASSETS)
    assert PALETTE_JSON.name == "palette.json"


def test_path_constants_are_absolute():
    """All exported paths should be absolute, not CWD-relative."""
    for p in (PALETTE_JSON, MATTED_MOV, OVERLAYS_DIR, CUTOUTS_DIR, CARDS_DIR):
        assert p.is_absolute(), f"{p} is not absolute"
