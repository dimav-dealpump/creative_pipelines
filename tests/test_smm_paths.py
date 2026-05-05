from smm.paths import (
    ASSETS,
    CARDS_DIR,
    CUTOUTS_DIR,
    HEYGEN_RUNS_DIR,
    MATTED_MOV,
    OVERLAYS_DIR,
    PALETTE_JSON,
    PROJECT_ROOT,
    RECOLORED_CACHE_DIR,
)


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
    for p in (
        PROJECT_ROOT, ASSETS, PALETTE_JSON, MATTED_MOV, OVERLAYS_DIR,
        CUTOUTS_DIR, CARDS_DIR, HEYGEN_RUNS_DIR, RECOLORED_CACHE_DIR,
    ):
        assert p.is_absolute(), f"{p} is not absolute"


def test_load_palette_works_from_arbitrary_cwd(tmp_path, monkeypatch):
    """Verify smm modules can be imported and palette loaded when CWD is not the repo root."""
    monkeypatch.chdir(tmp_path)
    # Re-import to be safe; both should work from an unrelated CWD
    from smm.pantone import load_palette
    from smm.paths import PROJECT_ROOT
    p = load_palette()
    assert "red" in p, "palette did not load from non-repo CWD"
    assert PROJECT_ROOT.exists()


def test_heygen_runs_dir_under_assets():
    """HEYGEN_RUNS_DIR should be nested under ASSETS / "smm"."""
    assert HEYGEN_RUNS_DIR.parent == ASSETS / "smm"


def test_recolored_cache_dir_under_assets():
    """RECOLORED_CACHE_DIR should be nested under ASSETS / "smm"."""
    assert RECOLORED_CACHE_DIR == ASSETS / "smm" / "recolored_cache"
