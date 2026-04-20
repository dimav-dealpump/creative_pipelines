"""Tests for the asset-video path resolver used by the Library page."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def fake_assets(tmp_path: Path) -> Path:
    """Create an assets_dir with one scene file and return the assets_dir path."""
    scenes = tmp_path / "assets" / "scenes"
    scenes.mkdir(parents=True)
    (scenes / "abc_scene_000.mp4").write_bytes(b"fake")
    return tmp_path / "assets"


def test_resolves_absolute_path_that_exists(fake_assets):
    from src.ui.views.library import _resolve_asset_video_path
    abs_path = fake_assets / "scenes" / "abc_scene_000.mp4"
    resolved = _resolve_asset_video_path(str(abs_path), abs_path.name)
    assert resolved is not None
    assert resolved.resolve() == abs_path.resolve()


def test_resolves_relative_stored_path_via_assets_dir(fake_assets):
    """DB has ``assets/scenes/foo.mp4``; resolver should anchor on assets_dir.parent."""
    from src.ui.views import library
    with patch.object(library._settings, "assets_dir", str(fake_assets)):
        resolved = library._resolve_asset_video_path(
            "assets/scenes/abc_scene_000.mp4", "abc_scene_000.mp4"
        )
    assert resolved is not None
    assert resolved.name == "abc_scene_000.mp4"
    assert resolved.exists()


def test_filename_fallback_when_relative_prefix_differs(fake_assets):
    """DB has stale prefix; resolver falls back to assets_dir/scenes/<filename>."""
    from src.ui.views import library
    with patch.object(library._settings, "assets_dir", str(fake_assets)):
        resolved = library._resolve_asset_video_path(
            "some/stale/prefix/abc_scene_000.mp4", "abc_scene_000.mp4"
        )
    assert resolved is not None
    assert resolved.name == "abc_scene_000.mp4"


def test_returns_none_when_file_truly_missing(fake_assets):
    from src.ui.views import library
    with patch.object(library._settings, "assets_dir", str(fake_assets)):
        resolved = library._resolve_asset_video_path(
            "assets/scenes/does_not_exist.mp4", "does_not_exist.mp4"
        )
    assert resolved is None
