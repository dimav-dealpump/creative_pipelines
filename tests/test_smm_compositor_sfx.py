"""Unit tests for src/smm/compositor/sfx.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.compositor.sfx import (
    SfxLibraryError, list_sfx_library, pick_sample_for_boundary,
)


def _make_library(tmp_path: Path, names: list[str]) -> Path:
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    for n in names:
        (sfx_dir / n).write_bytes(b"")  # empty placeholder; ffmpeg never opens here
    return sfx_dir


def test_list_sfx_library_returns_sorted_mp3s(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_3.mp3", "whoosh_1.mp3", "whoosh_2.mp3"])
    paths = list_sfx_library(sfx_dir)
    assert [p.name for p in paths] == ["whoosh_1.mp3", "whoosh_2.mp3", "whoosh_3.mp3"]


def test_list_sfx_library_skips_non_whoosh_files(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_a.mp3", "other.mp3", "README.md"])
    paths = list_sfx_library(sfx_dir)
    assert [p.name for p in paths] == ["whoosh_a.mp3"]


def test_list_sfx_library_missing_directory_raises(tmp_path):
    with pytest.raises(SfxLibraryError, match="does not exist"):
        list_sfx_library(tmp_path / "missing")


def test_list_sfx_library_empty_directory_raises(tmp_path):
    sfx_dir = tmp_path / "empty_sfx"
    sfx_dir.mkdir()
    with pytest.raises(SfxLibraryError, match="no whoosh_"):
        list_sfx_library(sfx_dir)


def test_pick_sample_for_boundary_cycles_modulo(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_a.mp3", "whoosh_b.mp3", "whoosh_c.mp3"])
    library = list_sfx_library(sfx_dir)
    assert pick_sample_for_boundary(library, 0).name == "whoosh_a.mp3"
    assert pick_sample_for_boundary(library, 1).name == "whoosh_b.mp3"
    assert pick_sample_for_boundary(library, 2).name == "whoosh_c.mp3"
    assert pick_sample_for_boundary(library, 3).name == "whoosh_a.mp3"   # wraps
    assert pick_sample_for_boundary(library, 7).name == "whoosh_b.mp3"


def test_pick_sample_for_boundary_empty_library_raises(tmp_path):
    with pytest.raises(SfxLibraryError, match="empty"):
        pick_sample_for_boundary([], 0)


def test_pick_sample_for_boundary_negative_index_raises(tmp_path):
    sfx_dir = _make_library(tmp_path, ["whoosh_a.mp3"])
    library = list_sfx_library(sfx_dir)
    with pytest.raises(ValueError, match="non-negative"):
        pick_sample_for_boundary(library, -1)
