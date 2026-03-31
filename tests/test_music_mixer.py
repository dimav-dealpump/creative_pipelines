"""Tests for BackgroundMusicMixer and music discovery."""
import pytest
from pathlib import Path

from src.ffmpeg.music_mixer import discover_music


class TestDiscoverMusic:
    def test_missing_directory_returns_empty(self, tmp_path: Path) -> None:
        result = discover_music(tmp_path / "nonexistent")
        assert result == []

    def test_empty_directory_returns_empty(self, tmp_path: Path) -> None:
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        result = discover_music(music_dir)
        assert result == []

    def test_returns_only_mp3_sorted(self, tmp_path: Path) -> None:
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        (music_dir / "beta.mp3").write_bytes(b"fake")
        (music_dir / "alpha.mp3").write_bytes(b"fake")
        (music_dir / "readme.txt").write_bytes(b"not music")
        (music_dir / "track.wav").write_bytes(b"not mp3")
        result = discover_music(music_dir)
        assert [p.name for p in result] == ["alpha.mp3", "beta.mp3"]

    def test_returns_full_paths(self, tmp_path: Path) -> None:
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        (music_dir / "song.mp3").write_bytes(b"fake")
        result = discover_music(music_dir)
        assert result[0] == music_dir / "song.mp3"
