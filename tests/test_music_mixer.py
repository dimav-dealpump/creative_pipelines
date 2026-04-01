"""Tests for BackgroundMusicMixer and music discovery."""
import json
import subprocess
from pathlib import Path

import pytest

from src.ffmpeg.music_mixer import BackgroundMusicMixer, discover_music


def _make_mp3(path: Path, duration: float = 3.0, freq: int = 440) -> Path:
    """Generate a short MP3 test file via ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={duration}:sample_rate=44100",
        "-c:a", "libmp3lame", "-b:a", "128k",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip(f"ffmpeg not available: {result.stderr}")
    return path


def _probe_duration(path: Path) -> float:
    """Get audio duration via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return float(json.loads(result.stdout)["format"]["duration"])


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


@pytest.mark.skipif(
    subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0,
    reason="ffmpeg not available",
)
class TestBackgroundMusicMixer:
    def test_basic_mix_produces_output(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=5.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=5.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        result = mixer.mix_music_with_voiceover(vo, music, output)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0

    def test_music_shorter_than_vo_with_loop(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=6.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=2.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output, loop=True)

        dur = _probe_duration(output)
        assert dur >= 5.5
        assert dur <= 7.0

    def test_music_longer_than_vo_trimmed(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output, loop=False)

        dur = _probe_duration(output)
        assert dur >= 2.5
        assert dur <= 4.0

    def test_no_duck_still_produces_output(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=3.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        result = mixer.mix_music_with_voiceover(vo, music, output, duck=False)

        assert output.exists()

    def test_volume_scaling(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=3.0, freq=220)
        output_loud = tmp_path / "loud.mp3"
        output_quiet = tmp_path / "quiet.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output_loud, volume=0.8, duck=False)
        mixer.mix_music_with_voiceover(vo, music, output_quiet, volume=0.1, duck=False)

        assert output_loud.exists()
        assert output_quiet.exists()
        assert output_loud.stat().st_size > 0
        assert output_quiet.stat().st_size > 0

    def test_no_loop_short_music(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=6.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=2.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output, loop=False)

        dur = _probe_duration(output)
        assert dur >= 5.5
        assert dur <= 7.0

    def test_trim_start_offsets_music(self, tmp_path: Path) -> None:
        """Music with trim_start=2.0 should start from 2s into the track."""
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(
            vo, music, output, loop=False, trim_start=2.0,
        )

        assert output.exists()
        dur = _probe_duration(output)
        assert dur >= 2.5
        assert dur <= 4.0

    def test_trim_start_and_end(self, tmp_path: Path) -> None:
        """Music trimmed to a sub-region should still produce valid output."""
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(
            vo, music, output, loop=False, trim_start=2.0, trim_end=5.0,
        )

        assert output.exists()
        dur = _probe_duration(output)
        assert dur >= 2.5
        assert dur <= 4.0

    def test_trim_with_loop(self, tmp_path: Path) -> None:
        """Short trimmed region should loop to fill voiceover duration."""
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=6.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(
            vo, music, output, loop=True, trim_start=1.0, trim_end=3.0,
        )

        assert output.exists()
        dur = _probe_duration(output)
        assert dur >= 5.5
        assert dur <= 7.0
