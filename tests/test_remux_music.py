"""Tests for music re-mux via intermediate system."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestRemuxMusic:
    def test_remux_calls_music_mixer_and_composer(self):
        """remux_music loads intermediate, mixes new music, burns captions."""
        from src.pipeline.stage1 import Stage1Pipeline

        stage1 = Stage1Pipeline.__new__(Stage1Pipeline)
        stage1.music_mixer = MagicMock()
        stage1.composer = MagicMock()
        stage1.captions = MagicMock()

        mock_intermediate = {
            "pre_audio_video": Path("/tmp/pre_audio.mp4"),
            "voiceover_audio": Path("/tmp/voiceover.mp3"),
            "word_timestamps": [MagicMock(word="hello", start_ms=0, end_ms=500)],
        }

        with patch("src.pipeline.stage1.load_intermediate", return_value=mock_intermediate), \
             patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "unlink", return_value=None):
            stage1.remux_music(
                intermediate_id="test123",
                music_path=Path("/tmp/music.mp3"),
                music_volume=0.3,
                music_duck=True,
                music_loop=True,
                music_fade_in=2.0,
                music_fade_out=2.0,
                music_trim_start=0.0,
                music_trim_end=None,
                caption_style=MagicMock(),
                output_path=Path("/tmp/output.mp4"),
            )

        stage1.music_mixer.mix_music_with_voiceover.assert_called_once()
        stage1.composer.mix_audio.assert_called_once()
