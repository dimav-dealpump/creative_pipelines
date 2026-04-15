"""Tests for VoiceoverGenerator.regenerate_full_script thin wrapper."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.voiceover.elevenlabs_tts import VoiceoverGenerator, VoiceoverResult


def _make_mock_result() -> VoiceoverResult:
    return VoiceoverResult(
        audio_path=Path("output/voiceover.mp3"),
        duration_seconds=5.0,
        word_timestamps=[],
    )


class TestRegenerateFullScript:
    def test_delegates_to_generate(self):
        """regenerate_full_script must call generate with the same arguments."""
        gen = MagicMock(spec=VoiceoverGenerator)
        expected = _make_mock_result()
        gen.generate.return_value = expected

        # Call the real method with a bound self=gen via unbound call
        result = VoiceoverGenerator.regenerate_full_script(gen, "Hello world")

        gen.generate.assert_called_once_with(
            text="Hello world",
            voice_id="default",
            output_path=Path("output/voiceover.mp3"),
            voice_settings=None,
            model_id=None,
        )
        assert result is expected

    def test_delegates_custom_args(self):
        """Custom args are forwarded to generate unchanged."""
        gen = MagicMock(spec=VoiceoverGenerator)
        expected = _make_mock_result()
        gen.generate.return_value = expected

        custom_path = Path("output/custom.mp3")
        result = VoiceoverGenerator.regenerate_full_script(
            gen,
            "Updated script",
            voice_id="voice-abc",
            output_path=custom_path,
            model_id="eleven_turbo_v2",
        )

        gen.generate.assert_called_once_with(
            text="Updated script",
            voice_id="voice-abc",
            output_path=custom_path,
            voice_settings=None,
            model_id="eleven_turbo_v2",
        )
        assert result is expected

    def test_returns_voiceover_result(self):
        """Return value is whatever generate returns (a VoiceoverResult)."""
        gen = MagicMock(spec=VoiceoverGenerator)
        expected = _make_mock_result()
        gen.generate.return_value = expected

        result = VoiceoverGenerator.regenerate_full_script(gen, "Script text")

        assert isinstance(result, VoiceoverResult)
