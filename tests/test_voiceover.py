import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.voiceover.elevenlabs_tts import (
    VoiceoverGenerator,
    VoiceoverResult,
    WordTimestamp,
    _chars_to_words,
    _distribute_words,
    _strip_audio_tags,
)


def test_word_timestamp_fields():
    ts = WordTimestamp(word="hello", start_ms=0, end_ms=500)
    assert ts.word == "hello"
    assert ts.start_ms == 0
    assert ts.end_ms == 500


def test_voiceover_result_fields():
    result = VoiceoverResult(
        audio_path=Path("out.mp3"),
        duration_seconds=2.5,
        word_timestamps=[WordTimestamp(word="hi", start_ms=0, end_ms=500)],
    )
    assert result.audio_path == Path("out.mp3")
    assert result.duration_seconds == 2.5
    assert len(result.word_timestamps) == 1


def test_estimate_cost():
    gen = VoiceoverGenerator(client=object())  # dummy client, not used
    assert gen.estimate_cost("hello") == 5 * 0.0003
    assert gen.estimate_cost("") == 0.0
    assert gen.estimate_cost("a" * 1000) == 1000 * 0.0003


def test_chars_to_words():
    chars = ["H", "e", "l", "l", "o", " ", "w", "o", "r", "l", "d"]
    starts = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
    ends = [0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.65]

    words = _chars_to_words(chars, starts, ends)

    assert len(words) == 2
    assert words[0] == WordTimestamp(word="Hello", start_ms=0, end_ms=300)
    assert words[1] == WordTimestamp(word="world", start_ms=350, end_ms=650)


def test_chars_to_words_single_word():
    words = _chars_to_words(["H", "i"], [0.0, 0.1], [0.1, 0.2])
    assert len(words) == 1
    assert words[0] == WordTimestamp(word="Hi", start_ms=0, end_ms=200)


def test_chars_to_words_multiple_spaces():
    chars = ["a", " ", " ", "b"]
    starts = [0.0, 0.1, 0.2, 0.3]
    ends = [0.1, 0.2, 0.3, 0.4]

    words = _chars_to_words(chars, starts, ends)
    assert len(words) == 2
    assert words[0].word == "a"
    assert words[1].word == "b"


def test_distribute_words():
    words = _distribute_words("Hello world foo", duration_seconds=3.0)
    assert len(words) == 3
    assert words[0] == WordTimestamp(word="Hello", start_ms=0, end_ms=1000)
    assert words[1] == WordTimestamp(word="world", start_ms=1000, end_ms=2000)
    assert words[2] == WordTimestamp(word="foo", start_ms=2000, end_ms=3000)


def test_distribute_words_single():
    words = _distribute_words("Hello", duration_seconds=1.5)
    assert len(words) == 1
    assert words[0] == WordTimestamp(word="Hello", start_ms=0, end_ms=1500)


# --- generate() tests ---


def _make_mock_response(*, with_alignment=True, audio_bytes=b"fake-mp3-data"):
    """Build a mock ElevenLabs convert_with_timestamps response."""
    response = MagicMock()
    response.audio_base_64 = base64.b64encode(audio_bytes).decode()

    if with_alignment:
        response.alignment.characters = ["H", "i", " ", "y", "o"]
        response.alignment.character_start_times_seconds = [0.0, 0.1, 0.2, 0.3, 0.4]
        response.alignment.character_end_times_seconds = [0.1, 0.2, 0.3, 0.4, 0.5]
    else:
        response.alignment = None

    return response


def test_generate_with_timestamps(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=True)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=0.5):
        result = gen.generate(text="Hi yo", voice_id="test-voice", output_path=output)

    assert result.audio_path == output
    assert result.duration_seconds == 0.5
    assert len(result.word_timestamps) == 2
    assert result.word_timestamps[0].word == "Hi"
    assert result.word_timestamps[1].word == "yo"

    # Verify audio bytes were written
    assert output.read_bytes() == b"fake-mp3-data"

    # Verify API was called correctly
    mock_client.text_to_speech.convert_with_timestamps.assert_called_once()
    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args
    assert call_kwargs.kwargs["text"] == "Hi yo"
    assert call_kwargs.kwargs["model_id"] == "eleven_v3"


def test_generate_fallback_timestamps(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=2.0):
        result = gen.generate(text="one two", voice_id="v", output_path=output)

    assert len(result.word_timestamps) == 2
    assert result.word_timestamps[0] == WordTimestamp(word="one", start_ms=0, end_ms=1000)
    assert result.word_timestamps[1] == WordTimestamp(word="two", start_ms=1000, end_ms=2000)


def test_generate_empty_text_raises():
    gen = VoiceoverGenerator(client=MagicMock())
    with pytest.raises(ValueError, match="empty"):
        gen.generate(text="", output_path=Path("out.mp3"))
    with pytest.raises(ValueError, match="empty"):
        gen.generate(text="   ", output_path=Path("out.mp3"))


def test_default_voice_id(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", output_path=output)

    call_args = mock_client.text_to_speech.convert_with_timestamps.call_args
    # "default" should resolve to settings.elevenlabs_voice_id
    assert call_args.args[0] == "EXAVITQu4vr4xnSDxMaL"


def test_voice_settings_passthrough(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    mock_settings = MagicMock()  # stand-in for VoiceSettings
    gen = VoiceoverGenerator(client=mock_client, voice_settings=mock_settings)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["voice_settings"] is mock_settings


def test_voice_settings_per_call_override(tmp_path):
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    instance_settings = MagicMock()
    call_settings = MagicMock()
    gen = VoiceoverGenerator(client=mock_client, voice_settings=instance_settings)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output, voice_settings=call_settings)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["voice_settings"] is call_settings


# --- model_id tests ---


def test_model_id_default_is_v3(tmp_path):
    """Default model should be eleven_v3 (from config)."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["model_id"] == "eleven_v3"


def test_model_id_instance_override(tmp_path):
    """model_id passed to __init__ should override config default."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client, model_id="eleven_multilingual_v2")
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output)

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["model_id"] == "eleven_multilingual_v2"


def test_model_id_per_call_override(tmp_path):
    """model_id passed to generate() should override instance model."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client, model_id="eleven_v3")
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text="test", voice_id="v", output_path=output, model_id="eleven_multilingual_v2")

    call_kwargs = mock_client.text_to_speech.convert_with_timestamps.call_args.kwargs
    assert call_kwargs["model_id"] == "eleven_multilingual_v2"


def test_v3_char_limit_exceeded():
    """eleven_v3 should reject text over 5000 chars."""
    gen = VoiceoverGenerator(client=MagicMock(), model_id="eleven_v3")
    long_text = "a " * 2501  # 5002 chars
    with pytest.raises(ValueError, match="5000"):
        gen.generate(text=long_text, voice_id="v", output_path=Path("out.mp3"))


def test_v2_allows_longer_text(tmp_path):
    """eleven_multilingual_v2 should allow up to 10000 chars."""
    mock_client = MagicMock()
    mock_client.text_to_speech.convert_with_timestamps.return_value = (
        _make_mock_response(with_alignment=False)
    )

    gen = VoiceoverGenerator(client=mock_client, model_id="eleven_multilingual_v2")
    text = "a " * 3000  # 6000 chars — over v3 limit but under v2 limit
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=1.0):
        gen.generate(text=text, voice_id="v", output_path=output)

    mock_client.text_to_speech.convert_with_timestamps.assert_called_once()


# --- _strip_audio_tags tests ---


def test_strip_audio_tags_removes_tags():
    words = [
        WordTimestamp(word="[sighs]", start_ms=0, end_ms=100),
        WordTimestamp(word="Hello", start_ms=100, end_ms=300),
        WordTimestamp(word="[excited]", start_ms=300, end_ms=400),
        WordTimestamp(word="world", start_ms=400, end_ms=600),
    ]
    result = _strip_audio_tags(words)
    assert len(result) == 2
    assert result[0].word == "Hello"
    assert result[1].word == "world"


def test_strip_audio_tags_keeps_normal_words():
    words = [
        WordTimestamp(word="Hello", start_ms=0, end_ms=200),
        WordTimestamp(word="world", start_ms=200, end_ms=400),
    ]
    result = _strip_audio_tags(words)
    assert len(result) == 2


def test_strip_audio_tags_keeps_brackets_in_words():
    """Words containing brackets but not fully wrapped should be kept."""
    words = [
        WordTimestamp(word="hello[world", start_ms=0, end_ms=200),
        WordTimestamp(word="test]", start_ms=200, end_ms=400),
    ]
    result = _strip_audio_tags(words)
    assert len(result) == 2


def test_strip_audio_tags_removes_multi_word_tags():
    words = [
        WordTimestamp(word="[laughs softly]", start_ms=0, end_ms=100),
        WordTimestamp(word="That's", start_ms=100, end_ms=300),
        WordTimestamp(word="funny", start_ms=300, end_ms=500),
    ]
    result = _strip_audio_tags(words)
    assert len(result) == 2
    assert result[0].word == "That's"


def test_strip_audio_tags_empty_list():
    assert _strip_audio_tags([]) == []


def test_strip_audio_tags_all_tags():
    words = [
        WordTimestamp(word="[pause]", start_ms=0, end_ms=100),
        WordTimestamp(word="[whispers]", start_ms=100, end_ms=200),
    ]
    result = _strip_audio_tags(words)
    assert len(result) == 0


def test_generate_strips_tags_from_timestamps(tmp_path):
    """Tags in word timestamps should be stripped during generate()."""
    mock_client = MagicMock()
    response = MagicMock()
    response.audio_base_64 = base64.b64encode(b"fake-mp3-data").decode()
    # Simulate V3 alignment that includes tag characters
    response.alignment.characters = [
        "[", "s", "i", "g", "h", "s", "]", " ", "H", "i",
    ]
    response.alignment.character_start_times_seconds = [
        0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.1, 0.15, 0.2,
    ]
    response.alignment.character_end_times_seconds = [
        0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.1, 0.15, 0.2, 0.3,
    ]
    mock_client.text_to_speech.convert_with_timestamps.return_value = response

    gen = VoiceoverGenerator(client=mock_client)
    output = tmp_path / "voice.mp3"

    with patch("src.voiceover.elevenlabs_tts._get_duration", return_value=0.3):
        result = gen.generate(text="[sighs] Hi", voice_id="v", output_path=output)

    # [sighs] should be stripped, only "Hi" remains
    assert len(result.word_timestamps) == 1
    assert result.word_timestamps[0].word == "Hi"
