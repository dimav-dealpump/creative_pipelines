from pathlib import Path

from src.voiceover.elevenlabs_tts import VoiceoverResult, WordTimestamp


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


from src.voiceover.elevenlabs_tts import VoiceoverGenerator


def test_estimate_cost():
    gen = VoiceoverGenerator(client=object())  # dummy client, not used
    assert gen.estimate_cost("hello") == 5 * 0.0003
    assert gen.estimate_cost("") == 0.0
    assert gen.estimate_cost("a" * 1000) == 1000 * 0.0003


from src.voiceover.elevenlabs_tts import _chars_to_words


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


from src.voiceover.elevenlabs_tts import _distribute_words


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
