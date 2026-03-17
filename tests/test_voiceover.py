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
