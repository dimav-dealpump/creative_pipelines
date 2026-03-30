import pytest
from src.voiceover.elevenlabs_tts import WordTimestamp
from src.voiceover.segment_mapper import SegmentVoiceover, map_words_to_segments


class TestMapWordsToSegments:
    def test_exact_match_two_segments(self):
        words = [
            WordTimestamp(word="Hello", start_ms=0, end_ms=500),
            WordTimestamp(word="world", start_ms=550, end_ms=1000),
            WordTimestamp(word="Goodbye", start_ms=1100, end_ms=1600),
            WordTimestamp(word="moon", start_ms=1650, end_ms=2000),
        ]
        segment_texts = ["Hello world", "Goodbye moon"]
        result = map_words_to_segments(words, segment_texts, total_duration=2.0)

        assert len(result) == 2
        assert result[0].start_ms == 0
        assert result[0].end_ms == 1000
        assert result[0].duration_seconds == pytest.approx(1.0)
        assert len(result[0].word_timestamps) == 2
        assert result[1].start_ms == 1100
        assert result[1].end_ms == 2000
        assert result[1].duration_seconds == pytest.approx(0.9)
        assert len(result[1].word_timestamps) == 2

    def test_three_segments(self):
        words = [
            WordTimestamp(word="Stop", start_ms=0, end_ms=400),
            WordTimestamp(word="scrolling", start_ms=450, end_ms=1000),
            WordTimestamp(word="Our", start_ms=1100, end_ms=1300),
            WordTimestamp(word="app", start_ms=1350, end_ms=1600),
            WordTimestamp(word="saves", start_ms=1650, end_ms=1900),
            WordTimestamp(word="time", start_ms=1950, end_ms=2200),
            WordTimestamp(word="Download", start_ms=2300, end_ms=2800),
            WordTimestamp(word="now", start_ms=2850, end_ms=3000),
        ]
        segment_texts = [
            "Stop scrolling",
            "Our app saves time",
            "Download now",
        ]
        result = map_words_to_segments(words, segment_texts, total_duration=3.0)

        assert len(result) == 3
        assert len(result[0].word_timestamps) == 2
        assert len(result[1].word_timestamps) == 4
        assert len(result[2].word_timestamps) == 2
        assert result[0].duration_seconds == pytest.approx(1.0)

    def test_punctuation_ignored_in_matching(self):
        words = [
            WordTimestamp(word="Hello,", start_ms=0, end_ms=500),
            WordTimestamp(word="world!", start_ms=550, end_ms=1000),
            WordTimestamp(word="Bye.", start_ms=1100, end_ms=1500),
        ]
        segment_texts = ["Hello, world!", "Bye."]
        result = map_words_to_segments(words, segment_texts, total_duration=1.5)

        assert len(result) == 2
        assert len(result[0].word_timestamps) == 2
        assert len(result[1].word_timestamps) == 1

    def test_fallback_on_mismatch(self):
        words = [
            WordTimestamp(word="Completely", start_ms=0, end_ms=500),
            WordTimestamp(word="different", start_ms=550, end_ms=1000),
            WordTimestamp(word="output", start_ms=1050, end_ms=1500),
        ]
        segment_texts = ["Hello world", "Goodbye moon"]
        result = map_words_to_segments(words, segment_texts, total_duration=1.5)

        assert len(result) == 2
        assert result[0].duration_seconds == pytest.approx(0.75, abs=0.1)
        assert result[1].duration_seconds == pytest.approx(0.75, abs=0.1)

    def test_single_segment(self):
        words = [
            WordTimestamp(word="Hello", start_ms=0, end_ms=500),
            WordTimestamp(word="world", start_ms=550, end_ms=1000),
        ]
        segment_texts = ["Hello world"]
        result = map_words_to_segments(words, segment_texts, total_duration=1.0)

        assert len(result) == 1
        assert result[0].start_ms == 0
        assert result[0].end_ms == 1000
        assert len(result[0].word_timestamps) == 2

    def test_empty_words_uses_proportional(self):
        segment_texts = ["Hello world", "Goodbye"]
        result = map_words_to_segments([], segment_texts, total_duration=3.0)
        assert len(result) == 2
