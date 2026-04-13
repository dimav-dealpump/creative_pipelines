"""Tests for the runner's timeline extraction helpers."""
from eval.alignment.runner import (
    build_line_on_screen_timeline,
    _split_narration_into_lines,
)
from eval.alignment.layer2_grader import LineOnScreen


class TestSplitNarrationIntoLines:
    def test_splits_on_sentence_endings(self):
        text = "Tired of scrolling? Findies helps. Try it today."
        lines = _split_narration_into_lines(text)
        assert len(lines) == 3
        assert lines[0].startswith("Tired")
        assert lines[1].startswith("Findies")
        assert lines[2].startswith("Try")

    def test_handles_no_terminal_punctuation(self):
        text = "one line only"
        lines = _split_narration_into_lines(text)
        assert lines == ["one line only"]


class TestBuildLineOnScreenTimeline:
    def test_maps_lines_to_on_screen_clip(self):
        segment_clip_intervals = [
            (0.0, 2.0, 1),
            (2.0, 4.0, 2),
        ]
        narration = "Hi there. Bye now."
        lines = build_line_on_screen_timeline(
            narration=narration,
            segment_start_sec=0.0,
            segment_end_sec=4.0,
            clip_intervals=segment_clip_intervals,
            starting_line_index=0,
        )
        assert len(lines) == 2
        assert isinstance(lines[0], LineOnScreen)
        assert lines[0].on_screen_asset_id == 1
        assert lines[1].on_screen_asset_id == 2
        assert 0 < lines[0].timestamp_sec < 2
        assert 2 < lines[1].timestamp_sec < 4

    def test_assigns_sequential_indices(self):
        clip_intervals = [(0.0, 6.0, 99)]
        lines = build_line_on_screen_timeline(
            narration="A. B. C.",
            segment_start_sec=0.0,
            segment_end_sec=6.0,
            clip_intervals=clip_intervals,
            starting_line_index=10,
        )
        assert [l.line_index for l in lines] == [10, 11, 12]
        assert all(l.on_screen_asset_id == 99 for l in lines)
