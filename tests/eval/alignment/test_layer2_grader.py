"""Tests for the Layer 2 vision grader."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from eval.alignment.layer2_grader import (
    LineOnScreen,
    grade_ad,
    _extract_frame,
)
from eval.alignment.types import AlignmentReport


@pytest.fixture
def sample_mp4(tmp_path) -> Path:
    """Produce a tiny 2-second red mp4 via ffmpeg lavfi."""
    import subprocess
    out = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=red:s=128x128:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(out),
        ],
        check=True, capture_output=True,
    )
    return out


class TestExtractFrame:
    def test_writes_jpeg(self, sample_mp4, tmp_path):
        frame = _extract_frame(sample_mp4, timestamp_sec=1.0, out_dir=tmp_path)
        assert frame.exists()
        assert frame.suffix == ".jpg"
        assert frame.stat().st_size > 0


class TestGradeAd:
    def test_grades_each_line(self, sample_mp4, tmp_path):
        lines = [
            LineOnScreen(
                line_index=0,
                narration="hook line",
                timestamp_sec=0.5,
                on_screen_asset_id=42,
            ),
            LineOnScreen(
                line_index=1,
                narration="body line",
                timestamp_sec=1.5,
                on_screen_asset_id=43,
            ),
        ]

        fake_vision = MagicMock()
        fake_vision.judge.side_effect = [
            {
                "semantic_score": 80, "action_score": 70, "beat_score": 90,
                "overall": 80, "reasoning": "ok",
            },
            {
                "semantic_score": 40, "action_score": 30, "beat_score": 50,
                "overall": 40, "reasoning": "weak",
            },
        ]

        report = grade_ad(
            output_path=sample_mp4,
            lines=lines,
            vision_client=fake_vision,
            variant_name="baseline",
            frame_dir=tmp_path / "frames",
        )

        assert isinstance(report, AlignmentReport)
        assert len(report.per_line) == 2
        assert report.per_line[0].overall == 80
        assert report.per_line[1].overall == 40
        assert report.overall == pytest.approx(60.0)
        assert report.variant_name == "baseline"
        assert fake_vision.judge.call_count == 2

    def test_worst_moments_populated(self, sample_mp4, tmp_path):
        lines = [
            LineOnScreen(0, "a", 0.5, 1),
            LineOnScreen(1, "b", 1.0, 2),
            LineOnScreen(2, "c", 1.5, 3),
        ]
        fake_vision = MagicMock()
        fake_vision.judge.side_effect = [
            {"semantic_score": 90, "action_score": 90, "beat_score": 90,
             "overall": 90, "reasoning": "great"},
            {"semantic_score": 30, "action_score": 40, "beat_score": 50,
             "overall": 40, "reasoning": "mismatch"},
            {"semantic_score": 80, "action_score": 80, "beat_score": 80,
             "overall": 80, "reasoning": "fine"},
        ]
        report = grade_ad(
            output_path=sample_mp4,
            lines=lines,
            vision_client=fake_vision,
            variant_name="baseline",
            frame_dir=tmp_path / "frames",
        )
        assert len(report.worst_moments) >= 1
        assert report.worst_moments[0][1]
