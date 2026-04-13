"""Tests for eval/alignment/types.py dataclasses."""
from eval.alignment.types import (
    AlignmentReport,
    LabeledLine,
    LineGrade,
    RetrievalMetrics,
)


class TestLabeledLine:
    def test_construction(self):
        line = LabeledLine(
            line_index=0,
            narration="Tired of scrolling endlessly?",
            acceptable_asset_ids=[42, 43, 44],
            notes="hook line, expect phone in hand",
        )
        assert line.line_index == 0
        assert line.acceptable_asset_ids == [42, 43, 44]
        assert line.notes == "hook line, expect phone in hand"


class TestRetrievalMetrics:
    def test_recall_at_k(self):
        m = RetrievalMetrics(
            recall_at_1=0.6,
            recall_at_5=0.8,
            recall_at_12=0.9,
            per_line_hits={0: 1, 1: 5, 2: 12},
            n_lines=3,
        )
        assert m.recall_at_12 == 0.9
        assert m.per_line_hits[1] == 5


class TestLineGrade:
    def test_grade_fields(self):
        grade = LineGrade(
            line_index=0,
            narration="Tired of scrolling?",
            on_screen_asset_id=42,
            timestamp_sec=1.5,
            semantic_score=80,
            action_score=70,
            beat_score=90,
            overall=80,
            reasoning="phone visible, action matches",
        )
        assert grade.overall == 80
        assert grade.semantic_score == 80


class TestAlignmentReport:
    def test_report_aggregation(self):
        grades = [
            LineGrade(
                line_index=i,
                narration=f"line {i}",
                on_screen_asset_id=i,
                timestamp_sec=float(i),
                semantic_score=80,
                action_score=70,
                beat_score=90,
                overall=80,
                reasoning="",
            )
            for i in range(3)
        ]
        report = AlignmentReport(
            per_line=grades,
            overall=80.0,
            semantic_avg=80.0,
            action_avg=70.0,
            beat_avg=90.0,
            worst_moments=[],
            variant_name="baseline",
            output_path="reports/baseline-2026-04-13/ad.mp4",
        )
        assert report.overall == 80.0
        assert len(report.per_line) == 3
