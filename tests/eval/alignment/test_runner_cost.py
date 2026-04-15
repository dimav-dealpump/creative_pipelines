"""Tests that run_baseline writes cost_breakdown into report.json and report.md."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from eval.alignment.runner import run_baseline
from eval.alignment.types import LabeledLine, RetrievalMetrics


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

_BRIEF_YAML = yaml.dump({
    "product_name": "TestProduct",
    "tags": ["test"],
})

_LABELED_YAML = yaml.dump({
    "labeled_lines": [
        {
            "line_index": 0,
            "narration": "Hello world.",
            "acceptable_asset_ids": ["asset-1"],
            "notes": "",
        }
    ]
})

_FAKE_COST_BREAKDOWN = {
    "shot_planner_usd": 0.0123,
    "vision_judge_usd": 0.0456,
    "narration_rewriter_usd": 0.0789,
    "total_usd": 0.1368,
}


def _make_pipeline_runner(cost_breakdown=None):
    """Return a minimal pipeline_runner callable that emits cost_breakdown."""
    def _run(brief_dict: dict) -> dict:
        return {
            "output_path": "/tmp/fake_output.mp4",
            "segment_timelines": [
                {
                    "narration_text": "Hello world.",
                    "start_sec": 0.0,
                    "end_sec": 3.0,
                    "clip_intervals": [(0.0, 3.0, "asset-1")],
                    "segment_id": "seg-0",
                }
            ],
            **({"cost_breakdown": cost_breakdown} if cost_breakdown is not None else {}),
        }
    return _run


def _fake_retrieval_metrics() -> RetrievalMetrics:
    return RetrievalMetrics(
        recall_at_1=1.0,
        recall_at_5=1.0,
        recall_at_12=1.0,
        per_line_hits={0: 1},
        n_lines=1,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRunBaselineCostReporting:
    """run_baseline must write cost_breakdown to report.json and report.md."""

    def _run(self, tmp_path: Path, cost_breakdown=_FAKE_COST_BREAKDOWN):
        brief_path = tmp_path / "brief.yaml"
        brief_path.write_text(_BRIEF_YAML)
        labeled_path = tmp_path / "labeled.yaml"
        labeled_path.write_text(_LABELED_YAML)
        reference_path = tmp_path / "reference.mp4"
        reference_path.write_bytes(b"")
        out_dir = tmp_path / "out"

        pipeline_runner = _make_pipeline_runner(cost_breakdown)

        fake_comparison = {
            "side_by_side": tmp_path / "side_by_side.mp4",
            "markdown": tmp_path / "comparison.md",
        }

        with (
            patch(
                "eval.alignment.runner.compute_retrieval_metrics",
                return_value=_fake_retrieval_metrics(),
            ),
            patch(
                "eval.alignment.runner.make_live_retrieval_fn",
                return_value=lambda q: ["asset-1"],
            ),
            patch(
                "eval.alignment.runner.build_reference_comparison",
                return_value=fake_comparison,
            ),
        ):
            result = run_baseline(
                brief_path=brief_path,
                labeled_set_path=labeled_path,
                reference_path=reference_path,
                out_dir=out_dir,
                database=MagicMock(),
                embedding_service=MagicMock(),
                pipeline_runner=pipeline_runner,
                vision_client=MagicMock(),
                skip_layer2=True,
                variant_label="test",
            )
        return result, out_dir

    def test_cost_breakdown_in_returned_dict(self, tmp_path):
        result, _ = self._run(tmp_path)
        assert "cost_breakdown" in result
        cb = result["cost_breakdown"]
        assert cb["shot_planner_usd"] == pytest.approx(0.0123)
        assert cb["vision_judge_usd"] == pytest.approx(0.0456)
        assert cb["narration_rewriter_usd"] == pytest.approx(0.0789)
        assert cb["total_usd"] == pytest.approx(0.1368)

    def test_cost_breakdown_in_report_json(self, tmp_path):
        _, out_dir = self._run(tmp_path)
        report = json.loads((out_dir / "report.json").read_text())
        assert "cost_breakdown" in report
        cb = report["cost_breakdown"]
        assert cb["shot_planner_usd"] == pytest.approx(0.0123)
        assert cb["total_usd"] == pytest.approx(0.1368)

    def test_cost_section_in_report_md(self, tmp_path):
        _, out_dir = self._run(tmp_path)
        md = (out_dir / "report.md").read_text()
        assert "## Cost breakdown" in md
        assert "ShotPlanner:" in md
        assert "VisionJudge:" in md
        assert "NarrationRewriter:" in md
        assert "**Total**:" in md
        assert "$0.0123" in md
        assert "$0.1368" in md

    def test_backward_compat_missing_cost_breakdown(self, tmp_path):
        """When pipeline_runner returns no cost_breakdown, report.json gets $0.00 values."""
        result, out_dir = self._run(tmp_path, cost_breakdown=None)
        report = json.loads((out_dir / "report.json").read_text())
        cb = report["cost_breakdown"]
        assert cb["total_usd"] == 0.0
        assert cb["shot_planner_usd"] == 0.0
        # report.md still has the Cost section
        md = (out_dir / "report.md").read_text()
        assert "## Cost breakdown" in md
        assert "$0.0000" in md


