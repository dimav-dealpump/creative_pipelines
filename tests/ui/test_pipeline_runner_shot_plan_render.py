"""Test that PipelineRunner._prepare_clips honors clip_trim_specs from shot-plan selection."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.pipeline.asset_selector import SegmentAssets, TrimSpec


def _make_lavfi_clip(path: Path, duration: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"color=c=red:s=320x240:d={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            str(path),
        ],
        capture_output=True, check=True,
    )


def _mk_asset(path: Path, duration_sec: float) -> MagicMock:
    a = MagicMock()
    a.id = "test-asset-id"
    a.file_path = str(path)
    a.filename = path.name
    a.duration_seconds = duration_sec
    return a


def _mk_segment(target_duration: float) -> MagicMock:
    seg = MagicMock()
    seg.target_duration = target_duration
    return seg


class TestPrepareClipsShotPlanTrimSpecs:
    """Verify _prepare_clips honors clip_trim_specs written by shot-plan selection."""

    pytestmark = pytest.mark.skipif(
        shutil.which("ffmpeg") is None,
        reason="ffmpeg not available",
    )

    def test_prepare_clips_honors_clip_trim_specs(self, tmp_path):
        """Shot-plan selection writes clip_trim_specs; _prepare_clips must trim accordingly."""
        from src.ui.pipeline_runner import PipelineRunner

        runner = PipelineRunner.__new__(PipelineRunner)

        src = tmp_path / "src.mp4"
        _make_lavfi_clip(src, 5.0)
        asset = _mk_asset(src, 5.0)

        sa = SegmentAssets(
            segment=_mk_segment(1.5),
            assets=[asset],
            total_duration=1.5,
            needs_trimming=False,
            avg_content_score=0.5,
            avg_style_score=0.5,
            per_asset_content_scores=[0.5],
            per_asset_style_scores=[0.5],
            clip_trim_specs=[TrimSpec(start_sec=1.0, duration_sec=1.5, anchor_keyframe_ts=1.75)],
        )

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        result = runner._prepare_clips([sa], out_dir, transition_overlap=0.0)

        assert len(result) == 1
        # If the branch fires, the output is a new trimmed file (cut_s0c0_src.mp4),
        # not the original source path.
        assert result[0] != src, "clip_trim_specs was ignored — branch did not fire"
        assert result[0].exists()
        assert "cut_s0c0" in result[0].name

    def test_prepare_clips_skips_none_trim_spec(self, tmp_path):
        """A None in clip_trim_specs means 'no trim for this slot' — pass through."""
        from src.ui.pipeline_runner import PipelineRunner

        runner = PipelineRunner.__new__(PipelineRunner)

        src = tmp_path / "src.mp4"
        _make_lavfi_clip(src, 3.0)
        asset = _mk_asset(src, 3.0)

        sa = SegmentAssets(
            segment=_mk_segment(3.0),
            assets=[asset],
            total_duration=3.0,
            needs_trimming=False,
            avg_content_score=0.5,
            avg_style_score=0.5,
            per_asset_content_scores=[0.5],
            per_asset_style_scores=[0.5],
            clip_trim_specs=[None],  # explicit None — don't trim this slot
        )

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        result = runner._prepare_clips([sa], out_dir, transition_overlap=0.0)

        assert len(result) == 1
        assert result[0] == src  # passed through untouched
