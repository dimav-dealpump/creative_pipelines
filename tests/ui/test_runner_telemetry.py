"""Verify PipelineRunner logs effective tier at INFO on construction."""
from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from src.config import PipelineTier


class TestRunnerTelemetry:
    def test_fast_tier_log(self, caplog):
        with caplog.at_level(logging.INFO, logger="src.ui.pipeline_runner"), \
             patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=PipelineTier.FAST)
        assert any(
            "PipelineRunner starting with tier=fast" in r.message
            for r in caplog.records
        ), f"Expected log not found. Records: {[r.message for r in caplog.records]}"

    def test_aligned_tier_log(self, caplog):
        with caplog.at_level(logging.INFO, logger="src.ui.pipeline_runner"), \
             patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"), \
             patch.dict("sys.modules", {
                 "google": MagicMock(),
                 "google.genai": MagicMock(),
                 "google.genai.types": MagicMock(),
                 "src.pipeline.vision_judge": MagicMock(VisionJudge=MagicMock()),
             }):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=PipelineTier.ALIGNED)
        assert any(
            "PipelineRunner starting with tier=aligned" in r.message
            for r in caplog.records
        ), f"Expected log not found. Records: {[r.message for r in caplog.records]}"

    def test_none_tier_logs_settings_default(self, caplog):
        with caplog.at_level(logging.INFO, logger="src.ui.pipeline_runner"), \
             patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=None)
        assert any(
            "PipelineRunner starting with tier=fast" in r.message
            for r in caplog.records
        ), f"Expected log not found. Records: {[r.message for r in caplog.records]}"
