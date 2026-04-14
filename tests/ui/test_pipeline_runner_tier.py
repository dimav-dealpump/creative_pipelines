"""Tests for PipelineRunner tier constructor arg (Phase 2b)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import PipelineTier, Settings


class TestRunnerTierArg:
    def test_fast_tier_stored(self):
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner(tier=PipelineTier.FAST)
            assert runner.tier == PipelineTier.FAST

    def test_aligned_tier_stored(self):
        mock_genai = MagicMock()
        mock_genai.Client.return_value = MagicMock()
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"), \
             patch.dict("sys.modules", {
                 "google": MagicMock(),
                 "google.genai": mock_genai,
                 "google.genai.types": MagicMock(),
                 "src.pipeline.vision_judge": MagicMock(VisionJudge=MagicMock()),
             }):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner(tier=PipelineTier.ALIGNED)
            assert runner.tier == PipelineTier.ALIGNED

    def test_no_tier_defaults_to_settings_fast(self):
        fast_settings = Settings(pipeline_tier=PipelineTier.FAST)
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector"), \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"), \
             patch("src.ui.pipeline_runner.settings", fast_settings):
            from src.ui.pipeline_runner import PipelineRunner
            runner = PipelineRunner()
            assert runner.tier == PipelineTier.FAST


class TestRunnerVisionJudgeGating:
    def test_fast_tier_skips_vision_judge(self):
        """VisionJudge must NOT be constructed when tier is FAST."""
        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector") as MockAS, \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=PipelineTier.FAST)
            call_kwargs = MockAS.call_args.kwargs
            assert call_kwargs.get("vision_judge") is None

    def test_aligned_tier_constructs_vision_judge(self):
        """VisionJudge MUST be constructed when tier is ALIGNED."""
        mock_vj = MagicMock()
        mock_genai = MagicMock()
        mock_genai.Client.return_value = MagicMock()

        with patch("src.ui.pipeline_runner.AssetDatabase"), \
             patch("src.ui.pipeline_runner.EmbeddingService"), \
             patch("src.ui.pipeline_runner.BriefProcessor"), \
             patch("src.ui.pipeline_runner.AssetSelector") as MockAS, \
             patch("src.ui.pipeline_runner.Stage1Pipeline"), \
             patch("src.ui.pipeline_runner.AssetIngestor"), \
             patch.dict("sys.modules", {
                 "google": MagicMock(),
                 "google.genai": mock_genai,
                 "google.genai.types": MagicMock(),
                 "src.pipeline.vision_judge": MagicMock(VisionJudge=mock_vj),
             }):
            from src.ui.pipeline_runner import PipelineRunner
            PipelineRunner(tier=PipelineTier.ALIGNED)
            mock_vj.assert_called_once()
            call_kwargs = MockAS.call_args.kwargs
            assert call_kwargs.get("vision_judge") is not None
