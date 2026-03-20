"""Tests for BriefProcessor and related dataclasses."""
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    PlatformSpecs,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
)


class TestPlatformSpecs:
    def test_meta_preset(self):
        specs = PlatformSpecs.for_platform("meta")
        assert specs.width == 1080
        assert specs.height == 1920
        assert specs.max_duration == 60
        assert specs.safe_zone_pct == 0.9

    def test_tiktok_preset(self):
        specs = PlatformSpecs.for_platform("tiktok")
        assert specs.width == 1080
        assert specs.height == 1920
        assert specs.max_duration == 60
        assert specs.safe_zone_pct == 0.85

    def test_youtube_shorts_preset(self):
        specs = PlatformSpecs.for_platform("youtube_shorts")
        assert specs.width == 1080
        assert specs.height == 1920
        assert specs.max_duration == 60
        assert specs.safe_zone_pct == 0.9

    def test_unknown_platform_raises(self):
        with pytest.raises(ValueError, match="Unknown platform"):
            PlatformSpecs.for_platform("snapchat")


class TestStyleConfig:
    def test_style_config_from_brief(self):
        brief = CreativeBrief(
            hook_text="Look at this!",
            body_text="Amazing product",
            cta_text="Buy now",
            creative_direction="energetic",
            style_consistency=0.7,
            style_anchor_mode="reference_clip",
            style_reference_path=Path("/ref/clip.mp4"),
        )
        config = StyleConfig(
            consistency=brief.style_consistency,
            anchor_mode=brief.style_anchor_mode,
            reference_path=brief.style_reference_path,
        )
        assert config.consistency == 0.7
        assert config.anchor_mode == "reference_clip"
        assert config.reference_path == Path("/ref/clip.mp4")

    def test_style_config_defaults(self):
        brief = CreativeBrief(
            hook_text="Hook",
            body_text="Body",
            cta_text="CTA",
            creative_direction="minimal",
        )
        config = StyleConfig(
            consistency=brief.style_consistency,
            anchor_mode=brief.style_anchor_mode,
            reference_path=brief.style_reference_path,
        )
        assert config.consistency == 0.4
        assert config.anchor_mode == "first_clip"
        assert config.reference_path is None


class TestProcessedBrief:
    def test_estimated_duration_computed(self):
        segments = [
            ScriptSegment(
                segment_text="Hook line",
                segment_type="hook",
                target_duration=3.0,
                visual_search_queries=["dramatic close-up"],
                visual_style_hint="fast cuts",
            ),
            ScriptSegment(
                segment_text="Body content",
                segment_type="body",
                target_duration=22.0,
                visual_search_queries=["product on table"],
                visual_style_hint="steady shot",
            ),
            ScriptSegment(
                segment_text="Call to action",
                segment_type="cta",
                target_duration=5.0,
                visual_search_queries=["brand logo animation"],
                visual_style_hint="clean minimal",
            ),
        ]
        processed = ProcessedBrief(
            full_script="Hook line. Body content. Call to action.",
            segments=segments,
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None),
        )
        assert processed.estimated_duration == 30.0


class TestCallLlm:
    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_returns_parsed_json(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"key": "value"}'
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        result = processor._call_llm([{"role": "user", "content": "test"}])

        assert result == {"key": "value"}
        mock_client.chat.completions.create.assert_called_once()

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_uses_configured_model(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"ok": true}'
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor(model="gpt-4o")
        processor._call_llm([{"role": "user", "content": "test"}])

        call_kwargs = mock_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == "gpt-4o"

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_invalid_json_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "not json at all"
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        with pytest.raises(ValueError, match="Failed to parse LLM response as JSON"):
            processor._call_llm([{"role": "user", "content": "test"}])
