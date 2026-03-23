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


class TestCreativeBriefValidation:
    def test_negative_duration_raises(self):
        with pytest.raises(ValueError, match="duration_target must be positive"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", duration_target=-1,
            )

    def test_zero_duration_raises(self):
        with pytest.raises(ValueError, match="duration_target must be positive"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", duration_target=0,
            )

    def test_style_consistency_too_low(self):
        with pytest.raises(ValueError, match="style_consistency"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", style_consistency=-0.1,
            )

    def test_style_consistency_too_high(self):
        with pytest.raises(ValueError, match="style_consistency"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", style_consistency=1.5,
            )

    def test_invalid_platform_raises(self):
        with pytest.raises(ValueError, match="Unknown platform"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", platform="snapchat",
            )

    def test_invalid_anchor_mode_raises(self):
        with pytest.raises(ValueError, match="style_anchor_mode"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", style_anchor_mode="banana",
            )

    def test_transition_duration_too_low_raises(self):
        with pytest.raises(ValueError, match="transition_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", transition="dissolve",
                transition_duration=0.05,
            )

    def test_transition_duration_too_high_raises(self):
        with pytest.raises(ValueError, match="transition_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", transition="dissolve",
                transition_duration=3.0,
            )

    def test_transition_duration_not_validated_without_transition(self):
        """When transition is None, transition_duration is not validated."""
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", transition_duration=5.0,
        )
        assert brief.transition_duration == 5.0  # allowed when no transition set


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


def _mock_openai(mock_openai_cls, response_dict, prompt_tokens=0, completion_tokens=0):
    """Set up mock OpenAI client returning the given response dict."""
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = json.dumps(response_dict)
    mock_response.usage.prompt_tokens = prompt_tokens
    mock_response.usage.completion_tokens = completion_tokens
    mock_client.chat.completions.create.return_value = mock_response
    return mock_client


class TestCallLlm:
    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_returns_parsed_json(self, mock_openai_cls):
        _mock_openai(mock_openai_cls, {"key": "value"})
        processor = BriefProcessor()
        data, cost = processor._call_llm([{"role": "user", "content": "test"}])
        assert data == {"key": "value"}
        assert isinstance(cost, float)

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_uses_configured_model(self, mock_openai_cls):
        mock_client = _mock_openai(mock_openai_cls, {"ok": True})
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

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_empty_choices_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = []
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        with pytest.raises(ValueError, match="empty choices"):
            processor._call_llm([{"role": "user", "content": "test"}])

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_api_error_wrapped(self, mock_openai_cls):
        from openai import APIError

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.side_effect = APIError(
            message="rate limit", request=MagicMock(), body=None,
        )

        processor = BriefProcessor()
        with pytest.raises(RuntimeError, match="OpenAI API error"):
            processor._call_llm([{"role": "user", "content": "test"}])

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_lazy_client_init(self, mock_openai_cls):
        """Client is not created until first _call_llm / _get_client call."""
        processor = BriefProcessor()
        mock_openai_cls.assert_not_called()
        _mock_openai(mock_openai_cls, {"ok": True})
        processor._call_llm([{"role": "user", "content": "test"}])
        mock_openai_cls.assert_called_once()


MOCK_LLM_RESPONSE = {
    "full_script": "Stop scrolling! This product changes everything. Get yours today at example.com.",
    "segments": [
        {
            "segment_text": "Stop scrolling!",
            "segment_type": "hook",
            "target_duration": 3.0,
            "visual_search_queries": [
                "dramatic close-up of hand reaching toward camera",
                "bold text animation on dark background",
            ],
            "visual_style_hint": "fast cuts, dramatic lighting",
        },
        {
            "segment_text": "This product changes everything.",
            "segment_type": "body",
            "target_duration": 22.0,
            "visual_search_queries": [
                "person using sleek modern product in bright room",
                "overhead shot of product on white surface",
                "smiling person holding product outdoors",
            ],
            "visual_style_hint": "steady medium shots, warm tones",
        },
        {
            "segment_text": "Get yours today at example.com.",
            "segment_type": "cta",
            "target_duration": 5.0,
            "visual_search_queries": [
                "website URL displayed on clean background",
                "hand tapping phone screen with product page",
            ],
            "visual_style_hint": "clean minimal, brand colors",
        },
    ],
}


def _make_brief(**overrides) -> CreativeBrief:
    defaults = dict(
        hook_text="Stop scrolling!",
        body_text="This product changes everything.",
        cta_text="Get yours today at example.com.",
        creative_direction="energetic, bold",
    )
    defaults.update(overrides)
    return CreativeBrief(**defaults)


class TestProcess:
    @patch("src.pipeline.brief_processor.OpenAI")
    def test_happy_path(self, mock_openai_cls):
        _mock_openai(mock_openai_cls, MOCK_LLM_RESPONSE)
        processor = BriefProcessor()
        result = processor.process(_make_brief())

        assert result.full_script == MOCK_LLM_RESPONSE["full_script"]
        assert len(result.segments) == 3
        assert result.estimated_duration == 30.0

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_segment_types_present(self, mock_openai_cls):
        _mock_openai(mock_openai_cls, MOCK_LLM_RESPONSE)
        processor = BriefProcessor()
        result = processor.process(_make_brief())

        types = [s.segment_type for s in result.segments]
        assert "hook" in types
        assert "body" in types
        assert "cta" in types

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_visual_search_queries_nonempty(self, mock_openai_cls):
        _mock_openai(mock_openai_cls, MOCK_LLM_RESPONSE)
        processor = BriefProcessor()
        result = processor.process(_make_brief())

        for segment in result.segments:
            assert len(segment.visual_search_queries) >= 1

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_style_config_propagation(self, mock_openai_cls):
        _mock_openai(mock_openai_cls, MOCK_LLM_RESPONSE)
        ref = Path("/ref/style.mp4")
        brief = _make_brief(
            style_consistency=0.8,
            style_anchor_mode="reference_clip",
            style_reference_path=ref,
        )
        processor = BriefProcessor()
        result = processor.process(brief)

        assert result.style_config.consistency == 0.8
        assert result.style_config.anchor_mode == "reference_clip"
        assert result.style_config.reference_path == ref

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_platform_specs_tiktok(self, mock_openai_cls):
        _mock_openai(mock_openai_cls, MOCK_LLM_RESPONSE)
        processor = BriefProcessor()
        result = processor.process(_make_brief(platform="tiktok"))
        assert result.platform_specs.safe_zone_pct == 0.85

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_invalid_segment_type_raises(self, mock_openai_cls):
        bad_response = {
            "full_script": "test",
            "segments": [{
                "segment_text": "test",
                "segment_type": "intro",
                "target_duration": 5.0,
                "visual_search_queries": ["test"],
                "visual_style_hint": "test",
            }],
        }
        _mock_openai(mock_openai_cls, bad_response)
        processor = BriefProcessor()
        with pytest.raises(ValueError, match="Invalid segment_type"):
            processor.process(_make_brief())

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_empty_queries_raises(self, mock_openai_cls):
        bad_response = {
            "full_script": "test",
            "segments": [{
                "segment_text": "test",
                "segment_type": "hook",
                "target_duration": 5.0,
                "visual_search_queries": [],
                "visual_style_hint": "test",
            }],
        }
        _mock_openai(mock_openai_cls, bad_response)
        processor = BriefProcessor()
        with pytest.raises(ValueError, match="visual_search_queries"):
            processor.process(_make_brief())

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_missing_fields_raises(self, mock_openai_cls):
        _mock_openai(mock_openai_cls, {"full_script": "test"})
        processor = BriefProcessor()
        with pytest.raises(ValueError, match="Missing required field"):
            processor.process(_make_brief())

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_duration_drift_warns(self, mock_openai_cls, caplog):
        drifted = {
            "full_script": "test",
            "segments": [
                {
                    "segment_text": "hook",
                    "segment_type": "hook",
                    "target_duration": 20.0,
                    "visual_search_queries": ["test visual"],
                    "visual_style_hint": "test",
                },
                {
                    "segment_text": "cta",
                    "segment_type": "cta",
                    "target_duration": 20.0,
                    "visual_search_queries": ["test visual"],
                    "visual_style_hint": "test",
                },
            ],
        }
        _mock_openai(mock_openai_cls, drifted)
        processor = BriefProcessor()
        with caplog.at_level(logging.WARNING):
            result = processor.process(_make_brief(duration_target=30))

        assert "duration" in caplog.text.lower()
        assert result.estimated_duration == 40.0

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_missing_style_hint_warns(self, mock_openai_cls, caplog):
        response = {
            "full_script": "test",
            "segments": [{
                "segment_text": "test",
                "segment_type": "hook",
                "target_duration": 30.0,
                "visual_search_queries": ["close-up shot", "wide angle"],
            }],
        }
        _mock_openai(mock_openai_cls, response)
        processor = BriefProcessor()
        with caplog.at_level(logging.WARNING):
            result = processor.process(_make_brief())

        assert "visual_style_hint" in caplog.text
        assert result.segments[0].visual_style_hint == ""


class TestCreativeBriefNewFields:
    def test_new_field_defaults(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c", creative_direction="d"
        )
        assert brief.transition is None
        assert brief.transition_duration == 0.5
        assert brief.voice_id == "default"
        assert brief.caption_style == "bold_white"
        assert brief.output_path == Path("output/final.mp4")

    def test_new_fields_can_be_set(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c", creative_direction="d",
            transition="fade",
            transition_duration=1.0,
            voice_id="en_us_001",
            caption_style="minimal",
            output_path=Path("out/custom.mp4"),
        )
        assert brief.transition == "fade"
        assert brief.transition_duration == 1.0
        assert brief.voice_id == "en_us_001"
        assert brief.caption_style == "minimal"
        assert brief.output_path == Path("out/custom.mp4")


class TestProcessedBriefProcessingCost:
    def test_processing_cost_defaults_to_zero(self):
        segments = [
            ScriptSegment(
                segment_text="Hook",
                segment_type="hook",
                target_duration=5.0,
                visual_search_queries=["test visual"],
                visual_style_hint="fast cuts",
            )
        ]
        processed = ProcessedBrief(
            full_script="Hook",
            segments=segments,
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None),
        )
        assert processed.processing_cost == 0.0

    def test_processing_cost_can_be_set(self):
        segments = [
            ScriptSegment(
                segment_text="Hook",
                segment_type="hook",
                target_duration=5.0,
                visual_search_queries=["test visual"],
                visual_style_hint="fast cuts",
            )
        ]
        processed = ProcessedBrief(
            full_script="Hook",
            segments=segments,
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None),
            processing_cost=0.00042,
        )
        assert processed.processing_cost == 0.00042


class TestCallLlmReturnsTuple:
    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_returns_tuple(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"key": "value"})
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        result = processor._call_llm([{"role": "user", "content": "test"}])
        assert isinstance(result, tuple)
        assert len(result) == 2

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_cost_calculation(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"key": "value"})
        mock_response.usage.prompt_tokens = 1_000_000
        mock_response.usage.completion_tokens = 1_000_000
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        data, cost = processor._call_llm([{"role": "user", "content": "test"}])
        # cost = (1_000_000 * 0.15 + 1_000_000 * 0.60) / 1_000_000 = 0.75
        assert abs(cost - 0.75) < 1e-9
        assert data == {"key": "value"}

    @patch("src.pipeline.brief_processor.OpenAI")
    def test_call_llm_no_usage_returns_zero_cost(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"key": "value"})
        mock_response.usage = None
        mock_client.chat.completions.create.return_value = mock_response

        processor = BriefProcessor()
        data, cost = processor._call_llm([{"role": "user", "content": "test"}])
        assert cost == 0.0
        assert data == {"key": "value"}


class TestProcessPopulatesProcessingCost:
    @patch("src.pipeline.brief_processor.BriefProcessor._call_llm")
    def test_process_propagates_cost(self, mock_call_llm):
        mock_call_llm.return_value = (MOCK_LLM_RESPONSE, 0.00123)
        processor = BriefProcessor()
        result = processor.process(_make_brief())
        assert abs(result.processing_cost - 0.00123) < 1e-9

    @patch("src.pipeline.brief_processor.BriefProcessor._call_llm")
    def test_process_zero_cost(self, mock_call_llm):
        mock_call_llm.return_value = (MOCK_LLM_RESPONSE, 0.0)
        processor = BriefProcessor()
        result = processor.process(_make_brief())
        assert result.processing_cost == 0.0
