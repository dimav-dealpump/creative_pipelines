"""Tests for BriefProcessor and related dataclasses."""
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
        with pytest.raises(ValueError, match="default_transition_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", default_transition="dissolve",
                default_transition_duration=0.05,
            )

    def test_transition_duration_too_high_raises(self):
        with pytest.raises(ValueError, match="default_transition_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", default_transition="dissolve",
                default_transition_duration=3.0,
            )

    def test_transition_duration_not_validated_without_transition(self):
        """When default_transition is None, default_transition_duration is not validated."""
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", default_transition_duration=5.0,
        )
        assert brief.default_transition_duration == 5.0  # allowed when no transition set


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
        assert config.consistency == 0.05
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


def _make_mock_provider(response_dict, cost=0.0):
    """Create a mock LLMProvider returning the given response."""
    provider = MagicMock()
    provider.call.return_value = (response_dict, cost)
    return provider


class TestCallLlm:
    def test_call_llm_returns_parsed_json(self):
        provider = _make_mock_provider({"key": "value"})
        processor = BriefProcessor(provider=provider)
        data, cost = processor._call_llm([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "test"},
        ])
        assert data == {"key": "value"}
        assert isinstance(cost, float)

    def test_call_llm_extracts_system_and_user(self):
        provider = _make_mock_provider({"ok": True})
        processor = BriefProcessor(provider=provider)
        processor._call_llm([
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
        ])
        provider.call.assert_called_once_with("Be helpful", "Hello")

    def test_call_llm_propagates_cost(self):
        provider = _make_mock_provider({"ok": True}, cost=0.00123)
        processor = BriefProcessor(provider=provider)
        _, cost = processor._call_llm([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "test"},
        ])
        assert abs(cost - 0.00123) < 1e-9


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
    def test_happy_path(self):
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        result = processor.process(_make_brief())
        assert result.full_script == MOCK_LLM_RESPONSE["full_script"]
        assert len(result.segments) == 3
        assert result.estimated_duration == 30.0

    def test_segment_types_present(self):
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        result = processor.process(_make_brief())
        types = [s.segment_type for s in result.segments]
        assert "hook" in types
        assert "body" in types
        assert "cta" in types

    def test_visual_search_queries_nonempty(self):
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        result = processor.process(_make_brief())
        for segment in result.segments:
            assert len(segment.visual_search_queries) >= 1

    def test_style_config_propagation(self):
        ref = Path("/ref/style.mp4")
        brief = _make_brief(
            style_consistency=0.8,
            style_anchor_mode="reference_clip",
            style_reference_path=ref,
        )
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        result = processor.process(brief)
        assert result.style_config.consistency == 0.8
        assert result.style_config.anchor_mode == "reference_clip"
        assert result.style_config.reference_path == ref

    def test_platform_specs_tiktok(self):
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        result = processor.process(_make_brief(platform="tiktok"))
        assert result.platform_specs.safe_zone_pct == 0.85

    def test_invalid_segment_type_raises(self):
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
        provider = _make_mock_provider(bad_response)
        processor = BriefProcessor(provider=provider)
        with pytest.raises(ValueError, match="Invalid segment_type"):
            processor.process(_make_brief())

    def test_empty_queries_raises(self):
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
        provider = _make_mock_provider(bad_response)
        processor = BriefProcessor(provider=provider)
        with pytest.raises(ValueError, match="visual_search_queries"):
            processor.process(_make_brief())

    def test_missing_fields_raises(self):
        provider = _make_mock_provider({"full_script": "test"})
        processor = BriefProcessor(provider=provider)
        with pytest.raises(ValueError, match="Missing required field"):
            processor.process(_make_brief())

    def test_duration_drift_warns(self, caplog):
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
        provider = _make_mock_provider(drifted)
        processor = BriefProcessor(provider=provider)
        with caplog.at_level(logging.WARNING):
            result = processor.process(_make_brief(duration_target=30))
        assert "duration" in caplog.text.lower()
        assert result.estimated_duration == 40.0

    def test_missing_style_hint_warns(self, caplog):
        response = {
            "full_script": "test",
            "segments": [{
                "segment_text": "test",
                "segment_type": "hook",
                "target_duration": 30.0,
                "visual_search_queries": ["close-up shot", "wide angle"],
            }],
        }
        provider = _make_mock_provider(response)
        processor = BriefProcessor(provider=provider)
        with caplog.at_level(logging.WARNING):
            result = processor.process(_make_brief())
        assert "visual_style_hint" in caplog.text
        assert result.segments[0].visual_style_hint == ""


class TestCreativeBriefNewFields:
    def test_new_field_defaults(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c", creative_direction="d"
        )
        assert brief.default_transition is None
        assert brief.default_transition_duration == 0.3
        assert brief.transition_overrides is None
        assert brief.voice_id == "default"
        assert brief.caption_style == "bold_white"
        assert brief.output_path == Path("output/final.mp4")

    def test_new_fields_can_be_set(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c", creative_direction="d",
            default_transition="fade",
            default_transition_duration=1.0,
            voice_id="en_us_001",
            caption_style="minimal",
            output_path=Path("out/custom.mp4"),
        )
        assert brief.default_transition == "fade"
        assert brief.default_transition_duration == 1.0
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
    def test_call_llm_returns_tuple(self):
        provider = _make_mock_provider({"key": "value"}, cost=0.001)
        processor = BriefProcessor(provider=provider)
        result = processor._call_llm([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "test"},
        ])
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_call_llm_cost_from_provider(self):
        provider = _make_mock_provider({"key": "value"}, cost=0.75)
        processor = BriefProcessor(provider=provider)
        data, cost = processor._call_llm([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "test"},
        ])
        assert abs(cost - 0.75) < 1e-9
        assert data == {"key": "value"}

    def test_call_llm_zero_cost(self):
        provider = _make_mock_provider({"key": "value"}, cost=0.0)
        processor = BriefProcessor(provider=provider)
        _, cost = processor._call_llm([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "test"},
        ])
        assert cost == 0.0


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


class TestSystemPromptLoading:
    def test_system_prompt_loads_from_file(self):
        """Prompt file loads and contains expected Findies content."""
        provider = _make_mock_provider({"full_script": "", "segments": []})
        processor = BriefProcessor(provider=provider)
        assert "Findies" in processor._system_prompt
        assert "visual_search_queries" in processor._system_prompt

    def test_system_prompt_missing_raises(self, tmp_path, monkeypatch):
        """Missing prompt file raises clear FileNotFoundError."""
        monkeypatch.setattr(
            "src.pipeline.brief_processor._PROMPT_PATH",
            tmp_path / "nonexistent.md",
        )
        provider = _make_mock_provider({"full_script": "", "segments": []})
        with pytest.raises(FileNotFoundError, match="System prompt not found"):
            BriefProcessor(provider=provider)


class TestTagsField:
    def test_creative_brief_tags_default_empty(self):
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d")
        assert brief.tags == []

    def test_creative_brief_tags_set(self):
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d", tags=["fashion", "beauty"])
        assert brief.tags == ["fashion", "beauty"]

    def test_style_config_tags_default_empty(self):
        config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        assert config.tags == []

    def test_style_config_tags_set(self):
        config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None, tags=["fashion"])
        assert config.tags == ["fashion"]

    def test_process_passes_tags_to_style_config(self):
        """Tags from CreativeBrief are passed through to StyleConfig."""
        from unittest.mock import MagicMock
        provider = MagicMock()
        provider.call.return_value = (
            {
                "full_script": "Test script",
                "segments": [{
                    "segment_text": "Hook text",
                    "segment_type": "hook",
                    "target_duration": 5.0,
                    "visual_search_queries": ["person walking", "outdoor scene"],
                    "visual_style_hint": "warm tones",
                }],
            },
            0.01,
        )
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d", duration_target=5, tags=["fashion", "beauty"])
        result = processor.process(brief)
        assert result.style_config.tags == ["fashion", "beauty"]


class TestCreativeBriefMusicFields:
    def test_music_defaults(self) -> None:
        brief = CreativeBrief(hook_text="Buy now")
        assert brief.background_music_path is None
        assert brief.music_volume == 0.2
        assert brief.music_fade_in == 2.0
        assert brief.music_fade_out == 2.0
        assert brief.music_loop is True
        assert brief.music_duck is True

    def test_music_custom_values(self) -> None:
        brief = CreativeBrief(
            hook_text="Buy now",
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.5,
            music_fade_in=1.0,
            music_fade_out=3.0,
            music_loop=False,
            music_duck=False,
        )
        assert brief.background_music_path == Path("/music/track.mp3")
        assert brief.music_volume == 0.5
        assert brief.music_fade_in == 1.0
        assert brief.music_fade_out == 3.0
        assert brief.music_loop is False
        assert brief.music_duck is False


class TestCreativeBriefTransitionFields:
    def test_default_transition_fields(self):
        brief = CreativeBrief(hook_text="test")
        assert brief.default_transition is None
        assert brief.default_transition_duration == 0.3
        assert brief.transition_overrides is None

    def test_default_transition_with_override(self):
        brief = CreativeBrief(
            hook_text="test",
            default_transition="dissolve",
            transition_overrides=[{"index": 0, "transition": "fade"}],
        )
        assert brief.default_transition == "dissolve"
        assert brief.transition_overrides == [{"index": 0, "transition": "fade"}]

    def test_default_transition_duration_validation(self):
        with pytest.raises(ValueError, match="default_transition_duration"):
            CreativeBrief(
                hook_text="test",
                default_transition="dissolve",
                default_transition_duration=5.0,
            )


class TestCreativeBriefTrimFields:
    def test_negative_trim_start_raises(self):
        with pytest.raises(ValueError, match="music_trim_start"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d", music_trim_start=-1.0,
            )

    def test_trim_end_before_start_raises(self):
        with pytest.raises(ValueError, match="music_trim_end"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                creative_direction="d",
                music_trim_start=5.0, music_trim_end=3.0,
            )

    def test_valid_trim_range_accepted(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
            music_trim_start=10.0, music_trim_end=30.0,
        )
        assert brief.music_trim_start == 10.0
        assert brief.music_trim_end == 30.0

    def test_trim_end_none_accepted(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
            music_trim_start=5.0,
        )
        assert brief.music_trim_start == 5.0
        assert brief.music_trim_end is None


class TestVoiceStyleField:
    def test_voice_style_defaults_to_auto(self):
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c", creative_direction="d")
        assert brief.voice_style == "auto"

    def test_voice_style_can_be_set(self):
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", voice_style="energetic",
        )
        assert brief.voice_style == "energetic"


class TestPromptSelection:
    def test_v3_model_uses_v3_prompt(self):
        """When tts_model is eleven_v3, BriefProcessor should use V3 prompt."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "[square brackets]" in system_prompt
        assert "Audio Tags" in system_prompt

    def test_v2_model_uses_base_prompt(self):
        """When tts_model is eleven_multilingual_v2, use base prompt without tags."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_multilingual_v2")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "Audio Tags" not in system_prompt
        assert "[square brackets]" not in system_prompt

    def test_v3_prompt_contains_style_guidance(self):
        """V3 prompt should have voice_style_guidance injected."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3", voice_style="energetic")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "Lean toward high energy" in system_prompt

    def test_v3_auto_style_gives_freedom(self):
        """Auto style should tell LLM to decide freely."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3", voice_style="auto")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "No stylistic constraints" in system_prompt

    def test_unknown_style_falls_back_to_auto(self):
        """Unknown voice_style should fall back to auto guidance."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3", voice_style="nonexistent_style")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "No stylistic constraints" in system_prompt

    def test_v2_ignores_voice_style(self):
        """V2 model should not inject any style guidance even if voice_style is set."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_multilingual_v2", voice_style="energetic")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "Lean toward high energy" not in system_prompt


class TestPromptSelectionEdgeCases:
    def test_v3_prompt_missing_falls_back_to_base(self, monkeypatch):
        """When V3 prompt file is missing, V3 requests use base prompt."""
        monkeypatch.setattr(
            "src.pipeline.brief_processor._PROMPT_V3_PATH",
            Path("/nonexistent/prompt_v3.md"),
        )
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        # Should use base prompt (no V3 markers)
        assert "Audio Tags" not in system_prompt
        assert "[square brackets]" not in system_prompt

    def test_empty_voice_style_falls_back_to_auto(self):
        """Empty string voice_style should fall back to auto."""
        provider = _make_mock_provider(MOCK_LLM_RESPONSE)
        processor = BriefProcessor(provider=provider)
        brief = _make_brief(tts_model="eleven_v3", voice_style="")
        processor.process(brief)

        call_args = provider.call.call_args
        system_prompt = call_args[0][0]
        assert "No stylistic constraints" in system_prompt


class TestCreativeBriefTargetCutDuration:
    def test_default_is_none(self):
        from src.pipeline.brief_processor import CreativeBrief
        brief = CreativeBrief(hook_text="h", body_text="b", cta_text="c")
        assert brief.target_cut_duration is None

    def test_accepts_valid_range(self):
        from src.pipeline.brief_processor import CreativeBrief
        for val in (0.3, 1.0, 2.5, 5.0):
            brief = CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                target_cut_duration=val,
            )
            assert brief.target_cut_duration == val

    def test_rejects_below_range(self):
        from src.pipeline.brief_processor import CreativeBrief
        with pytest.raises(ValueError, match="target_cut_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                target_cut_duration=0.1,
            )

    def test_rejects_above_range(self):
        from src.pipeline.brief_processor import CreativeBrief
        with pytest.raises(ValueError, match="target_cut_duration"):
            CreativeBrief(
                hook_text="h", body_text="b", cta_text="c",
                target_cut_duration=5.5,
            )


class TestVisualSearchQueriesRange:
    def test_accepts_up_to_10_queries(self, caplog):
        """Parser accepts 4-10 visual_search_queries without warning."""
        import logging
        from src.pipeline.brief_processor import BriefProcessor

        provider = _make_mock_provider({
            "full_script": "test",
            "segments": [{
                "segment_text": "test seg",
                "segment_type": "hook",
                "target_duration": 3.0,
                "visual_search_queries": [f"query_{i}" for i in range(8)],
                "visual_style_hint": "h",
            }],
        })
        processor = BriefProcessor(provider=provider)

        caplog.set_level(logging.WARNING)
        result = processor.process(_make_brief())
        assert len(result.segments[0].visual_search_queries) == 8
        # No warning about query count
        query_warnings = [
            rec for rec in caplog.records
            if "visual_search_queries" in rec.message
        ]
        assert query_warnings == []


class TestCharacterConsistencyFields:
    def test_creative_brief_defaults_no_character(self):
        brief = _make_brief()
        assert brief.character_id is None
        assert brief.character_consistency is False

    def test_creative_brief_with_character(self):
        from uuid import uuid4
        cid = uuid4()
        brief = _make_brief(character_id=cid, character_consistency=True)
        assert brief.character_id == cid
        assert brief.character_consistency is True

    def test_creative_brief_consistency_without_id_raises(self):
        with pytest.raises(ValueError, match="character_consistency=True requires character_id"):
            _make_brief(character_consistency=True)

    def test_creative_brief_character_id_alone_is_allowed(self):
        from uuid import uuid4
        brief = _make_brief(character_id=uuid4())
        assert brief.character_id is not None
        assert brief.character_consistency is False

    def test_script_segment_default_requires_character_false(self):
        seg = ScriptSegment(
            segment_text="t", segment_type="hook", target_duration=2.0,
            visual_search_queries=["q"], visual_style_hint="",
        )
        assert seg.requires_character is False

    def test_script_segment_requires_character_true(self):
        seg = ScriptSegment(
            segment_text="t", segment_type="hook", target_duration=2.0,
            visual_search_queries=["q"], visual_style_hint="",
            requires_character=True,
        )
        assert seg.requires_character is True

    def test_parse_response_requires_character_true(self):
        response = {
            "full_script": "t",
            "segments": [{
                "segment_text": "t", "segment_type": "hook",
                "target_duration": 30.0,
                "visual_search_queries": ["a", "b"], "visual_style_hint": "h",
                "requires_character": True,
            }],
        }
        provider = _make_mock_provider(response)
        processor = BriefProcessor(provider=provider)
        result = processor.process(_make_brief())
        assert result.segments[0].requires_character is True

    def test_parse_response_requires_character_false(self):
        response = {
            "full_script": "t",
            "segments": [{
                "segment_text": "t", "segment_type": "hook",
                "target_duration": 30.0,
                "visual_search_queries": ["a", "b"], "visual_style_hint": "h",
                "requires_character": False,
            }],
        }
        provider = _make_mock_provider(response)
        processor = BriefProcessor(provider=provider)
        result = processor.process(_make_brief())
        assert result.segments[0].requires_character is False

    def test_parse_response_requires_character_default_false(self):
        response = {
            "full_script": "t",
            "segments": [{
                "segment_text": "t", "segment_type": "hook",
                "target_duration": 30.0,
                "visual_search_queries": ["a", "b"], "visual_style_hint": "h",
                # no requires_character key
            }],
        }
        provider = _make_mock_provider(response)
        processor = BriefProcessor(provider=provider)
        result = processor.process(_make_brief())
        assert result.segments[0].requires_character is False
