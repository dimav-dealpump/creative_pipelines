"""Tests for verbatim mode in BriefProcessor."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    VerbatimDriftError,
)


class TestVerbatimDriftError:
    def test_carries_texts_and_segment_type(self):
        err = VerbatimDriftError(
            user_text="hello world",
            annotated_text="hello [excited] world!",
            segment_type="hook",
        )
        assert err.user_text == "hello world"
        assert err.annotated_text == "hello [excited] world!"
        assert err.segment_type == "hook"
        assert "hook" in str(err)
        assert "hello world" in str(err)
        assert "hello [excited] world!" in str(err)

    def test_is_value_error_subclass(self):
        err = VerbatimDriftError("a", "b", "body")
        assert isinstance(err, ValueError)


class TestCreativeBriefVerbatimValidation:
    def test_default_is_false(self):
        brief = CreativeBrief(hook_text="hi")
        assert brief.verbatim is False

    def test_verbatim_true_with_hook_accepted(self):
        brief = CreativeBrief(verbatim=True, hook_text="hello")
        assert brief.verbatim is True

    def test_verbatim_true_rejects_brief_text(self):
        with pytest.raises(ValueError, match="verbatim mode uses hook_text"):
            CreativeBrief(verbatim=True, brief_text="a blob", hook_text="ignored")

    def test_verbatim_true_rejects_all_empty_segments(self):
        with pytest.raises(ValueError, match="verbatim mode requires at least one of"):
            CreativeBrief(
                verbatim=True,
                hook_text="",
                body_text="",
                cta_text="",
                brief_text=None,
            )

    def test_verbatim_true_rejects_non_v3_tts(self):
        with pytest.raises(ValueError, match="verbatim mode requires tts_model='eleven_v3'"):
            CreativeBrief(
                verbatim=True,
                hook_text="hi",
                tts_model="eleven_multilingual_v2",
            )

    def test_verbatim_false_allows_brief_text(self):
        brief = CreativeBrief(verbatim=False, brief_text="a blob")
        assert brief.verbatim is False
        assert brief.brief_text == "a blob"

    def test_verbatim_false_allows_non_v3_tts(self):
        brief = CreativeBrief(
            verbatim=False,
            hook_text="hi",
            tts_model="eleven_multilingual_v2",
        )
        assert brief.tts_model == "eleven_multilingual_v2"

    def test_verbatim_true_with_body_only_accepted(self):
        brief = CreativeBrief(verbatim=True, body_text="body text")
        assert brief.verbatim is True
        assert brief.body_text == "body text"

    def test_verbatim_true_with_cta_only_accepted(self):
        brief = CreativeBrief(verbatim=True, cta_text="cta text")
        assert brief.verbatim is True
        assert brief.cta_text == "cta text"

    def test_verbatim_true_rejects_user_text_with_square_brackets(self):
        """User-supplied [brackets] would be stripped by drift normalizer
        and allow silent LLM modification inside. Reject at construction."""
        with pytest.raises(ValueError, match="square brackets"):
            CreativeBrief(verbatim=True, hook_text="Shop [SKU-123] now")
        with pytest.raises(ValueError, match="square brackets"):
            CreativeBrief(verbatim=True, body_text="Text with ] stray bracket")
        with pytest.raises(ValueError, match="square brackets"):
            CreativeBrief(verbatim=True, cta_text="Act [now]")

    def test_verbatim_true_allows_parentheses_in_user_text(self):
        """Parentheses are spoken words — allowed."""
        brief = CreativeBrief(verbatim=True, hook_text="Shop (limited time) now")
        assert brief.verbatim is True


class TestVerifyVerbatim:
    def setup_method(self):
        provider = MagicMock()
        provider.call.return_value = ({}, 0.0)
        self.processor = BriefProcessor(provider=provider)

    def test_accepts_identical_text(self):
        self.processor._verify_verbatim("Hello world", "Hello world", "hook")

    def test_accepts_tag_insertion(self):
        self.processor._verify_verbatim(
            "Hello world",
            "[excited] Hello world [laughs]",
            "hook",
        )

    def test_accepts_mid_sentence_tag(self):
        self.processor._verify_verbatim(
            "Hello beautiful world",
            "Hello [warmly] beautiful world",
            "body",
        )

    def test_accepts_whitespace_normalization(self):
        # LLM collapsed double space into single
        self.processor._verify_verbatim(
            "Hello  world",
            "Hello world",
            "hook",
        )

    def test_accepts_case_normalization(self):
        # Comparison is case-insensitive; tags never change casing of words.
        self.processor._verify_verbatim(
            "Hello World",
            "hello world",
            "hook",
        )

    def test_rejects_word_swap(self):
        with pytest.raises(VerbatimDriftError) as exc:
            self.processor._verify_verbatim(
                "Shop now",
                "Buy now",
                "cta",
            )
        assert exc.value.segment_type == "cta"

    def test_rejects_added_word(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "I love this",
                "I really love this",
                "body",
            )

    def test_rejects_removed_word(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "I love the color",
                "I love color",
                "body",
            )

    def test_rejects_punctuation_change(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "Really?",
                "Really.",
                "hook",
            )

    def test_ignores_only_bracketed_tags(self):
        # Parentheticals must NOT be stripped — if the user wrote
        # "(limited time)", the LLM leaving it in is fine; stripping it
        # would count as a removed word.
        self.processor._verify_verbatim(
            "Shop (limited time) now",
            "Shop [excited] (limited time) now",
            "cta",
        )

    def test_rejects_parenthetical_stripped(self):
        with pytest.raises(VerbatimDriftError):
            self.processor._verify_verbatim(
                "Shop (limited time) now",
                "Shop [excited] now",
                "cta",
            )


class TestVerbatimWpmConstant:
    def test_verbatim_wpm_is_2_5(self):
        from src.pipeline.brief_processor import VERBATIM_WPM
        assert VERBATIM_WPM == 2.5


class TestVerbatimPromptFile:
    def test_prompt_file_exists(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        assert prompt_path.exists(), f"missing verbatim prompt at {prompt_path}"

    def test_prompt_has_voice_style_placeholder(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        assert "{voice_style_guidance}" in prompt_path.read_text(encoding="utf-8")

    def test_prompt_instructs_no_word_changes(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        text = prompt_path.read_text(encoding="utf-8").lower()
        assert "do not change" in text or "never change" in text
        assert "verbatim" in text

    def test_prompt_documents_output_schema(self):
        from pathlib import Path
        from src.pipeline import brief_processor as bp_module
        prompt_path = Path(bp_module.__file__).resolve().parent.parent.parent / "prompts" / "brief_processor_verbatim.md"
        text = prompt_path.read_text(encoding="utf-8")
        assert "segment_text" in text
        assert "visual_search_queries" in text
        assert "segment_type" in text


class TestBriefProcessorLoadsVerbatimPrompt:
    def test_init_loads_verbatim_prompt(self):
        provider = MagicMock()
        processor = BriefProcessor(provider=provider)
        assert processor._system_prompt_verbatim is not None
        assert "{voice_style_guidance}" in processor._system_prompt_verbatim
        assert "verbatim" in processor._system_prompt_verbatim.lower()


def _mock_provider(response_dict, cost=0.0):
    provider = MagicMock()
    provider.call.return_value = (response_dict, cost)
    return provider


class TestProcessVerbatim:
    def test_three_segments_from_three_fields(self):
        response = {
            "segments": [
                {
                    "segment_text": "[excited] Hey there",
                    "segment_type": "hook",
                    "visual_search_queries": ["woman smiling", "phone closeup"],
                    "visual_style_hint": "bright natural",
                    "requires_character": True,
                },
                {
                    "segment_text": "This is the body text",
                    "segment_type": "body",
                    "visual_search_queries": ["app screen", "scrolling hands"],
                    "visual_style_hint": "clean UI",
                    "requires_character": False,
                },
                {
                    "segment_text": "Download now",
                    "segment_type": "cta",
                    "visual_search_queries": ["app icon", "download button"],
                    "visual_style_hint": "minimal",
                    "requires_character": False,
                },
            ]
        }
        provider = _mock_provider(response, cost=0.001)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(
            verbatim=True,
            hook_text="Hey there",
            body_text="This is the body text",
            cta_text="Download now",
        )
        processed = processor._process_verbatim(brief)
        assert len(processed.segments) == 3
        assert processed.segments[0].segment_type == "hook"
        assert processed.segments[0].segment_text == "[excited] Hey there"
        assert processed.segments[1].segment_type == "body"
        assert processed.segments[2].segment_type == "cta"
        assert processed.processing_cost == 0.001

    def test_full_script_is_space_joined_segment_texts(self):
        response = {
            "segments": [
                {
                    "segment_text": "[excited] Hey there",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
                {
                    "segment_text": "[calm] Download now",
                    "segment_type": "cta",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hey there", cta_text="Download now")
        processed = processor._process_verbatim(brief)
        assert processed.full_script == "[excited] Hey there [calm] Download now"

    def test_skips_empty_fields(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hey there",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
                {
                    "segment_text": "Download now",
                    "segment_type": "cta",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hey there", body_text="", cta_text="Download now")
        processed = processor._process_verbatim(brief)
        assert len(processed.segments) == 2
        assert [s.segment_type for s in processed.segments] == ["hook", "cta"]

    def test_target_duration_from_word_count(self):
        # 10 words at WPM=2.5 -> 4.0 seconds
        response = {
            "segments": [
                {
                    "segment_text": "one two three four five six seven eight nine ten",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(
            verbatim=True,
            hook_text="one two three four five six seven eight nine ten",
        )
        processed = processor._process_verbatim(brief)
        assert processed.segments[0].target_duration == pytest.approx(4.0)

    def test_target_duration_ignores_tags_when_counting_words(self):
        # User text: 5 words -> 2.0 sec. LLM added tags should not add to count.
        response = {
            "segments": [
                {
                    "segment_text": "[excited] one two three four five [laughs]",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(
            verbatim=True,
            hook_text="one two three four five",
        )
        processed = processor._process_verbatim(brief)
        assert processed.segments[0].target_duration == pytest.approx(2.0)

    def test_drift_raises_verbatim_drift_error(self):
        response = {
            "segments": [
                {
                    "segment_text": "Welcome home",  # user said "Hey there"
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hey there")
        with pytest.raises(VerbatimDriftError) as exc:
            processor._process_verbatim(brief)
        assert exc.value.segment_type == "hook"
        assert exc.value.user_text == "Hey there"
        assert exc.value.annotated_text == "Welcome home"

    def test_sends_verbatim_prompt_not_v3(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=True, hook_text="Hi")
        processor._process_verbatim(brief)
        system_prompt_sent = provider.call.call_args[0][0]
        assert "annotating" in system_prompt_sent.lower() or "annotate" in system_prompt_sent.lower()
        assert "scriptwriter" not in system_prompt_sent.lower()

    def test_user_message_labels_all_fields_even_when_empty(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=True, hook_text="Hi", body_text="", cta_text="")
        processor._process_verbatim(brief)
        user_prompt_sent = provider.call.call_args[0][1]
        assert "Hook: Hi" in user_prompt_sent
        # Empty fields still labeled for stable segment order
        assert "Body:" in user_prompt_sent
        assert "CTA:" in user_prompt_sent

    def test_style_config_preserved(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(
            verbatim=True,
            hook_text="Hi",
            style_consistency=0.7,
            style_anchor_mode="reference_clip",
            tags=["fashion", "beauty"],
        )
        processed = processor._process_verbatim(brief)
        assert processed.style_config.consistency == 0.7
        assert processed.style_config.anchor_mode == "reference_clip"
        assert processed.style_config.tags == ["fashion", "beauty"]

    def test_platform_specs_preserved(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hi", platform="tiktok")
        processed = processor._process_verbatim(brief)
        assert processed.platform_specs.width == 1080
        # TikTok preset uses safe_zone_pct=0.85
        assert processed.platform_specs.safe_zone_pct == 0.85

    def test_missing_segments_key_raises(self):
        provider = _mock_provider({"something_else": []})
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=True, hook_text="Hi")
        with pytest.raises(ValueError, match="missing 'segments' field"):
            processor._process_verbatim(brief)

    def test_missing_expected_segment_raises(self):
        # User provided hook + cta; LLM returns only hook
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hi", cta_text="Act now")
        with pytest.raises(ValueError, match="missing segment_type='cta'"):
            processor._process_verbatim(brief)

    def test_empty_visual_search_queries_raises(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": [],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        processor = BriefProcessor(provider=_mock_provider(response))
        brief = CreativeBrief(verbatim=True, hook_text="Hi")
        with pytest.raises(ValueError, match="empty visual_search_queries"):
            processor._process_verbatim(brief)

    def test_missing_prompt_raises_file_not_found(self):
        provider = _mock_provider({})
        processor = BriefProcessor(provider=provider)
        processor._system_prompt_verbatim = None  # simulate missing prompt
        brief = CreativeBrief(verbatim=True, hook_text="Hi")
        with pytest.raises(FileNotFoundError, match="Verbatim prompt not found"):
            processor._process_verbatim(brief)


class TestProcessRouting:
    def test_verbatim_flag_routes_to_verbatim_branch(self):
        response = {
            "segments": [
                {
                    "segment_text": "Hi",
                    "segment_type": "hook",
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                }
            ]
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=True, hook_text="Hi")
        processor.process(brief)
        system_prompt = provider.call.call_args[0][0]
        assert "annotating" in system_prompt.lower() or "annotate" in system_prompt.lower()

    def test_non_verbatim_still_uses_v3_prompt(self):
        # Regression guard — existing behavior untouched.
        response = {
            "full_script": "[excited] Hi there! Download now.",
            "segments": [
                {
                    "segment_text": "[excited] Hi there!",
                    "segment_type": "hook",
                    "target_duration": 2.0,
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
                {
                    "segment_text": "Download now.",
                    "segment_type": "cta",
                    "target_duration": 2.0,
                    "visual_search_queries": ["a", "b"],
                    "visual_style_hint": "x",
                    "requires_character": False,
                },
            ],
        }
        provider = _mock_provider(response)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(verbatim=False, brief_text="some brief")
        processor.process(brief)
        system_prompt = provider.call.call_args[0][0]
        # V3 prompt opens with scriptwriter persona
        assert "scriptwriter" in system_prompt.lower()


class TestVerbatimEndToEnd:
    def test_public_api_verbatim_full_path(self):
        """From CreativeBrief(verbatim=True) through BriefProcessor.process()
        to a ProcessedBrief — no internal method calls, pure public API."""
        response = {
            "segments": [
                {
                    "segment_text": "[excited] Hey there friend",
                    "segment_type": "hook",
                    "visual_search_queries": ["woman smiling", "phone closeup"],
                    "visual_style_hint": "bright natural",
                    "requires_character": True,
                },
                {
                    "segment_text": "Download the app today [laughs]",
                    "segment_type": "cta",
                    "visual_search_queries": ["app icon", "download button"],
                    "visual_style_hint": "clean UI",
                    "requires_character": False,
                },
            ]
        }
        provider = _mock_provider(response, cost=0.0007)
        processor = BriefProcessor(provider=provider)
        brief = CreativeBrief(
            verbatim=True,
            hook_text="Hey there friend",
            cta_text="Download the app today",
            creative_direction="warm UGC feel",
            platform="meta",
            tts_model="eleven_v3",
        )

        processed = processor.process(brief)

        assert processed.processing_cost == 0.0007
        assert len(processed.segments) == 2
        assert processed.segments[0].segment_type == "hook"
        assert processed.segments[0].segment_text == "[excited] Hey there friend"
        assert processed.segments[1].segment_type == "cta"
        assert "Download" in processed.segments[1].segment_text
        assert processed.full_script == (
            "[excited] Hey there friend Download the app today [laughs]"
        )
        # Every segment has required fields populated
        for s in processed.segments:
            assert s.target_duration > 0
            assert 2 <= len(s.visual_search_queries) <= 10
            assert s.visual_style_hint
