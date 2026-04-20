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
