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
