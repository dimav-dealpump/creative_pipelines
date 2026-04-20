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
