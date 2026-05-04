"""Unit tests for src/smm/extraction. Real LLM calls gated by RUN_EXTERNAL=1."""
from __future__ import annotations

import pytest

from smm.brief import Half, Outro, Segment


def test_extraction_module_exports_public_api():
    from smm.extraction import (
        ExtractionResult,
        ExtractionError,
        NoColorContentError,
        LLMClient,
        extract,
    )
    assert callable(extract)
    # Protocol class is a class
    assert isinstance(LLMClient, type)


def test_extraction_result_holds_segments_and_optional_outro():
    from smm.extraction import ExtractionResult
    seg = Segment(cue_range=[1, 1], base="red",
                  halves=[Half("black", "bold"), Half("cream", "elegant")])
    result = ExtractionResult(segments=[seg], outro=None)
    assert result.segments == [seg]
    assert result.outro is None


def test_extraction_errors_are_distinct_subclasses():
    from smm.extraction import ExtractionError, NoColorContentError
    assert issubclass(NoColorContentError, ExtractionError)
    assert issubclass(ExtractionError, RuntimeError)
