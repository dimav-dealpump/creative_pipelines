"""Unit tests for src/smm/extraction. Real LLM calls gated by RUN_EXTERNAL=1."""
from __future__ import annotations

import json
from pathlib import Path

from smm.brief import Half, Outro, Segment
from smm.heygen.srt import parse_srt
from smm.pantone import load_palette

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"
EXTRACTION_FIX = FIXTURE_DIR / "extraction"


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


class FakeLLMClient:
    """Returns canned responses in order. Tracks calls for assertions."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self.responses:
            raise AssertionError("FakeLLMClient ran out of canned responses")
        return self.responses.pop(0)


def _load_canned(name: str) -> str:
    return (EXTRACTION_FIX / name).read_text()


def test_extract_happy_path():
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([_load_canned("canned_response_happy.json")])
    result = extract("dummy script", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert result.segments[0].base == "red"
    assert result.segments[0].halves[0].contrast == "black"
    assert result.segments[0].halves[0].adj == "bold"
    assert result.outro is not None
    assert result.outro.cue_range == [7, 8]
    assert result.outro.text == "FIND YOUR STYLE"
    assert len(llm.calls) == 1


def test_extract_invalid_json_retries_once():
    """First response is broken JSON; second is valid. Should succeed and call twice."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([
        "this is not json at all",
        _load_canned("canned_response_happy.json"),
    ])
    result = extract("dummy script", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert len(llm.calls) == 2
    # The retry must use a stricter system prompt
    first_system, _ = llm.calls[0]
    second_system, _ = llm.calls[1]
    assert second_system != first_system
    assert "valid JSON" in second_system or "MUST" in second_system


def test_extract_invalid_json_fails_after_retry():
    """Both attempts fail to parse → ExtractionError."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient(["not json", "still not json"])
    import pytest as _pytest
    with _pytest.raises(ExtractionError, match="JSON"):
        extract("dummy script", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 2


def test_extract_no_segments_raises_no_color_content():
    from smm.extraction import NoColorContentError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient(['{"segments": []}'])
    import pytest as _pytest
    with _pytest.raises(NoColorContentError):
        extract("script with no colors", cues, load_palette(), llm=llm)


def test_extract_outro_missing_cue_range_raises_extraction_error():
    """Regression: bare KeyError must not escape extract()."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad_payload = json.dumps({
        "segments": [
            {"cue_range": [1, 1], "base": "red",
             "halves": [
                 {"contrast": "black", "adj": "bold"},
                 {"contrast": "cream", "adj": "elegant"},
             ]},
        ],
        "outro": {"text": "FIND YOUR STYLE", "cta_subtitle": "OK"},  # cue_range missing
    })
    llm = FakeLLMClient([bad_payload])
    import pytest as _pytest
    with _pytest.raises(ExtractionError, match="outro"):
        extract("scr", cues, load_palette(), llm=llm)
