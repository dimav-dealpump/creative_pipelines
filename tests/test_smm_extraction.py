"""Unit tests for src/smm/extraction. Real LLM calls gated by RUN_EXTERNAL=1."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from smm.brief import Half, Outro, Segment
from smm.heygen.srt import parse_srt
from smm.pantone import load_palette

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"
EXTRACTION_FIX = FIXTURE_DIR / "extraction"


@pytest.fixture(autouse=True)
def _disable_validation_retry_by_default(monkeypatch):
    """Most tests assert single-attempt behavior. Retry tests opt back in by
    overriding SMM_EXTRACT_MAX_RETRIES on their own monkeypatch."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "0")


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
    # The retry must end with the explicit retry suffix
    from smm.extraction.extractor import _RETRY_SYSTEM_SUFFIX
    first_system, _ = llm.calls[0]
    second_system, _ = llm.calls[1]
    assert second_system != first_system
    assert second_system.endswith(_RETRY_SYSTEM_SUFFIX), \
        "retry call did not append _RETRY_SYSTEM_SUFFIX to the system prompt"


def test_extract_invalid_json_fails_after_retry():
    """Both attempts fail to parse → ExtractionError."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient(["not json", "still not json"])
    with pytest.raises(ExtractionError, match="JSON"):
        extract("dummy script", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 2


def test_extract_no_segments_raises_no_color_content():
    from smm.extraction import NoColorContentError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient(['{"segments": []}'])
    with pytest.raises(NoColorContentError):
        extract("script with no colors", cues, load_palette(), llm=llm)


def test_extract_outro_missing_cue_range_raises_extraction_error():
    """Regression: bare KeyError must not escape extract().

    Note: Added beyond Task 3 plan scope after KeyError observed during dev;
    outro defensive parsing is formally Task 5.
    """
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
    with pytest.raises(ExtractionError, match="outro"):
        extract("scr", cues, load_palette(), llm=llm)


def _canned_with(segments: list, outro: dict | None = None) -> str:
    obj: dict = {"segments": segments}
    if outro is not None:
        obj["outro"] = outro
    return json.dumps(obj)


def test_extract_unknown_color_in_base_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [1, 1],
            "base": "zznotacolor",
            "halves": [
                {"contrast": "black", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="zznotacolor"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_unknown_color_in_contrast_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [1, 1],
            "base": "red",
            "halves": [
                {"contrast": "zznotacolor", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="zznotacolor"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_accepts_multi_cue_segment():
    """Multi-cue segments are valid (2026-05-12): a compound statement
    spanning several SRT cues emits ONE segment with two halves spanning
    cue_range=[start, end]. Replaced the v1 single-cue test."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    # Need full coverage of 8 cues: segment [1,4] with 2 halves + segment [5,8]
    payload = _canned_with([
        {
            "cue_range": [1, 4],
            "base": "red",
            "halves": [
                {"contrast": "black", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        },
        {
            "cue_range": [5, 8],
            "base": "blue",
            "halves": [
                {"contrast": "white", "adj": "crisp"},
                {"contrast": "navy", "adj": "deep"},
            ],
        },
    ])
    llm = FakeLLMClient([payload])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 2
    assert result.segments[0].cue_range == [1, 4]
    assert len(result.segments[0].halves) == 2


def test_extract_rejects_inverted_cue_range():
    """cue_range [end, start] (inverted) is always invalid regardless of span."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [3, 1],
            "base": "red",
            "halves": [{"contrast": "black", "adj": "bold"}],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="inverted"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_cue_range_out_of_bounds_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {
            "cue_range": [99, 99],
            "base": "red",
            "halves": [
                {"contrast": "black", "adj": "bold"},
                {"contrast": "cream", "adj": "elegant"},
            ],
        }
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="bounds|out of"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_overlapping_cue_ranges_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
        {"cue_range": [1, 1], "base": "blue",
         "halves": [{"contrast": "white", "adj": "x"}, {"contrast": "brown", "adj": "y"}]},
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="overlap"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_gap_in_cue_ranges_raises():
    """Segments cover [1,1] and [3,3] but not [2,2] and no outro covers it → error."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
        {"cue_range": [3, 3], "base": "blue",
         "halves": [{"contrast": "white", "adj": "x"}, {"contrast": "brown", "adj": "y"}]},
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="gap|coverage|uncovered"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_first_segment_must_start_at_cue_one():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [2, 2], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]},
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="cue 1|start|coverage"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_segments_running_to_end_no_outro_ok():
    """Segments cover all 8 cues, no outro → valid."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 9)
    ]
    llm = FakeLLMClient([_canned_with(segments)])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 8
    assert result.outro is None


def test_extract_accepts_single_half_segment():
    """Single-half segments (one contrast per cue) are valid post-FB6 follow-up."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    payload = _canned_with(
        [
            {"cue_range": [1, 1], "base": "red",
             "halves": [{"contrast": "black", "adj": "bold"}]},
        ],
        outro={"cue_range": [2, 8], "text": "X", "cta_subtitle": "Y"},
    )
    llm = FakeLLMClient([payload])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments[0].halves) == 1
    assert result.segments[0].halves[0].contrast == "black"


def test_extract_rejects_empty_halves():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with(
        [{"cue_range": [1, 1], "base": "red", "halves": []}],
        outro={"cue_range": [2, 8], "text": "X", "cta_subtitle": "Y"},
    )
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="halves"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_rejects_three_halves():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with(
        [{"cue_range": [1, 1], "base": "red",
          "halves": [{"contrast": "black", "adj": "x"}] * 3}],
        outro={"cue_range": [2, 8], "text": "X", "cta_subtitle": "Y"},
    )
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="halves"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_strips_json_code_fence_with_language_tag():
    """LLM responses wrapped in ```json ... ``` must parse without retry."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    body = _load_canned("canned_response_happy.json")
    fenced = "```json\n" + body + "\n```"
    llm = FakeLLMClient([fenced])
    result = extract("dummy script", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert len(llm.calls) == 1


def test_extract_strips_bare_code_fence():
    """LLM responses wrapped in bare ``` ... ``` (no language tag) must parse without retry."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    body = _load_canned("canned_response_happy.json")
    fenced = "```\n" + body + "\n```"
    llm = FakeLLMClient([fenced])
    result = extract("dummy script", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert len(llm.calls) == 1


def test_extract_with_surrounding_whitespace():
    """Fences plus extra leading/trailing whitespace must still parse without retry."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    body = _load_canned("canned_response_happy.json")
    fenced = "   \n\n```json\n" + body + "\n```\n  \n"
    llm = FakeLLMClient([fenced])
    result = extract("dummy script", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert len(llm.calls) == 1


def test_extract_outro_text_defaults_when_missing():
    """LLM omits `text` → extractor injects FIND YOUR STYLE."""
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "cta_subtitle": "DO IT"}  # no text
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert result.outro is not None
    assert result.outro.text == "FIND YOUR STYLE"
    assert result.outro.cta_subtitle == "DO IT"


def test_extract_outro_subtitle_defaults_when_missing():
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "GO!"}  # no cta_subtitle
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert result.outro is not None
    assert result.outro.text == "GO!"
    assert result.outro.cta_subtitle == 'COMMENT "QUIZ" TO BIO'


def test_extract_outro_text_too_long_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "X" * 41,
                 "cta_subtitle": "OK"}
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    with pytest.raises(ExtractionError, match="too long"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_outro_subtitle_too_long_raises():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "OK",
                 "cta_subtitle": "x" * 61}
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    with pytest.raises(ExtractionError, match="cta_subtitle"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_outro_misplaced_raises():
    """Outro cue_range that doesn't immediately follow last segment is invalid."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 5)
    ]
    bad_outro = {"cue_range": [7, 8], "text": "OK", "cta_subtitle": "OK"}  # gap at 5,6
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    with pytest.raises(ExtractionError, match="cover|fully"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_result_passes_brief_validation(tmp_path):
    """Wire ExtractionResult into a Brief and validate it. Smoke test for the orchestrator path."""
    from smm.brief import (
        Brief, CompositorConfig, HeygenConfig, OutroTemplateConfig,
        Source, SourceArtifacts, validate_brief,
    )
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([_load_canned("canned_response_happy.json")])
    result = extract("scr", cues, load_palette(), llm=llm)

    # 2026-05-11 outro template: outro requires clothes + quiz clip paths.
    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"x")

    brief = Brief(
        schema_version=1,
        source=Source(
            script="scr",
            heygen=HeygenConfig(avatar_id="a", voice_id="v"),
            artifacts=SourceArtifacts(
                video_path=str(FIXTURE_DIR / "full_sample.mp4"),
                srt_path=str(FIXTURE_DIR / "full_sample.srt"),
                duration_s=33.802,
            ),
        ),
        segments=result.segments,
        outro=result.outro,
        compositor=CompositorConfig(
            outro_template=OutroTemplateConfig(
                clothes_clip_path=str(clothes),
                quiz_clip_path=str(quiz),
            ),
        ),
    )
    validate_brief(brief, palette=load_palette(), srt_cues=cues)


def test_extract_outro_bool_cue_range_raises():
    """Regression: bool cue_range entries on the outro must be rejected."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    segments = [
        {"cue_range": [i, i], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"}, {"contrast": "cream", "adj": "y"}]}
        for i in range(1, 7)
    ]
    bad_outro = {"cue_range": [True, False], "text": "OK", "cta_subtitle": "OK"}
    llm = FakeLLMClient([_canned_with(segments, outro=bad_outro)])
    with pytest.raises(ExtractionError, match="cue_range entries must be int"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_base_must_be_string():
    """base as list/int/None must be ExtractionError, not TypeError."""
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    for bad_base in [["red"], 1, None, {"red": True}]:
        bad = _canned_with([
            {"cue_range": [1, 1], "base": bad_base,
             "halves": [{"contrast": "black", "adj": "x"},
                        {"contrast": "cream", "adj": "y"}]}
        ])
        llm = FakeLLMClient([bad])
        with pytest.raises(ExtractionError, match="base must be a string"):
            extract("scr", cues, load_palette(), llm=llm)


def test_extract_contrast_must_be_string():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": ["black"], "adj": "x"},
                    {"contrast": "cream", "adj": "y"}]}
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="contrast must be a string"):
        extract("scr", cues, load_palette(), llm=llm)


def test_extract_adj_must_be_string():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    for bad_adj in [None, 1, True, {"x": 1}]:
        bad = _canned_with([
            {"cue_range": [1, 1], "base": "red",
             "halves": [{"contrast": "black", "adj": bad_adj},
                        {"contrast": "cream", "adj": "y"}]}
        ])
        llm = FakeLLMClient([bad])
        with pytest.raises(ExtractionError, match="adj must be a string"):
            extract("scr", cues, load_palette(), llm=llm)


def test_extract_adj_must_be_non_empty():
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "   "},
                    {"contrast": "cream", "adj": "y"}]}
    ])
    llm = FakeLLMClient([bad])
    with pytest.raises(ExtractionError, match="adj must be non-empty"):
        extract("scr", cues, load_palette(), llm=llm)


# ---- Validation-retry loop (Layer 1, spec 2026-05-12-smm-extractor-robustness) ----


def _bad_off_palette_segments() -> str:
    """Single-segment payload with a zznotacolor contrast — fails palette check."""
    return _canned_with([
        {"cue_range": [1, 1], "base": "red",
         "halves": [{"contrast": "zznotacolor", "adj": "x"}]}
    ])


def _bad_inverted_cue_segments() -> str:
    """Inverted cue_range [3, 1] — fails the inversion check."""
    return _canned_with([
        {"cue_range": [3, 1], "base": "red",
         "halves": [{"contrast": "black", "adj": "x"},
                    {"contrast": "cream", "adj": "y"}]}
    ])


def test_extract_validation_retry_off_palette_then_succeeds(monkeypatch):
    """First response uses off-palette color; retry response is valid → 2 LLM calls."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([
        _bad_off_palette_segments(),
        _load_canned("canned_response_happy.json"),
    ])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert len(llm.calls) == 2
    # Retry user prompt must surface the original validation error verbatim
    _, retry_user = llm.calls[1]
    assert "failed validation" in retry_user.lower()
    assert "zznotacolor" in retry_user


def test_extract_validation_retry_inverted_cue_then_succeeds(monkeypatch):
    """First response has inverted cue_range; retry succeeds. Replaces the
    pre-2026-05-12 multi-cue retry test (multi-cue is now legal)."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([
        _bad_inverted_cue_segments(),
        _load_canned("canned_response_happy.json"),
    ])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 6
    assert len(llm.calls) == 2
    _, retry_user = llm.calls[1]
    assert "inverted" in retry_user.lower()


def test_extract_multi_cue_segment_does_not_trigger_retry(monkeypatch):
    """Multi-cue segments are valid first-try — retry must not fire.
    Regression: when single-cue was enforced, the cobalt run fragmented
    natural compound statements into duplicate single-cue segments."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    # Two segments cover all 8 cues with multi-cue spans + 2 halves each.
    payload = _canned_with([
        {"cue_range": [1, 4], "base": "red",
         "halves": [{"contrast": "black", "adj": "bold"},
                    {"contrast": "cream", "adj": "elegant"}]},
        {"cue_range": [5, 8], "base": "blue",
         "halves": [{"contrast": "white", "adj": "crisp"},
                    {"contrast": "navy", "adj": "deep"}]},
    ])
    llm = FakeLLMClient([payload])
    result = extract("scr", cues, load_palette(), llm=llm)
    assert len(result.segments) == 2
    assert len(llm.calls) == 1, "multi-cue must validate first try, no retry"


def test_extract_validation_retry_exhausted_raises_last_error(monkeypatch):
    """All attempts fail validation → raise last ExtractionError after max_retries+1 calls."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _bad_off_palette_segments()
    llm = FakeLLMClient([bad, bad, bad])  # max_retries=2 → up to 3 attempts
    with pytest.raises(ExtractionError, match="zznotacolor"):
        extract("scr", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 3


def test_extract_validation_retry_default_max_is_two(monkeypatch):
    """With SMM_EXTRACT_MAX_RETRIES unset, default is 2 retries (3 attempts)."""
    monkeypatch.delenv("SMM_EXTRACT_MAX_RETRIES", raising=False)
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _bad_off_palette_segments()
    llm = FakeLLMClient([bad, bad, bad])
    with pytest.raises(ExtractionError, match="zznotacolor"):
        extract("scr", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 3


def test_extract_validation_retry_zero_means_no_retry(monkeypatch):
    """SMM_EXTRACT_MAX_RETRIES=0 → single call, raise on first validation failure."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "0")
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([_bad_off_palette_segments()])
    with pytest.raises(ExtractionError, match="zznotacolor"):
        extract("scr", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 1


def test_extract_validation_retry_does_not_fire_on_no_color_content(monkeypatch):
    """NoColorContentError is an operator-meaningful signal — must not retry."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    from smm.extraction import NoColorContentError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient(['{"segments": []}'])
    with pytest.raises(NoColorContentError):
        extract("scr", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 1


def test_extract_validation_retry_does_not_fire_on_happy_path(monkeypatch):
    """Regression: when validation passes the first time, no retry — single LLM call."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([_load_canned("canned_response_happy.json")])
    extract("scr", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 1


def test_extract_validation_retry_preserves_original_input(monkeypatch):
    """Retry user prompt must include the original script + numbered cues."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([
        _bad_off_palette_segments(),
        _load_canned("canned_response_happy.json"),
    ])
    extract("my distinctive script", cues, load_palette(), llm=llm)
    _, retry_user = llm.calls[1]
    assert "my distinctive script" in retry_user
    assert "[1]" in retry_user


def test_extract_validation_retry_logs_attempts(monkeypatch, caplog):
    """Retry attempts log at INFO level with attempt count + error message."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "2")
    caplog.set_level(logging.INFO, logger="smm.extraction.extractor")
    from smm.extraction import extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    llm = FakeLLMClient([
        _bad_off_palette_segments(),
        _load_canned("canned_response_happy.json"),
    ])
    extract("scr", cues, load_palette(), llm=llm)
    messages = [r.getMessage() for r in caplog.records
                if r.name.startswith("smm.extraction")]
    assert any("validation failed" in m.lower() for m in messages), messages


def test_extract_validation_retry_invalid_env_falls_back_to_default(monkeypatch):
    """SMM_EXTRACT_MAX_RETRIES=garbage → fall back to default (2), don't crash."""
    monkeypatch.setenv("SMM_EXTRACT_MAX_RETRIES", "not-an-int")
    from smm.extraction import ExtractionError, extract
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    bad = _bad_off_palette_segments()
    llm = FakeLLMClient([bad, bad, bad])
    with pytest.raises(ExtractionError, match="zznotacolor"):
        extract("scr", cues, load_palette(), llm=llm)
    assert len(llm.calls) == 3
