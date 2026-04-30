from pathlib import Path

import pytest

from smm.brief import (
    Brief, Segment, Half, Source, HeygenConfig, SourceArtifacts,
    CompositorConfig, ModelRowConfig, TransitionsConfig, SfxConfig,
    Outro, BriefValidationError, load_brief, save_brief, validate_brief,
)
from smm.pantone import load_palette
from smm.heygen.srt import parse_srt

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"


def test_load_brief_returns_brief():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    assert isinstance(b, Brief)
    assert b.schema_version == 1
    assert len(b.segments) == 2
    assert b.segments[0].base == "red"
    assert b.segments[0].halves[0].contrast == "black"
    assert b.segments[0].halves[0].adj == "bold"


def test_brief_dataclasses_strict():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    assert isinstance(b.source, Source)
    assert isinstance(b.source.heygen, HeygenConfig)
    assert isinstance(b.source.artifacts, SourceArtifacts)
    assert isinstance(b.segments[0], Segment)
    assert isinstance(b.segments[0].halves[0], Half)
    assert isinstance(b.compositor, CompositorConfig)


def test_save_and_reload_roundtrip(tmp_path):
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    out = tmp_path / "round.yaml"
    save_brief(b, out)
    b2 = load_brief(out)
    assert b == b2


def test_validate_brief_happy_path():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    validate_brief(b, palette=palette, srt_cues=cues)  # no raise


def test_validate_brief_unknown_base_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].base = "chartreuse"
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "chartreuse" in str(exc.value)


def test_validate_brief_unknown_contrast_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].halves[0].contrast = "chartreuse"
    with pytest.raises(BriefValidationError):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_cue_range_out_of_bounds_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].cue_range = [1, 999]
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "999" in str(exc.value) or "out" in str(exc.value).lower()


def test_validate_brief_overlapping_segments_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[1].cue_range = [1, 2]   # overlaps segment 0
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "overlap" in str(exc.value).lower()


def test_validate_brief_halves_length_must_be_two_in_v1():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].halves = [b.segments[0].halves[0]]  # only one half
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "halves" in str(exc.value).lower()


def test_brief_with_outro_loads():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    # default fixture has no outro
    assert b.outro is None


def test_validate_brief_unsupported_schema_version_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.schema_version = 2
    with pytest.raises(BriefValidationError, match="schema_version"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_empty_segments_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments = []
    with pytest.raises(BriefValidationError, match="no segments"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_outro_overlaps_last_segment_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.outro = Outro(cue_range=[2, 3], text="thanks")  # overlaps seg 1 (cue range 2..2)
    with pytest.raises(BriefValidationError, match="outro"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
