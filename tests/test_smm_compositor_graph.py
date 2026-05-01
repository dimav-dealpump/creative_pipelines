from pathlib import Path

import pytest

from smm.brief import load_brief
from smm.compositor.ffmpeg_graph import (
    build_filter_complex, brief_to_state_specs,
)
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import StateSpec

FIX = Path(__file__).parent / "fixtures" / "smm"


def test_brief_to_state_specs_two_segments():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    # 2 segments × 2 halves each = 4 states (no outro in fixture)
    assert len(specs) == 4
    assert specs[0].kind == "halfA"
    assert specs[1].kind == "halfB"
    assert specs[0].base == "red"
    assert specs[0].contrast == "black"
    assert specs[1].contrast == "cream"
    # half boundaries at midpoint of cue range
    s0 = specs[0]
    s1 = specs[1]
    assert s0.start_s == cues[0].start_s
    assert s0.end_s == (cues[0].start_s + cues[0].end_s) / 2
    assert s1.start_s == s0.end_s
    assert s1.end_s == cues[0].end_s


def test_brief_to_state_specs_with_outro_appends_outro_state(tmp_path):
    src = (FIX / "sample_brief.yaml").read_text()
    src += "\noutro:\n  cue_range: [3, 3]\n  text: hi\n  cta_subtitle: bye\n"
    p = tmp_path / "with_outro.yaml"
    p.write_text(src)
    brief = load_brief(p)
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    assert specs[-1].kind == "outro"
    assert specs[-1].base is None


def test_build_filter_complex_snapshot():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, transition_s=0.4, blur_sigma=24, fps=25)
    expected = (FIX / "expected_filter_complex.txt").read_text().strip()
    assert out.strip() == expected, (
        "filter_complex changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex.txt with the new value."
    )


def test_build_filter_complex_includes_bg_and_speaker():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, transition_s=0.4, blur_sigma=24, fps=25)
    assert "[0:v]gblur=sigma=24" in out
    assert "[1:v]overlay=format=auto[withSpk]" in out


def test_build_filter_complex_state_count_matches():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, transition_s=0.4, blur_sigma=24, fps=25)
    n = len(specs)
    # one back-overlay setpts node per state, one front-overlay setpts node per state
    assert out.count(",setpts=PTS+") == 2 * n


def test_build_filter_complex_empty_state_specs_raises():
    with pytest.raises(ValueError, match="empty"):
        build_filter_complex([], transition_s=0.4, blur_sigma=24, fps=25)
