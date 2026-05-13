"""The committed reel_format_2_speaker_template.srt is a load-bearing
contract: the format-2 timeline is keyed off these exact cue boundaries.
Whisper-built (small.en model), hand-verified."""
from smm.heygen.srt import parse_srt
from smm.paths import REEL2_TEMPLATE_SRT


def test_template_srt_exists_on_disk():
    assert REEL2_TEMPLATE_SRT.is_file()


def test_template_srt_has_exactly_seven_cues():
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    assert len(cues) == 7
    assert [c.index for c in cues] == [1, 2, 3, 4, 5, 6, 7]


def test_cue_2_contains_celebrity_name_and_matches_spec_window():
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    cue2 = next(c for c in cues if c.index == 2)
    assert "Eva Longoria" in cue2.text
    # Spec window: 3.62 – 6.36. Tolerance 50ms (whisper boundaries are not exact).
    assert abs(cue2.start_s - 3.62) < 0.05, f"cue2.start={cue2.start_s}"
    assert abs(cue2.end_s - 6.36) < 0.05, f"cue2.end={cue2.end_s}"


def test_cues_other_than_2_are_celebrity_agnostic():
    """Cues 1, 3-7 must not contain any name string we would need to update
    per celebrity. Guards against accidental name leakage in a re-record."""
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    for c in cues:
        if c.index == 2:
            continue
        assert "Eva Longoria" not in c.text, (
            f"cue {c.index} contains the celebrity name: {c.text!r}"
        )


def test_cue_3_starts_after_cue_2_with_pause():
    """The splice budget [3.62, 7.08) depends on the 0.72s pause between
    cue 2's end and cue 3's start. Guard the budget."""
    cues = parse_srt(REEL2_TEMPLATE_SRT)
    cue2 = next(c for c in cues if c.index == 2)
    cue3 = next(c for c in cues if c.index == 3)
    pause = cue3.start_s - cue2.end_s
    assert pause >= 0.7, f"cue 2→3 pause too small for splice budget: {pause}s"
