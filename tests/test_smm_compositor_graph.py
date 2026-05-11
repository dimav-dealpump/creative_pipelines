from pathlib import Path

import pytest

from smm.brief import load_brief
from smm.compositor.ffmpeg_graph import (
    FilterInputs, build_compose_argv, build_filter_complex, brief_to_state_specs,
)
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import StateSpec

FIX = Path(__file__).parent / "fixtures" / "smm"


class _FakeSubprocess:
    """Captures subprocess.run calls without actually invoking ffmpeg."""
    def __init__(self):
        self.calls = []
    def run(self, cmd, check):
        self.calls.append(cmd)
        class _R:
            returncode = 0
        return _R()


def _default_inputs(state_specs: list) -> FilterInputs:
    """Mirror the index assignment build_compose_argv produces."""
    next_idx = 2

    def _alloc(skip_for_outro: bool) -> tuple[int, ...]:
        nonlocal next_idx
        idxs = []
        for st in state_specs:
            if (skip_for_outro and st.kind == "outro") or \
               (not skip_for_outro and st.kind != "outro"):
                idxs.append(-1)
            else:
                idxs.append(next_idx)
                next_idx += 1
        return tuple(idxs)

    lc = _alloc(skip_for_outro=True)
    rc = _alloc(skip_for_outro=True)
    cap = _alloc(skip_for_outro=True)
    mr = _alloc(skip_for_outro=True)
    cta = _alloc(skip_for_outro=False)
    return FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=lc, right_card_idxs=rc, caption_idxs=cap,
        models_row_idxs=mr, cta_idxs=cta,
    )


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


def test_brief_to_state_specs_single_half_segment_emits_one_state(tmp_path):
    """A segment with halves length 1 emits ONE state (kind=halfA) spanning
    the full cue range — no midpoint split."""
    brief = load_brief(FIX / "sample_brief.yaml")
    # collapse first segment to one half
    brief.segments[0].halves = [brief.segments[0].halves[0]]
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    # seg0=1 state + seg1=2 states = 3 (no outro in fixture)
    assert len(specs) == 3
    assert specs[0].kind == "halfA"
    # Span equals the full cue range (no midpoint split)
    assert specs[0].start_s == cues[0].start_s
    assert specs[0].end_s == cues[0].end_s
    # second segment still split into halfA/halfB
    assert specs[1].kind == "halfA"
    assert specs[2].kind == "halfB"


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
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    expected = (FIX / "expected_filter_complex.txt").read_text().strip()
    assert out.strip() == expected, (
        "filter_complex changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex.txt with the new value."
    )


def test_build_filter_complex_includes_bg_and_speaker():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    assert "[0:v]gblur=sigma=24" in out
    assert "[1:v]overlay=format=auto[withSpk]" in out


def test_build_filter_complex_state_count_matches():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    n = len(specs)
    n_non_outro = sum(1 for s in specs if s.kind != "outro")
    n_outro = sum(1 for s in specs if s.kind == "outro")
    expected_prep_count = 4 * n_non_outro + n_outro
    assert out.count(",setpts=PTS+") == expected_prep_count


def test_build_filter_complex_empty_state_specs_raises():
    with pytest.raises(ValueError, match="empty"):
        build_filter_complex(
            [], FilterInputs(
                bg_idx=0, speaker_idx=1,
                left_card_idxs=(), right_card_idxs=(), caption_idxs=(),
                models_row_idxs=(), cta_idxs=(),
            ),
            transition_s=0.4, blur_sigma=24, fps=25,
        )


def test_build_compose_argv_snapshot():
    """Verify ffmpeg argv structure (excluding the filter_complex string,
    which is snapshot-tested elsewhere)."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    lc = [Path(f"/tmp/lc_{i}.png") for i in range(n)]
    rc = [Path(f"/tmp/rc_{i}.png") for i in range(n)]
    cap = [Path(f"/tmp/cap_{i}.png") for i in range(n)]
    mr = [Path(f"/tmp/mr_{i}.png") for i in range(n)]
    cta = [Path(f"/tmp/cta_{i}.png") for i in range(n)]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc,
        right_card_overlays=rc,
        caption_overlays=cap,
        models_row_overlays=mr,
        cta_overlays=cta,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # Drop the filter_complex string (already snapshot-tested) — compare the rest line by line:
    fc_idx = cmd.index("-filter_complex")
    argv_without_fc = cmd[:fc_idx] + cmd[fc_idx + 2:]
    expected = (FIX / "expected_compose_argv.txt").read_text().strip()
    assert "\n".join(argv_without_fc) == expected
    # Also assert the default index assignment:
    assert inputs.bg_idx == 0
    assert inputs.speaker_idx == 1
    # 4 non-outro states → lc/rc/cap/mr each get 4 real idxs (no outro)
    assert inputs.left_card_idxs == (2, 3, 4, 5)
    assert inputs.right_card_idxs == (6, 7, 8, 9)
    assert inputs.caption_idxs == (10, 11, 12, 13)
    assert inputs.models_row_idxs == (14, 15, 16, 17)
    assert inputs.cta_idxs == (-1, -1, -1, -1)  # no outro states


def test_build_compose_argv_overlay_count_mismatch_raises():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    with pytest.raises(ValueError, match="overlay count mismatch"):
        build_compose_argv(
            brief=brief, state_specs=specs,
            matted_speaker=Path("/tmp/m.mov"),
            left_card_overlays=[Path("/tmp/lc_0.png")],  # too few
            right_card_overlays=[Path(f"/tmp/rc_{i}.png") for i in range(n)],
            caption_overlays=[Path(f"/tmp/cap_{i}.png") for i in range(n)],
            models_row_overlays=[Path(f"/tmp/mr_{i}.png") for i in range(n)],
            cta_overlays=[Path(f"/tmp/cta_{i}.png") for i in range(n)],
            out=Path("/tmp/o.mp4"),
            transition_s=0.4, blur_sigma=24, fps=25,
        )


def test_build_filter_complex_index_map_mismatch_raises():
    """The internal validation in build_filter_complex protects direct callers
    that construct FilterInputs by hand (not via build_compose_argv)."""
    specs = brief_to_state_specs(
        load_brief(FIX / "sample_brief.yaml"),
        parse_srt(FIX / "full_sample.srt"),
    )
    n = len(specs)
    # Mismatched: too many left_card_idxs
    bad_inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=tuple(range(2, 2 + n + 1)),   # one too many
        right_card_idxs=tuple(range(2 + n + 1, 2 + 2 * n + 1)),
        caption_idxs=tuple(range(2 + 2 * n + 1, 2 + 3 * n + 1)),
        models_row_idxs=tuple(range(2 + 3 * n + 1, 2 + 4 * n + 1)),
        cta_idxs=tuple(range(2 + 4 * n + 1, 2 + 5 * n + 1)),
    )
    with pytest.raises(ValueError, match="input-index map mismatch"):
        build_filter_complex(specs, bad_inputs)


def test_filter_inputs_rejects_negative_layer_index():
    with pytest.raises(ValueError, match="must be -1"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(-2,), right_card_idxs=(2,),
            caption_idxs=(3,), models_row_idxs=(4,), cta_idxs=(-1,),
        )


def test_filter_inputs_rejects_duplicate_indices():
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=0,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
        )


def test_filter_inputs_rejects_speaker_eq_bg():
    """bg and speaker must be distinct (otherwise they collide as the same -i)."""
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=0,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
        )


def test_filter_inputs_rejects_bool_index():
    """bool is technically int subclass; explicitly reject."""
    with pytest.raises(TypeError, match="int"):
        FilterInputs(
            bg_idx=True, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
        )


def test_filter_inputs_accepts_valid_layout():
    """Sanity: a valid layout with sentinels is accepted."""
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, 3), right_card_idxs=(4, 5),
        caption_idxs=(6, 7), models_row_idxs=(8, 9),
        cta_idxs=(-1, -1),
    )
    assert fi.bg_idx == 0
    assert fi.left_card_idxs == (2, 3)


def test_build_compose_argv_passes_transition_s_through_to_filter_complex():
    """transition_s set in the brief must reach build_filter_complex (and thus the encode)."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    lc = [Path(f"/tmp/lc_{i}.png") for i in range(n)]
    rc = [Path(f"/tmp/rc_{i}.png") for i in range(n)]
    cap = [Path(f"/tmp/cap_{i}.png") for i in range(n)]
    mr = [Path(f"/tmp/mr_{i}.png") for i in range(n)]
    cta = [Path(f"/tmp/cta_{i}.png") for i in range(n)]
    cmd_default, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr, cta_overlays=cta,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    cmd_long, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr, cta_overlays=cta,
        out=Path("/tmp/o.mp4"),
        transition_s=0.7, blur_sigma=24, fps=25,
    )
    fc_default = cmd_default[cmd_default.index("-filter_complex") + 1]
    fc_long = cmd_long[cmd_long.index("-filter_complex") + 1]
    # The fade duration should appear in the filter graph differently:
    assert "d=0.4" in fc_default and "d=0.4" not in fc_long
    assert "d=0.7" in fc_long and "d=0.7" not in fc_default


def test_filter_inputs_sfx_idxs_default_empty():
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2,), right_card_idxs=(3,),
        caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
    )
    assert fi.sfx_idxs == ()


def test_filter_inputs_accepts_sfx_idxs():
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2,), right_card_idxs=(3,),
        caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
        sfx_idxs=(6,),
    )
    assert fi.sfx_idxs == (6,)


def test_filter_inputs_rejects_sfx_idx_collision_with_bg():
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
            sfx_idxs=(0,),   # collides with bg
        )


def test_filter_inputs_rejects_negative_sfx_idx():
    with pytest.raises(ValueError, match="non-negative"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,), cta_idxs=(-1,),
            sfx_idxs=(-1,),
        )


def test_compositor_error_is_runtime_error():
    from smm.compositor.ffmpeg_graph import CompositorError
    assert issubclass(CompositorError, RuntimeError)


def test_build_filter_complex_no_sfx_omits_audio_chain():
    """sfx_idxs=() → no [aout], no adelay, no amix nodes."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    assert "adelay" not in out
    assert "amix" not in out
    assert "[aout]" not in out


def _default_inputs_with_sfx(state_specs: list) -> FilterInputs:
    """Like _default_inputs but also allocates SFX indices (n-1 of them)."""
    next_idx = 2

    def _alloc(skip_for_outro: bool) -> tuple[int, ...]:
        nonlocal next_idx
        idxs = []
        for st in state_specs:
            if (skip_for_outro and st.kind == "outro") or \
               (not skip_for_outro and st.kind != "outro"):
                idxs.append(-1)
            else:
                idxs.append(next_idx)
                next_idx += 1
        return tuple(idxs)

    lc = _alloc(skip_for_outro=True)
    rc = _alloc(skip_for_outro=True)
    cap = _alloc(skip_for_outro=True)
    mr = _alloc(skip_for_outro=True)
    cta = _alloc(skip_for_outro=False)
    n = len(state_specs)
    sfx = tuple(range(next_idx, next_idx + n - 1))
    return FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=lc, right_card_idxs=rc, caption_idxs=cap,
        models_row_idxs=mr, cta_idxs=cta,
        sfx_idxs=sfx,
    )


def test_build_filter_complex_with_sfx_emits_audio_chain():
    """sfx_idxs non-empty → adelay + amix + [aout] nodes appear."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    inputs = _default_inputs_with_sfx(specs)
    out = build_filter_complex(
        specs, inputs, transition_s=0.4, blur_sigma=24, fps=25,
        sfx_volume_db=-10.0,
    )
    # K=n-1 adelay nodes, n-1 volume nodes, one amix, one [aout]
    assert out.count("adelay=") == n - 1
    assert out.count("volume=-10.0dB") == n - 1
    assert "amix=inputs=" in out
    assert f"amix=inputs={n}:normalize=0:dropout_transition=0[aout]" in out


def test_build_filter_complex_sfx_boundary_time_leads_visual_midpoint():
    """Whoosh fires at start_s - transition_s/2 so the audio peak aligns with
    the visual cross-fade midpoint instead of trailing it.

    For sample brief: state_specs[1].start_s ≈ 2.178s, transition_s = 0.4 →
    expected adelay = 1978ms. The fixture's full_sample.srt cue 1 starts at
    0:00:00,000 and ends at 0:00:04,356 → midpoint 2.178s.
    """
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    inputs = _default_inputs_with_sfx(specs)
    out = build_filter_complex(
        specs, inputs, transition_s=0.4, blur_sigma=24, fps=25,
        sfx_volume_db=-10.0,
    )
    # Boundary 0 = state_specs[1].start_s - 0.2 = 2.178 - 0.2 = 1.978s = 1978ms
    assert "adelay=1978|1978" in out
    # Boundary 1 = state_specs[2].start_s - 0.2 = 4.356 - 0.2 = 4.156s = 4156ms
    assert "adelay=4156|4156" in out


def test_build_filter_complex_sfx_boundary_time_clamps_to_zero():
    """If a boundary occurs near t=0 (e.g. extracted brief with very short cue
    1), the lead-by-half-transition shift would go negative — clamp to 0."""
    from smm.overlays.compose_state import StateSpec

    specs = [
        StateSpec(kind="halfA", start_s=0.0, end_s=0.05,
                  base="red", contrast="black", adj="bold"),
        StateSpec(kind="halfB", start_s=0.05, end_s=0.10,
                  base="red", contrast="cream", adj="elegant"),
    ]
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, 3), right_card_idxs=(4, 5),
        caption_idxs=(6, 7), models_row_idxs=(8, 9),
        cta_idxs=(-1, -1),
        sfx_idxs=(10,),  # 1 boundary
    )
    out = build_filter_complex(
        specs, inputs, transition_s=0.4, blur_sigma=24, fps=25,
        sfx_volume_db=-10.0,
    )
    # boundary at t=0.05, transition_s/2 = 0.2 → would be -0.15 → clamp to 0
    assert "adelay=0|0" in out


def test_build_filter_complex_sfx_idxs_count_mismatch_raises():
    """len(sfx_idxs) must equal len(state_specs) - 1 when non-empty."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    # Build a valid FilterInputs but with wrong sfx count
    next_idx = 2
    def _alloc_no_outro():
        nonlocal next_idx
        idxs = []
        for st in specs:
            idxs.append(next_idx)
            next_idx += 1
        return tuple(idxs)
    lc = tuple(range(2, 2 + n))
    next_idx = 2 + n
    rc = tuple(range(next_idx, next_idx + n)); next_idx += n
    cap = tuple(range(next_idx, next_idx + n)); next_idx += n
    mr = tuple(range(next_idx, next_idx + n)); next_idx += n
    cta = (-1,) * n  # no outro
    bad_inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=lc, right_card_idxs=rc,
        caption_idxs=cap, models_row_idxs=mr, cta_idxs=cta,
        sfx_idxs=(next_idx,),   # 1 sfx but n-1 == 3 boundaries expected
    )
    with pytest.raises(ValueError, match="sfx_idxs count"):
        build_filter_complex(specs, bad_inputs)


def test_build_filter_complex_sfx_snapshot():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    inputs = _default_inputs_with_sfx(specs)
    out = build_filter_complex(
        specs, inputs, transition_s=0.4, blur_sigma=24, fps=25,
        sfx_volume_db=-10.0,
    )
    expected = (FIX / "expected_filter_complex_sfx.txt").read_text().strip()
    assert out.strip() == expected, (
        "filter_complex (with SFX) changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex_sfx.txt with the new value."
    )


def test_build_compose_argv_no_sfx_maps_bg_audio_directly():
    """sfx_paths=None → -map 0:a:0 (existing behavior preserved)."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    lc = [Path(f"/tmp/lc_{i}.png") for i in range(n)]
    rc = [Path(f"/tmp/rc_{i}.png") for i in range(n)]
    cap = [Path(f"/tmp/cap_{i}.png") for i in range(n)]
    mr = [Path(f"/tmp/mr_{i}.png") for i in range(n)]
    cta = [Path(f"/tmp/cta_{i}.png") for i in range(n)]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr, cta_overlays=cta,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    assert "0:a:0" in cmd
    assert "[aout]" not in cmd
    assert inputs.sfx_idxs == ()


def test_build_compose_argv_with_sfx_registers_inputs_and_remaps_audio():
    """sfx_paths=[...] → registers N-1 -i positions, sets -map [aout]."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    lc = [Path(f"/tmp/lc_{i}.png") for i in range(n)]
    rc = [Path(f"/tmp/rc_{i}.png") for i in range(n)]
    cap = [Path(f"/tmp/cap_{i}.png") for i in range(n)]
    mr = [Path(f"/tmp/mr_{i}.png") for i in range(n)]
    cta = [Path(f"/tmp/cta_{i}.png") for i in range(n)]
    sfx_paths = [Path(f"/tmp/whoosh_{i}.mp3") for i in range(n - 1)]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr, cta_overlays=cta,
        sfx_paths=sfx_paths, sfx_volume_db=-10.0,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # sfx inputs registered after all overlay layers
    # 4 non-outro states × 4 element layers = 16 overlay inputs → sfx at 18..20
    expected_sfx_start = 2 + 4 * n  # bg(0)+speaker(1)+4*n overlays
    assert inputs.sfx_idxs == tuple(range(expected_sfx_start, expected_sfx_start + (n - 1)))
    # -i appears for each whoosh
    for p in sfx_paths:
        assert str(p) in cmd
    # Audio remapped
    assert "[aout]" in cmd
    assert "0:a:0" not in cmd


def test_build_compose_argv_sfx_count_mismatch_raises():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    lc = [Path(f"/tmp/lc_{i}.png") for i in range(n)]
    rc = [Path(f"/tmp/rc_{i}.png") for i in range(n)]
    cap = [Path(f"/tmp/cap_{i}.png") for i in range(n)]
    mr = [Path(f"/tmp/mr_{i}.png") for i in range(n)]
    cta = [Path(f"/tmp/cta_{i}.png") for i in range(n)]
    with pytest.raises(ValueError, match="sfx_paths count"):
        build_compose_argv(
            brief=brief, state_specs=specs,
            matted_speaker=Path("/tmp/m.mov"),
            left_card_overlays=lc, right_card_overlays=rc,
            caption_overlays=cap, models_row_overlays=mr, cta_overlays=cta,
            sfx_paths=[Path("/tmp/whoosh.mp3")],   # 1 vs expected n-1
            out=Path("/tmp/o.mp4"),
        )


def test_compose_with_sfx_disabled_does_not_call_library(monkeypatch, tmp_path):
    """sfx.enabled=False → list_sfx_library is never called."""
    from smm.brief import SfxConfig
    import smm.compositor.ffmpeg_graph as fg

    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx = SfxConfig(enabled=False, volume_db=-10.0)
    cues = parse_srt(FIX / "full_sample.srt")

    library_calls = []
    monkeypatch.setattr(
        "smm.compositor.sfx.list_sfx_library",
        lambda d: library_calls.append(d) or [],
    )
    monkeypatch.setattr(fg, "subprocess", _FakeSubprocess())

    n = 4  # sample_brief has 4 states (no outro)
    fg.compose(
        brief=brief, srt_cues=cues,
        matted_speaker=tmp_path / "m.mov",
        left_card_overlays=[tmp_path / f"lc_{i}.png" for i in range(n)],
        right_card_overlays=[tmp_path / f"rc_{i}.png" for i in range(n)],
        caption_overlays=[tmp_path / f"cap_{i}.png" for i in range(n)],
        models_row_overlays=[tmp_path / f"mr_{i}.png" for i in range(n)],
        cta_overlays=[tmp_path / f"cta_{i}.png" for i in range(n)],
        out=tmp_path / "o.mp4",
    )
    assert library_calls == []


def test_compose_with_sfx_enabled_calls_library_and_picks_per_boundary(
    monkeypatch, tmp_path,
):
    """sfx.enabled=True → list_sfx_library called, pick_sample_for_boundary called per boundary."""
    from smm.brief import SfxConfig
    import smm.compositor.ffmpeg_graph as fg

    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx = SfxConfig(enabled=True, volume_db=-10.0)
    cues = parse_srt(FIX / "full_sample.srt")

    fake_library = [tmp_path / "whoosh_1.mp3", tmp_path / "whoosh_2.mp3"]
    monkeypatch.setattr("smm.compositor.sfx.list_sfx_library", lambda d: fake_library)
    captured_argv = []

    class _Captured:
        def run(self, cmd, check):
            captured_argv.append(cmd)
            class _R:
                returncode = 0
            return _R()

    monkeypatch.setattr(fg, "subprocess", _Captured())

    n = 4  # sample_brief has 4 states (no outro)
    fg.compose(
        brief=brief, srt_cues=cues,
        matted_speaker=tmp_path / "m.mov",
        left_card_overlays=[tmp_path / f"lc_{i}.png" for i in range(n)],
        right_card_overlays=[tmp_path / f"rc_{i}.png" for i in range(n)],
        caption_overlays=[tmp_path / f"cap_{i}.png" for i in range(n)],
        models_row_overlays=[tmp_path / f"mr_{i}.png" for i in range(n)],
        cta_overlays=[tmp_path / f"cta_{i}.png" for i in range(n)],
        out=tmp_path / "o.mp4",
    )
    assert captured_argv, "compose did not invoke ffmpeg"
    cmd = captured_argv[0]
    # 4 states → 3 boundaries → with 2-sample library: pick(0)=whoosh_1,
    # pick(1)=whoosh_2, pick(2)=whoosh_1 (cycled). So whoosh_1 appears twice
    # in the argv (-i flag), whoosh_2 once.
    assert cmd.count(str(fake_library[0])) == 2
    assert cmd.count(str(fake_library[1])) == 1
    # Audio remapped
    assert "[aout]" in cmd


def test_compose_sfx_enabled_empty_library_raises_compositor_error(
    monkeypatch, tmp_path,
):
    """sfx.enabled=True but library empty → CompositorError, no ffmpeg invocation."""
    from smm.brief import SfxConfig
    from smm.compositor.ffmpeg_graph import CompositorError
    from smm.compositor.sfx import SfxLibraryError
    import smm.compositor.ffmpeg_graph as fg

    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx = SfxConfig(enabled=True, volume_db=-10.0)
    cues = parse_srt(FIX / "full_sample.srt")

    def _raise(d):
        raise SfxLibraryError(f"no whoosh_*.mp3 files in {d}")

    monkeypatch.setattr("smm.compositor.sfx.list_sfx_library", _raise)
    fake_subproc = _FakeSubprocess()
    monkeypatch.setattr(fg, "subprocess", fake_subproc)

    n = 4  # sample_brief has 4 states (no outro)
    with pytest.raises(CompositorError, match="SFX"):
        fg.compose(
            brief=brief, srt_cues=cues,
            matted_speaker=tmp_path / "m.mov",
            left_card_overlays=[tmp_path / f"lc_{i}.png" for i in range(n)],
            right_card_overlays=[tmp_path / f"rc_{i}.png" for i in range(n)],
            caption_overlays=[tmp_path / f"cap_{i}.png" for i in range(n)],
            models_row_overlays=[tmp_path / f"mr_{i}.png" for i in range(n)],
            cta_overlays=[tmp_path / f"cta_{i}.png" for i in range(n)],
            out=tmp_path / "o.mp4",
        )
    assert fake_subproc.calls == [], "ffmpeg invoked despite SFX failure"


# ---------------------------------------------------------------------------
# T5: TransitionGraph dataclass + 4 factory functions
# ---------------------------------------------------------------------------

def test_transition_graph_dataclass_shape():
    from smm.compositor.ffmpeg_graph import TransitionGraph
    tg = TransitionGraph(
        prep="[3:v]format=rgba,setpts=PTS+0.000/TB[lc0]",
        prep_tag="[lc0]",
        overlay_x_expr="0",
        overlay_y_expr="0",
        enable="between(t,0.000,2.378)",
    )
    assert tg.prep_tag == "[lc0]"
    # frozen
    import dataclasses
    assert dataclasses.is_dataclass(tg)


def test_filter_alpha_fade_returns_transition_graph():
    from smm.compositor.ffmpeg_graph import _filter_alpha_fade
    tg = _filter_alpha_fade(
        in_idx=3, state_idx=1,
        start_vis=1.978, end_vis=4.556, dur=2.578, transition_s=0.4,
        suppress_in_fade=False,
    )
    # prep contains fade-in, fade-out, setpts, and the lc1-style tag form
    assert "fade=t=in:st=0:d=0.4:alpha=1" in tg.prep
    assert "fade=t=out" in tg.prep
    assert "setpts=PTS+1.978/TB" in tg.prep
    assert tg.overlay_x_expr == "0"
    assert tg.overlay_y_expr == "0"
    assert tg.enable == "between(t,1.978,4.556)"


def test_filter_alpha_fade_suppresses_in_fade_for_first_state():
    from smm.compositor.ffmpeg_graph import _filter_alpha_fade
    tg = _filter_alpha_fade(
        in_idx=2, state_idx=0,
        start_vis=0.0, end_vis=2.378, dur=2.378, transition_s=0.4,
        suppress_in_fade=True,
    )
    assert "fade=t=in" not in tg.prep
    assert "fade=t=out" in tg.prep


def test_filter_slide_left_uses_x_expr_and_skips_alpha_fade():
    from smm.compositor.ffmpeg_graph import _filter_slide_left
    tg = _filter_slide_left(
        in_idx=4, state_idx=2,
        start_vis=4.156, end_vis=6.734, dur=2.578, transition_s=0.4,
        canvas_w=1080, suppress_in_fade=False,
    )
    # No alpha fade in prep — motion replaces fade for energy
    assert "fade=t=in" not in tg.prep
    assert "fade=t=out" not in tg.prep
    assert "format=rgba" in tg.prep
    assert "setpts=PTS+4.156/TB" in tg.prep
    # Direction: enters from -W, exits to -W
    assert "-1080" in tg.overlay_x_expr or "-W" in tg.overlay_x_expr or "-w" in tg.overlay_x_expr.lower()
    assert tg.overlay_y_expr == "0"


def test_filter_slide_right_mirrors_slide_left():
    from smm.compositor.ffmpeg_graph import _filter_slide_right
    tg = _filter_slide_right(
        in_idx=5, state_idx=2,
        start_vis=4.156, end_vis=6.734, dur=2.578, transition_s=0.4,
        canvas_w=1080, suppress_in_fade=False,
    )
    assert "1080" in tg.overlay_x_expr  # enters from +W or exits to +W
    assert tg.overlay_y_expr == "0"


def test_filter_slide_down_uses_y_expr():
    from smm.compositor.ffmpeg_graph import _filter_slide_down
    tg = _filter_slide_down(
        in_idx=6, state_idx=2,
        start_vis=4.156, end_vis=6.734, dur=2.578, transition_s=0.4,
        canvas_h=1920, suppress_in_fade=False,
    )
    assert tg.overlay_x_expr == "0"
    assert "1920" in tg.overlay_y_expr  # exits downward off the bottom


# ---------------------------------------------------------------------------
# T6: Per-element directional routing in build_filter_complex (Phase 2)
# ---------------------------------------------------------------------------

def test_build_filter_complex_directional_snapshot(tmp_path):
    """Directional transitions snapshot: left_card slides left, right_card slides
    right, model_row slides down, caption fades, segment_boundary fades."""
    src = (FIX / "sample_brief.yaml").read_text()
    src = src.split("compositor:")[0] + (
        "compositor:\n"
        "  transitions:\n"
        "    left_card: slide_left\n"
        "    right_card: slide_right\n"
        "    model_row: slide_down\n"
        "    caption: alpha_fade\n"
        "    segment_boundary: alpha_fade\n"
        "  sfx: { enabled: false }\n"
    )
    p = tmp_path / "directional.yaml"
    p.write_text(src)
    brief = load_brief(p)
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    expected = (FIX / "expected_filter_complex_directional.txt").read_text().strip()
    assert out.strip() == expected, (
        "directional filter_complex changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex_directional.txt with the new value."
    )


def test_build_filter_complex_directional_uses_x_y_in_overlay():
    """Directional config produces overlay= clauses with x= and y= expressions."""
    brief = load_brief(FIX / "sample_brief.yaml")
    # Mutate the in-memory transitions; no need for a separate yaml file.
    brief.compositor.transitions.left_card = "slide_left"
    brief.compositor.transitions.model_row = "slide_down"
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # left_card layers ride on an x= expression
    assert ":x=" in out or "x='" in out
    # model_row layers ride on a y= expression
    assert ":y=" in out or "y='" in out


def test_build_filter_complex_caption_can_be_slide_left():
    """Regression guard: caption layer must accept slide_left without TypeError.

    Pre-fix, the layer_specs_dispatch table had a per-position expr_kw column
    that was ANDed with the kind check; for caption (expr_kw="") + slide_left,
    canvas_w wasn't passed and the factory crashed. Fix: gate purely on kind.
    """
    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.transitions.caption = "slide_left"
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # Caption layers (cap0..capN) should now have x= expressions like the cards
    assert "x='if(gt(t" in out


def test_build_filter_complex_with_outro_state_alpha_fade(tmp_path):
    """Mixed outro + non-outro states through build_filter_complex (alpha_fade default).

    Coverage for the cta dispatch branch and mixed sentinel-validation logic.
    Asserts: cta prep node present (1), lc/rc/cap/mr prep nodes present (4 each),
    last overlay clause renames to [vout] via the cta branch.
    """
    src = (FIX / "sample_brief.yaml").read_text()
    src += "\noutro:\n  cue_range: [3, 3]\n  text: HELLO\n  cta_subtitle: WORLD\n"
    p = tmp_path / "with_outro.yaml"
    p.write_text(src)
    brief = load_brief(p)
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    assert any(s.kind == "outro" for s in specs)  # sanity

    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    n_non_outro = sum(1 for s in specs if s.kind != "outro")
    n_outro = sum(1 for s in specs if s.kind == "outro")

    # 4 layers/non-outro + 1 layer/outro (cta) prep nodes
    assert out.count(",setpts=PTS+") == 4 * n_non_outro + n_outro
    # cta layer prep tag
    assert "[cta" in out
    # final overlay output is [vout]
    assert out.endswith("[vout]") or "[vout]" in out.split(";")[-1]


def test_build_filter_complex_segment_boundary_slide_left(tmp_path):
    """Directional segment_boundary on the cta layer dispatches through _filter_slide_left.

    Coverage for the cta + canvas_w kwarg path. Pre-T6-amend, cta could not
    receive directional kinds because the canvas-kwarg gate ANDed expr_kw
    (which was empty for cta) with the kind check.
    """
    src = (FIX / "sample_brief.yaml").read_text()
    src += "\noutro:\n  cue_range: [3, 3]\n  text: HELLO\n  cta_subtitle: WORLD\n"
    p = tmp_path / "with_outro_slide.yaml"
    p.write_text(src)
    brief = load_brief(p)
    brief.compositor.transitions.segment_boundary = "slide_left"
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)

    out = build_filter_complex(
        specs, _default_inputs(specs),
        transitions=brief.compositor.transitions,
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # cta layer's overlay clause must carry an x= expression (slide_left motion)
    cta_overlay_segments = [seg for seg in out.split(";") if "[cta" in seg and "overlay=" in seg]
    assert cta_overlay_segments, "expected at least one cta overlay clause"
    for seg in cta_overlay_segments:
        assert "x='if(gt(t" in seg, f"cta overlay should have slide_left x expr; got: {seg}"
    # cta prep substring must NOT contain alpha-fade
    cta_prep_segments = [seg for seg in out.split(";") if seg.startswith("[") and "[cta" in seg and "format=rgba" in seg]
    assert cta_prep_segments
    for seg in cta_prep_segments:
        assert "fade=t=in" not in seg
        assert "fade=t=out" not in seg


# ---------------------------------------------------------------------------
# FB7 Task 6: endcard_mockup_idxs + endcard_hero_idxs fields on FilterInputs
# ---------------------------------------------------------------------------

def test_filter_inputs_accepts_endcard_idxs_with_empty_default(tmp_path):
    """FB7: endcard_mockup_idxs + endcard_hero_idxs default to empty tuples
    so existing call sites continue to work without modification."""
    from smm.compositor.ffmpeg_graph import FilterInputs

    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, 3),
        right_card_idxs=(4, 5),
        caption_idxs=(6, 7),
        models_row_idxs=(8, 9),
        cta_idxs=(-1, 10),
    )
    assert fi.endcard_mockup_idxs == ()
    assert fi.endcard_hero_idxs == ()


def test_filter_inputs_endcard_idxs_validate_like_other_layers(tmp_path):
    """FB7: endcard idxs follow the same rules — sentinel -1 allowed, deeper
    negatives rejected, no duplicates with other non-sentinel positives."""
    from smm.compositor.ffmpeg_graph import FilterInputs

    # -1 sentinel is fine
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(-1, -1), right_card_idxs=(-1, -1),
        caption_idxs=(-1, -1), models_row_idxs=(-1, -1),
        cta_idxs=(-1, -1),
        endcard_mockup_idxs=(2, -1),
        endcard_hero_idxs=(-1, 3),
    )
    assert fi.endcard_mockup_idxs == (2, -1)
    assert fi.endcard_hero_idxs == (-1, 3)

    # < -1 rejected
    with pytest.raises(ValueError, match="-1.*sentinel"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(-1,), right_card_idxs=(-1,),
            caption_idxs=(-1,), models_row_idxs=(-1,), cta_idxs=(-1,),
            endcard_mockup_idxs=(-2,),
        )

    # Duplicate with another non-sentinel rejected
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(-1,),
            caption_idxs=(-1,), models_row_idxs=(-1,), cta_idxs=(-1,),
            endcard_mockup_idxs=(2,),  # collides with left_card_idxs
        )


def test_build_filter_complex_outro_chain_includes_endcard_layers():
    """FB7: when FilterInputs has non-empty endcard_*_idxs, the filter_complex
    chain references both endcard overlays in the z-order between models_row
    and cta."""
    from smm.compositor.ffmpeg_graph import (
        FilterInputs, build_filter_complex,
    )
    from smm.overlays.compose_state import StateSpec

    # Two states: one halfA, one outro. Endcard layers active only on outro.
    states = [
        StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                  base="black", contrast="purple", adj="bold"),
        StateSpec(kind="outro", start_s=2.0, end_s=4.0,
                  base=None, contrast=None, adj=None),
    ]
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, -1),
        right_card_idxs=(3, -1),
        caption_idxs=(4, -1),
        models_row_idxs=(5, -1),
        cta_idxs=(-1, 6),
        endcard_mockup_idxs=(-1, 7),
        endcard_hero_idxs=(-1, 8),
    )
    fc = build_filter_complex(states, inputs=inputs, transition_s=0.4)
    # Both endcard layers must appear in the chain — accept either tag style
    # (vendcard_mockup1 / vendcard_hero1 from the per-state suffix).
    assert "endcard_mockup" in fc, "endcard_mockup overlay missing from chain"
    assert "endcard_hero" in fc, "endcard_hero overlay missing from chain"


def test_build_filter_complex_omits_endcard_when_empty_tuples():
    """FB7: empty endcard tuples = legacy mode; chain has no endcard refs."""
    from smm.compositor.ffmpeg_graph import (
        FilterInputs, build_filter_complex,
    )
    from smm.overlays.compose_state import StateSpec

    states = [
        StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                  base="black", contrast="purple", adj="bold"),
        StateSpec(kind="outro", start_s=2.0, end_s=4.0,
                  base=None, contrast=None, adj=None),
    ]
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, -1),
        right_card_idxs=(3, -1),
        caption_idxs=(4, -1),
        models_row_idxs=(5, -1),
        cta_idxs=(-1, 6),
        # endcard_mockup_idxs / endcard_hero_idxs default to ()
    )
    fc = build_filter_complex(states, inputs=inputs, transition_s=0.4)
    assert "endcard_mockup" not in fc
    assert "endcard_hero" not in fc


def test_build_filter_complex_endcard_sentinel_validation():
    """FB7: endcard idxs follow the cta sentinel rule — non-outro must be -1."""
    import pytest
    from smm.compositor.ffmpeg_graph import (
        FilterInputs, build_filter_complex,
    )
    from smm.overlays.compose_state import StateSpec

    states = [
        StateSpec(kind="halfA", start_s=0.0, end_s=2.0,
                  base="black", contrast="purple", adj="bold"),
        StateSpec(kind="outro", start_s=2.0, end_s=4.0,
                  base=None, contrast=None, adj=None),
    ]
    # Non-outro state has positive endcard_mockup idx → must raise.
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, -1),
        right_card_idxs=(3, -1),
        caption_idxs=(4, -1),
        models_row_idxs=(5, -1),
        cta_idxs=(-1, 6),
        endcard_mockup_idxs=(7, 8),  # 7 on non-outro state — invalid
        endcard_hero_idxs=(-1, 9),
    )
    with pytest.raises(ValueError, match="endcard_mockup"):
        build_filter_complex(states, inputs=inputs, transition_s=0.4)
