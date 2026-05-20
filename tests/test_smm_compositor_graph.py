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
    return FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=lc, right_card_idxs=rc, caption_idxs=cap,
        models_row_idxs=mr,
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
                models_row_idxs=(),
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
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc,
        right_card_overlays=rc,
        caption_overlays=cap,
        models_row_overlays=mr,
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
    )
    with pytest.raises(ValueError, match="input-index map mismatch"):
        build_filter_complex(specs, bad_inputs)


def test_filter_inputs_rejects_negative_layer_index():
    with pytest.raises(ValueError, match="must be -1"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(-2,), right_card_idxs=(2,),
            caption_idxs=(3,), models_row_idxs=(4,),
        )


def test_filter_inputs_rejects_duplicate_indices():
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=0,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,),
        )


def test_filter_inputs_rejects_speaker_eq_bg():
    """bg and speaker must be distinct (otherwise they collide as the same -i)."""
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=0,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,),
        )


def test_filter_inputs_rejects_bool_index():
    """bool is technically int subclass; explicitly reject."""
    with pytest.raises(TypeError, match="int"):
        FilterInputs(
            bg_idx=True, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,),
        )


def test_filter_inputs_accepts_valid_layout():
    """Sanity: a valid layout with sentinels is accepted."""
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, 3), right_card_idxs=(4, 5),
        caption_idxs=(6, 7), models_row_idxs=(8, 9),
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
    cmd_default, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    cmd_long, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr,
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
        caption_idxs=(4,), models_row_idxs=(5,),
    )
    assert fi.sfx_idxs == ()


def test_filter_inputs_accepts_sfx_idxs():
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2,), right_card_idxs=(3,),
        caption_idxs=(4,), models_row_idxs=(5,),
        sfx_idxs=(6,),
    )
    assert fi.sfx_idxs == (6,)


def test_filter_inputs_rejects_sfx_idx_collision_with_bg():
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,),
            sfx_idxs=(0,),   # collides with bg
        )


def test_filter_inputs_rejects_negative_sfx_idx():
    with pytest.raises(ValueError, match="non-negative"):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,),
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
    n = len(state_specs)
    sfx = tuple(range(next_idx, next_idx + n - 1))
    return FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=lc, right_card_idxs=rc, caption_idxs=cap,
        models_row_idxs=mr,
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
    bad_inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=lc, right_card_idxs=rc,
        caption_idxs=cap, models_row_idxs=mr,
        sfx_idxs=(next_idx,),   # 1 sfx but n-1 == 3 boundaries expected
    )
    with pytest.raises(ValueError, match="sfx_idxs count"):
        build_filter_complex(specs, bad_inputs)


def test_build_compose_argv_emits_itsoffset_for_outro_clothes_video(tmp_path):
    """For an outro state at start_s=10.0, the clothes overlay input is emitted as
    `-itsoffset 10.000 -i {clip}` (NOT `-loop 1 -t {dur} -i {clip}`)."""
    from smm.brief import (
        Brief, Source, HeygenConfig, SourceArtifacts,
        Segment, Half, CompositorConfig, Outro,
    )
    clothes = tmp_path / "clothes.mp4"; clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"; quiz.write_bytes(b"x")
    seg_overlay = tmp_path / "seg.png"; seg_overlay.write_bytes(b"x")
    speaker = tmp_path / "speaker.mp4"; speaker.write_bytes(b"x")
    bg = tmp_path / "bg.mp4"; bg.write_bytes(b"x")
    srt = tmp_path / "v.srt"; srt.write_bytes(b"")
    src = Source(
        script="hi",
        heygen=HeygenConfig(avatar_id="a", voice_id="v"),
        artifacts=SourceArtifacts(
            video_path=str(bg),
            srt_path=str(srt),
            duration_s=15.0,
        ),
    )
    brief = Brief(
        schema_version=1,
        source=src,
        segments=[Segment(
            cue_range=[1, 1], base="black",
            halves=[Half(contrast="white", adj="bold")],
        )],
        compositor=CompositorConfig(),
        outro=Outro(cue_range=[2, 2], text="bye", cta_subtitle="follow"),
    )
    state_specs = [
        StateSpec(kind="halfA", start_s=0.0, end_s=10.0,
                  base="black", contrast="white", adj="bold"),
        StateSpec(kind="outro", start_s=10.0, end_s=14.0,
                  base=None, contrast=None, adj=None),
    ]
    # Path lists: length 2; non-outro state slot gets a placeholder path (unused)
    argv, _fi = build_compose_argv(
        brief=brief,
        matted_speaker=speaker,
        state_specs=state_specs,
        left_card_overlays=[seg_overlay, seg_overlay],
        right_card_overlays=[seg_overlay, seg_overlay],
        caption_overlays=[seg_overlay, seg_overlay],
        models_row_overlays=[seg_overlay, seg_overlay],
        outro_clothes_overlays=[seg_overlay, clothes],  # slot 0 is non-outro placeholder
        outro_quiz_overlays=[seg_overlay, quiz],
        out=tmp_path / "out.mp4",
    )
    # The clothes clip must appear AFTER -itsoffset 10.000 (not -loop 1 -t {dur})
    clothes_pos = argv.index(str(clothes))
    nearby = argv[max(0, clothes_pos - 6):clothes_pos]
    assert "-itsoffset" in nearby, f"expected -itsoffset before clothes; nearby={nearby}"
    # The numeric value must be outro start_s = 10.0 (formatted to 3 decimals)
    itsoffset_idx = nearby.index("-itsoffset")
    assert nearby[itsoffset_idx + 1] == "10.000", (
        f"expected outro_start=10.000; got {nearby[itsoffset_idx + 1]!r}"
    )
    # The clothes input must NOT be preceded by -loop 1 (PNG-style)
    assert "-loop" not in nearby, f"clothes clip should not use -loop; nearby={nearby}"
    # The clothes input MUST be bounded by -t 1.500 (Phase A duration)
    assert "-t" in nearby, f"clothes clip should have -t bound; nearby={nearby}"
    t_idx = nearby.index("-t")
    assert nearby[t_idx + 1] == "1.500", (
        f"expected clothes -t 1.500; got {nearby[t_idx + 1]!r}"
    )
    # Quiz clip must use -itsoffset 11.500 (outro_start + 1.5 for Phase B) + -t 3.701
    quiz_pos = argv.index(str(quiz))
    quiz_nearby = argv[max(0, quiz_pos - 6):quiz_pos]
    assert "-itsoffset" in quiz_nearby, f"expected -itsoffset before quiz; nearby={quiz_nearby}"
    its_q = quiz_nearby.index("-itsoffset")
    assert quiz_nearby[its_q + 1] == "11.500", (
        f"expected quiz_start=11.500; got {quiz_nearby[its_q + 1]!r}"
    )
    assert "-t" in quiz_nearby, f"quiz clip should have -t bound; nearby={quiz_nearby}"
    t_q = quiz_nearby.index("-t")
    assert quiz_nearby[t_q + 1] == "3.701", (
        f"expected quiz -t 3.701; got {quiz_nearby[t_q + 1]!r}"
    )


def test_build_compose_argv_no_outro_clothes_input_for_non_outro_state(tmp_path):
    """A 2-state brief with no outro state means outro_clothes_overlays=None,
    and no -itsoffset entries for clothes/quiz appear in argv."""
    from smm.brief import (
        Brief, Source, HeygenConfig, SourceArtifacts,
        Segment, Half, CompositorConfig,
    )
    seg_overlay = tmp_path / "seg.png"; seg_overlay.write_bytes(b"x")
    speaker = tmp_path / "speaker.mp4"; speaker.write_bytes(b"x")
    bg = tmp_path / "bg.mp4"; bg.write_bytes(b"x")
    srt = tmp_path / "v.srt"; srt.write_bytes(b"")
    src = Source(
        script="hi",
        heygen=HeygenConfig(avatar_id="a", voice_id="v"),
        artifacts=SourceArtifacts(
            video_path=str(bg),
            srt_path=str(srt),
            duration_s=10.0,
        ),
    )
    brief = Brief(
        schema_version=1,
        source=src,
        segments=[Segment(
            cue_range=[1, 1], base="black",
            halves=[Half(contrast="white", adj="bold")],
        )],
        compositor=CompositorConfig(),
        outro=None,
    )
    state_specs = [
        StateSpec(kind="halfA", start_s=0.0, end_s=10.0,
                  base="black", contrast="white", adj="bold"),
    ]
    argv, _fi = build_compose_argv(
        brief=brief,
        matted_speaker=speaker,
        state_specs=state_specs,
        left_card_overlays=[seg_overlay],
        right_card_overlays=[seg_overlay],
        caption_overlays=[seg_overlay],
        models_row_overlays=[seg_overlay],
        outro_clothes_overlays=None,
        outro_quiz_overlays=None,
        out=tmp_path / "out.mp4",
    )
    assert "-itsoffset" not in argv, f"should be no -itsoffset for no-outro brief"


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
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr,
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
    sfx_paths = [Path(f"/tmp/whoosh_{i}.mp3") for i in range(n - 1)]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=lc, right_card_overlays=rc,
        caption_overlays=cap, models_row_overlays=mr,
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
    with pytest.raises(ValueError, match="sfx_paths count"):
        build_compose_argv(
            brief=brief, state_specs=specs,
            matted_speaker=Path("/tmp/m.mov"),
            left_card_overlays=lc, right_card_overlays=rc,
            caption_overlays=cap, models_row_overlays=mr,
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

    Coverage for mixed sentinel-validation logic. Asserts:
    lc/rc/cap/mr prep nodes present (4 each for non-outro), no outro-only
    layers in _default_inputs, and [vout] terminates the chain.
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

    # 4 layers/non-outro only (no outro-only layers in _default_inputs)
    assert out.count(",setpts=PTS+") == 4 * n_non_outro
    # no cta layer in output
    assert "[cta" not in out
    # final overlay output is [vout]
    assert out.endswith("[vout]") or "[vout]" in out.split(";")[-1]


# ---------------------------------------------------------------------------
# Task 4: outro_clothes_idxs + outro_quiz_idxs fields on FilterInputs
# ---------------------------------------------------------------------------

def test_filter_inputs_accepts_outro_video_idxs():
    """FilterInputs gains outro_clothes_idxs and outro_quiz_idxs (replacing
    endcard_mockup_idxs and endcard_hero_idxs); default `()` means absent."""
    from smm.compositor.ffmpeg_graph import FilterInputs
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2,), right_card_idxs=(3,),
        caption_idxs=(4,), models_row_idxs=(5,),
        outro_clothes_idxs=(-1,),
        outro_quiz_idxs=(-1,),
    )
    assert fi.outro_clothes_idxs == (-1,)
    assert fi.outro_quiz_idxs == (-1,)


def test_filter_inputs_rejects_legacy_endcard_kwargs():
    """Old endcard_mockup_idxs / endcard_hero_idxs are gone — passing them
    must TypeError (catches stale call sites)."""
    from smm.compositor.ffmpeg_graph import FilterInputs
    import pytest
    with pytest.raises(TypeError):
        FilterInputs(
            bg_idx=0, speaker_idx=1,
            left_card_idxs=(2,), right_card_idxs=(3,),
            caption_idxs=(4,), models_row_idxs=(5,),
            endcard_mockup_idxs=(6,),  # legacy FB7 — must error
        )


# ---------------------------------------------------------------------------
# Task 6: Phase A clothes overlay between rc and speaker
# ---------------------------------------------------------------------------

def test_build_filter_complex_phase_a_clothes_overlay():
    """For an outro state at start_s=10.0, the filter graph contains an overlay
    line for clothes with enable='between(t,10.0,11.5)' and full-canvas position
    (x=0, y=0). The clothes input flows directly into overlay (no setpts prep)."""
    from smm.compositor.ffmpeg_graph import build_filter_complex, FilterInputs, StateSpec
    from smm.brief import TransitionsConfig
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, -1),   # 2-state: halfA + outro
        right_card_idxs=(3, -1),
        caption_idxs=(4, -1),
        models_row_idxs=(5, -1),
        outro_clothes_idxs=(-1, 6),  # only outro state has a real idx
        # outro_quiz_idxs omitted (Task 7 concern); default () means absent
    )
    state_specs = [
        StateSpec(kind="halfA", start_s=0.0, end_s=10.0,
                  base="black", contrast="white", adj="bold"),
        StateSpec(kind="outro", start_s=10.0, end_s=14.0,
                  base=None, contrast=None, adj=None),
    ]
    graph = build_filter_complex(
        state_specs=state_specs, inputs=fi,
        transitions=TransitionsConfig(),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # Phase A enable window: between(t, 10.0, 11.5) — accept either ".0" or ".000" formatting
    assert ("between(t,10.0,11.5)" in graph
            or "between(t,10.000,11.500)" in graph), (
        f"Phase A enable window not found in filter graph:\n{graph}"
    )
    # Phase A overlay positions clothes at x=0:y=0 (full canvas)
    assert "x=0:y=0" in graph, f"x=0:y=0 not in graph:\n{graph}"
    # No setpts prep on clothes input (we rely on -itsoffset at argv level)
    # — the clothes overlay should reference [6:v] directly
    assert "[6:v]" in graph, f"clothes input [6:v] not used in graph:\n{graph}"
    # Specifically: NO `setpts=PTS-STARTPTS` is applied to [6:v]
    # (check by ensuring there's no `setpts` between [6:v] and the next filter output tag)
    import re
    # Look for any "[6:v]...setpts" pattern — if present, fail
    assert not re.search(r"\[6:v\][^;]*setpts", graph), (
        f"Unexpected setpts on clothes input [6:v]; graph:\n{graph}"
    )


def test_build_filter_complex_phase_b_quiz_overlay_with_chromakey():
    """Outro state filter graph contains, for the quiz layer:
    - scale=iw*0.22:-2 (or W*0.22:-2)
    - chromakey=green:0.1:0.06 (or 0.10:0.06)
    - overlay at x=32, y=H-h-32 (bottom-left, 32 px margin)
    - enable='between(t, 11.5, 11.5 + min(3.701, state_dur-1.5))'
    """
    from smm.compositor.ffmpeg_graph import build_filter_complex, FilterInputs
    from smm.brief import TransitionsConfig
    from smm.overlays.compose_state import StateSpec
    # Outro state: start=10.0, end=14.0 → state_dur=4.0, Phase B starts 11.5, lasts min(3.701, 2.5)=2.5 → ends 14.0
    state_specs = [
        StateSpec(kind="halfA", start_s=0.0, end_s=10.0,
                  base="black", contrast="white", adj="bold"),
        StateSpec(kind="outro", start_s=10.0, end_s=14.0,
                  base=None, contrast=None, adj=None),
    ]
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, -1),
        right_card_idxs=(3, -1),
        caption_idxs=(4, -1),
        models_row_idxs=(5, -1),
        outro_clothes_idxs=(-1, 6),
        outro_quiz_idxs=(-1, 7),
    )
    graph = build_filter_complex(
        state_specs, fi,
        transitions=TransitionsConfig(),
        transition_s=0.6, blur_sigma=24, fps=25,
        phase_b_quiz_pct=0.22, corner_margin_px=32,
        chroma_similarity=0.10, chroma_blend=0.06,
    )
    # scale 22% width
    assert ("scale=iw*0.22:-2" in graph or "scale=W*0.22:-2" in graph), (
        f"22% scale not in graph:\n{graph}"
    )
    # chromakey
    assert ("chromakey=green:0.10:0.06" in graph
            or "chromakey=green:0.1:0.06" in graph), (
        f"chromakey not in graph:\n{graph}"
    )
    # Bottom-left position: x=32, y=H-h-32
    assert "overlay=x=32:y=H-h-32" in graph, f"x/y position not found in graph:\n{graph}"
    # Phase B enable window starts at 11.5
    assert "between(t,11.5," in graph, f"Phase B start window not in graph:\n{graph}"
    # Phase B end: min(3.701, 4.0-1.5) = 2.5 → 11.5 + 2.5 = 14.0
    assert "14.0" in graph, f"Phase B end (14.0) not found in graph:\n{graph}"
    # No setpts on quiz input [7:v]
    import re
    assert not re.search(r"\[7:v\][^;]*setpts", graph), (
        f"Unexpected setpts on quiz input [7:v]:\n{graph}"
    )


# ---------------------------------------------------------------------------
# Task 8: Per-phase speaker overlay (split + PiP for Phase A, full for rest)
# ---------------------------------------------------------------------------

def test_build_filter_complex_speaker_split_and_per_phase_enable():
    """For an outro state at start_s=10.0:
    - Speaker stream is split via `split=2[speaker_main][speaker_to_pip]`
    - speaker_to_pip is scaled with `scale=iw*0.25:-2` (iw, not W — W is undefined in scale)
    - speaker_main has enable= excluding Phase A: `(1-between(t,10.0,11.5))`
    - speaker_pip has enable= covering Phase A: `between(t,10.0,11.5)`
    - speaker_pip is positioned bottom-right: `x=W-w-32:y=H-h-32`
    """
    from smm.compositor.ffmpeg_graph import build_filter_complex, FilterInputs
    from smm.brief import TransitionsConfig
    from smm.overlays.compose_state import StateSpec
    state_specs = [
        StateSpec(kind="halfA", start_s=0.0, end_s=10.0,
                  base="black", contrast="white", adj="bold"),
        StateSpec(kind="outro", start_s=10.0, end_s=14.0,
                  base=None, contrast=None, adj=None),
    ]
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2, -1),
        right_card_idxs=(3, -1),
        caption_idxs=(4, -1),
        models_row_idxs=(5, -1),
        outro_clothes_idxs=(-1, 6),
        outro_quiz_idxs=(-1, 7),
    )
    graph = build_filter_complex(
        state_specs, fi,
        transitions=TransitionsConfig(),
        transition_s=0.6, blur_sigma=24, fps=25,
        phase_a_pip_pct=0.25, phase_b_quiz_pct=0.22, corner_margin_px=32,
        chroma_similarity=0.10, chroma_blend=0.06,
    )
    # Split
    assert "split=2" in graph, f"split=2 not found:\n{graph}"
    # PiP scale — iw (input width), not W (canvas width). ffmpeg's `scale` does
    # not recognize W/H constants; they only work inside `overlay`.
    assert "scale=iw*0.25:-2" in graph, f"PiP scale not found:\n{graph}"
    # speaker_main enable excludes Phase A
    assert "1-between(t,10.0,11.5)" in graph, f"speaker_main exclude window not found:\n{graph}"
    # speaker_pip enable covers Phase A
    assert "between(t,10.0,11.5)" in graph, f"speaker_pip include window not found:\n{graph}"
    # PiP overlay at bottom-right
    assert "overlay=x=W-w-32:y=H-h-32" in graph, f"bottom-right position not found:\n{graph}"


def test_build_filter_complex_no_outro_does_not_split_speaker():
    """For a no-outro brief, the speaker is overlaid once at full size, no split."""
    from smm.compositor.ffmpeg_graph import build_filter_complex, FilterInputs
    from smm.brief import TransitionsConfig
    from smm.overlays.compose_state import StateSpec
    state_specs = [
        StateSpec(kind="halfA", start_s=0.0, end_s=10.0,
                  base="black", contrast="white", adj="bold"),
    ]
    fi = FilterInputs(
        bg_idx=0, speaker_idx=1,
        left_card_idxs=(2,),
        right_card_idxs=(3,),
        caption_idxs=(4,),
        models_row_idxs=(5,),
    )
    graph = build_filter_complex(
        state_specs, fi,
        transitions=TransitionsConfig(),
        transition_s=0.6, blur_sigma=24, fps=25,
    )
    assert "split=2" not in graph, f"unexpected split for no-outro brief:\n{graph}"
    assert "[1:v]overlay=format=auto[withSpk]" in graph, f"expected unconditional speaker overlay:\n{graph}"


# ---------------------------------------------------------------------------
# Task 3: speedup post-process seam
# ---------------------------------------------------------------------------

def _argv_compose(brief, specs, **kw):
    n = len(specs)
    return build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=[Path(f"/tmp/lc_{i}.png") for i in range(n)],
        right_card_overlays=[Path(f"/tmp/rc_{i}.png") for i in range(n)],
        caption_overlays=[Path(f"/tmp/cap_{i}.png") for i in range(n)],
        models_row_overlays=[Path(f"/tmp/mr_{i}.png") for i in range(n)],
        out=Path("/tmp/o.mp4"), transition_s=0.4, blur_sigma=24, fps=25, **kw,
    )


def test_speedup_default_is_byte_identical_noop():
    """speedup=1.0 (default) must not alter argv or filter_complex at all."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    base_cmd, _ = _argv_compose(brief, specs)
    same_cmd, _ = _argv_compose(brief, specs, speedup=1.0)
    assert base_cmd == same_cmd
    fc = base_cmd[base_cmd.index("-filter_complex") + 1]
    assert "setpts=PTS/" not in fc and "atempo=" not in fc
    assert "[voutspd]" not in base_cmd and "[aoutspd]" not in base_cmd


def test_speedup_engaged_sfx_off_appends_video_and_bg_audio_retime():
    """SFX off: audio is raw {bg_idx}:a:0 — must inject an atempo filter."""
    brief = load_brief(FIX / "sample_brief.yaml")
    brief.compositor.sfx.enabled = False
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    cmd, inputs = _argv_compose(brief, specs, speedup=1.5)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert fc.endswith(
        f";[vout]setpts=PTS/1.5[voutspd];[{inputs.bg_idx}:a:0]atempo=1.5[aoutspd]"
    )
    map_idxs = [i for i, t in enumerate(cmd) if t == "-map"]
    assert cmd[map_idxs[0] + 1] == "[voutspd]"
    assert cmd[map_idxs[1] + 1] == "[aoutspd]"


def test_speedup_engaged_sfx_on_retimes_aout():
    """SFX on: [aout] exists — retime it, not the raw bg stream."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    # sfx_paths requires exactly n-1 boundary files (one per state boundary)
    cmd, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=[Path(f"/tmp/lc_{i}.png") for i in range(n)],
        right_card_overlays=[Path(f"/tmp/rc_{i}.png") for i in range(n)],
        caption_overlays=[Path(f"/tmp/cap_{i}.png") for i in range(n)],
        models_row_overlays=[Path(f"/tmp/mr_{i}.png") for i in range(n)],
        out=Path("/tmp/o.mp4"), transition_s=0.4, blur_sigma=24, fps=25,
        sfx_paths=[Path(f"/tmp/s{i}.wav") for i in range(n - 1)], speedup=1.25,
    )
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert fc.endswith(";[vout]setpts=PTS/1.25[voutspd];[aout]atempo=1.25[aoutspd]")
    map_idxs = [i for i, t in enumerate(cmd) if t == "-map"]
    assert cmd[map_idxs[0] + 1] == "[voutspd]"
    assert cmd[map_idxs[1] + 1] == "[aoutspd]"


def test_compose_passes_speedup_to_argv(monkeypatch):
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    fake = _FakeSubprocess()
    import smm.compositor.ffmpeg_graph as fg
    monkeypatch.setattr(fg.subprocess, "run", fake.run)
    fg.compose(
        brief=brief, srt_cues=cues, matted_speaker=Path("/tmp/m.mov"),
        left_card_overlays=[Path(f"/tmp/lc_{i}.png") for i in range(n)],
        right_card_overlays=[Path(f"/tmp/rc_{i}.png") for i in range(n)],
        caption_overlays=[Path(f"/tmp/cap_{i}.png") for i in range(n)],
        models_row_overlays=[Path(f"/tmp/mr_{i}.png") for i in range(n)],
        out=Path("/tmp/o.mp4"), speedup=1.5,
    )
    cmd = fake.calls[0]
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "setpts=PTS/1.5[voutspd]" in fc
