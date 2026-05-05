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


def _default_inputs(n: int) -> FilterInputs:
    """Same index assignment that build_compose_argv produces — bg=0, speaker=1, back=2..n+1, front=n+2..2n+1."""
    return FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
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
    out = build_filter_complex(specs, _default_inputs(len(specs)), transition_s=0.4, blur_sigma=24, fps=25)
    expected = (FIX / "expected_filter_complex.txt").read_text().strip()
    assert out.strip() == expected, (
        "filter_complex changed. If intentional, regenerate "
        "tests/fixtures/smm/expected_filter_complex.txt with the new value."
    )


def test_build_filter_complex_includes_bg_and_speaker():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, _default_inputs(len(specs)), transition_s=0.4, blur_sigma=24, fps=25)
    assert "[0:v]gblur=sigma=24" in out
    assert "[1:v]overlay=format=auto[withSpk]" in out


def test_build_filter_complex_state_count_matches():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(specs, _default_inputs(len(specs)), transition_s=0.4, blur_sigma=24, fps=25)
    n = len(specs)
    # one back-overlay setpts node per state, one front-overlay setpts node per state
    assert out.count(",setpts=PTS+") == 2 * n


def test_build_filter_complex_empty_state_specs_raises():
    with pytest.raises(ValueError, match="empty"):
        build_filter_complex([], _default_inputs(0), transition_s=0.4, blur_sigma=24, fps=25)


def test_build_compose_argv_snapshot():
    """Verify ffmpeg argv structure (excluding the filter_complex string,
    which is snapshot-tested elsewhere)."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    back = [Path(f"/tmp/back_{i}.png") for i in range(len(specs))]
    front = [Path(f"/tmp/front_{i}.png") for i in range(len(specs))]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        back_overlays=back, front_overlays=front,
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
    assert inputs.back_idxs == (2, 3, 4, 5)   # 4 states in sample_brief
    assert inputs.front_idxs == (6, 7, 8, 9)


def test_build_compose_argv_overlay_count_mismatch_raises():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    with pytest.raises(ValueError, match="overlay count mismatch"):
        build_compose_argv(
            brief=brief, state_specs=specs,
            matted_speaker=Path("/tmp/m.mov"),
            back_overlays=[Path("/tmp/back_0.png")],  # too few
            front_overlays=[Path(f"/tmp/front_{i}.png") for i in range(len(specs))],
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
    # Mismatched: 2 back but only 1 state → should raise
    bad_inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + len(specs) + 1)),   # one too many
        front_idxs=tuple(range(2 + len(specs) + 1, 2 + 2 * len(specs) + 1)),
    )
    with pytest.raises(ValueError, match="input-index map mismatch"):
        build_filter_complex(specs, bad_inputs)


def test_filter_inputs_rejects_negative_index():
    with pytest.raises(ValueError, match="non-negative"):
        FilterInputs(bg_idx=0, speaker_idx=1,
                     back_idxs=(-1, 3, 4, 5), front_idxs=(6, 7, 8, 9))


def test_filter_inputs_rejects_duplicate_indices():
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(bg_idx=0, speaker_idx=1,
                     back_idxs=(2, 2, 4, 5), front_idxs=(6, 7, 8, 9))


def test_filter_inputs_rejects_speaker_eq_bg():
    """bg and speaker must be distinct (otherwise they collide as the same -i)."""
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(bg_idx=0, speaker_idx=0,
                     back_idxs=(2, 3, 4, 5), front_idxs=(6, 7, 8, 9))


def test_filter_inputs_rejects_bool_index():
    """bool is technically int subclass; explicitly reject."""
    with pytest.raises(TypeError, match="int"):
        FilterInputs(bg_idx=True, speaker_idx=1,
                     back_idxs=(2, 3, 4, 5), front_idxs=(6, 7, 8, 9))


def test_filter_inputs_accepts_valid_layout():
    """Sanity: the canonical bg=0, speaker=1, back=2..5, front=6..9 is accepted."""
    fi = FilterInputs(bg_idx=0, speaker_idx=1,
                      back_idxs=(2, 3, 4, 5), front_idxs=(6, 7, 8, 9))
    assert fi.bg_idx == 0
    assert fi.back_idxs == (2, 3, 4, 5)


def test_build_compose_argv_passes_transition_s_through_to_filter_complex():
    """transition_s set in the brief must reach build_filter_complex (and thus the encode)."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    back = [Path(f"/tmp/back_{i}.png") for i in range(len(specs))]
    front = [Path(f"/tmp/front_{i}.png") for i in range(len(specs))]
    cmd_default, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        back_overlays=back, front_overlays=front,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    cmd_long, _ = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        back_overlays=back, front_overlays=front,
        out=Path("/tmp/o.mp4"),
        transition_s=0.7, blur_sigma=24, fps=25,
    )
    fc_default = cmd_default[cmd_default.index("-filter_complex") + 1]
    fc_long = cmd_long[cmd_long.index("-filter_complex") + 1]
    # The fade duration should appear in the filter graph differently:
    assert "d=0.4" in fc_default and "d=0.4" not in fc_long
    assert "d=0.7" in fc_long and "d=0.7" not in fc_default


def test_filter_inputs_sfx_idxs_default_empty():
    fi = FilterInputs(bg_idx=0, speaker_idx=1,
                      back_idxs=(2, 3), front_idxs=(4, 5))
    assert fi.sfx_idxs == ()


def test_filter_inputs_accepts_sfx_idxs():
    fi = FilterInputs(bg_idx=0, speaker_idx=1,
                      back_idxs=(2, 3), front_idxs=(4, 5),
                      sfx_idxs=(6, 7))
    assert fi.sfx_idxs == (6, 7)


def test_filter_inputs_rejects_sfx_idx_collision_with_bg():
    with pytest.raises(ValueError, match="duplicate"):
        FilterInputs(bg_idx=0, speaker_idx=1,
                     back_idxs=(2, 3), front_idxs=(4, 5),
                     sfx_idxs=(0,))   # collides with bg


def test_filter_inputs_rejects_negative_sfx_idx():
    with pytest.raises(ValueError, match="non-negative"):
        FilterInputs(bg_idx=0, speaker_idx=1,
                     back_idxs=(2, 3), front_idxs=(4, 5),
                     sfx_idxs=(-1,))


def test_compositor_error_is_runtime_error():
    from smm.compositor.ffmpeg_graph import CompositorError
    assert issubclass(CompositorError, RuntimeError)


def test_build_filter_complex_no_sfx_omits_audio_chain():
    """sfx_idxs=() → no [aout], no adelay, no amix nodes."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    out = build_filter_complex(
        specs, _default_inputs(len(specs)),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    assert "adelay" not in out
    assert "amix" not in out
    assert "[aout]" not in out


def test_build_filter_complex_with_sfx_emits_audio_chain():
    """sfx_idxs non-empty → adelay + amix + [aout] nodes appear."""
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
        sfx_idxs=tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1))),  # one per boundary
    )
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
    n = len(specs)
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
        sfx_idxs=tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1))),
    )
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
        back_idxs=(2, 3), front_idxs=(4, 5),
        sfx_idxs=(6,),  # 1 boundary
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
    bad_inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
        sfx_idxs=(99,),   # 1 sfx but n-1 == 3 boundaries expected
    )
    with pytest.raises(ValueError, match="sfx_idxs count"):
        build_filter_complex(specs, bad_inputs)


def test_build_filter_complex_sfx_snapshot():
    brief = load_brief(FIX / "sample_brief.yaml")
    cues = parse_srt(FIX / "full_sample.srt")
    specs = brief_to_state_specs(brief, cues)
    n = len(specs)
    inputs = FilterInputs(
        bg_idx=0, speaker_idx=1,
        back_idxs=tuple(range(2, 2 + n)),
        front_idxs=tuple(range(2 + n, 2 + 2 * n)),
        sfx_idxs=tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1))),
    )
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
    back = [Path(f"/tmp/back_{i}.png") for i in range(len(specs))]
    front = [Path(f"/tmp/front_{i}.png") for i in range(len(specs))]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        back_overlays=back, front_overlays=front,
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
    back = [Path(f"/tmp/back_{i}.png") for i in range(n)]
    front = [Path(f"/tmp/front_{i}.png") for i in range(n)]
    sfx_paths = [Path(f"/tmp/whoosh_{i}.mp3") for i in range(n - 1)]
    cmd, inputs = build_compose_argv(
        brief=brief, state_specs=specs,
        matted_speaker=Path("/tmp/m.mov"),
        back_overlays=back, front_overlays=front,
        sfx_paths=sfx_paths, sfx_volume_db=-10.0,
        out=Path("/tmp/o.mp4"),
        transition_s=0.4, blur_sigma=24, fps=25,
    )
    # sfx inputs registered after front overlays
    assert inputs.sfx_idxs == tuple(range(2 + 2 * n, 2 + 2 * n + (n - 1)))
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
    back = [Path(f"/tmp/back_{i}.png") for i in range(n)]
    front = [Path(f"/tmp/front_{i}.png") for i in range(n)]
    with pytest.raises(ValueError, match="sfx_paths count"):
        build_compose_argv(
            brief=brief, state_specs=specs,
            matted_speaker=Path("/tmp/m.mov"),
            back_overlays=back, front_overlays=front,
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

    fg.compose(
        brief=brief, srt_cues=cues,
        matted_speaker=tmp_path / "m.mov",
        back_overlays=[tmp_path / f"back_{i}.png" for i in range(4)],
        front_overlays=[tmp_path / f"front_{i}.png" for i in range(4)],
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

    fg.compose(
        brief=brief, srt_cues=cues,
        matted_speaker=tmp_path / "m.mov",
        back_overlays=[tmp_path / f"back_{i}.png" for i in range(4)],
        front_overlays=[tmp_path / f"front_{i}.png" for i in range(4)],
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

    with pytest.raises(CompositorError, match="SFX"):
        fg.compose(
            brief=brief, srt_cues=cues,
            matted_speaker=tmp_path / "m.mov",
            back_overlays=[tmp_path / f"back_{i}.png" for i in range(4)],
            front_overlays=[tmp_path / f"front_{i}.png" for i in range(4)],
            out=tmp_path / "o.mp4",
        )
    assert fake_subproc.calls == [], "ffmpeg invoked despite SFX failure"
