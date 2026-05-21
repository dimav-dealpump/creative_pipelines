"""Format-2 compositor — public surface + constants + filter graph.

WS5 ships compose_reel(): one filter_complex pass that composites the
spliced speaker video, the alpha matte, the WS4 PNG overlays, and burned
captions on cues 4-7 into the final reel.mp4.

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

from smm.format2.compositor import (
    Format2ComposeError,
    NAME_CLIP_SCRIPT,
    PHASE_TIMINGS,
    SPEAKER_PIP_CROP,
)


# ---------------------------------------------------------------------------
# Task 1: constants
# ---------------------------------------------------------------------------

def test_speaker_pip_crop_is_4_int_tuple():
    assert isinstance(SPEAKER_PIP_CROP, tuple)
    assert len(SPEAKER_PIP_CROP) == 4
    for v in SPEAKER_PIP_CROP:
        assert isinstance(v, int) and v >= 0


def test_speaker_pip_crop_aspect_ratio_exact_9_16():
    """Downstream `scale=324:576` and `scale=270:480` both require 9:16 input."""
    _, _, w, h = SPEAKER_PIP_CROP
    assert w * 16 == h * 9, (
        f"SPEAKER_PIP_CROP width:height = {w}:{h} is not exactly 9:16 "
        f"(got {w*16} vs {h*9}). The downstream scale filter does not "
        f"preserve aspect; non-9:16 input distorts the pip."
    )


def test_speaker_pip_crop_fits_inside_canvas():
    x, y, w, h = SPEAKER_PIP_CROP
    assert x + w <= 1080, f"crop right edge {x+w} exceeds canvas 1080"
    assert y + h <= 1920, f"crop bottom edge {y+h} exceeds canvas 1920"


def test_speaker_pip_crop_dims_are_even():
    """libx264 prefers even dimensions; uneven crops can trigger
    'width/height not divisible by 2' encoder warnings."""
    x, y, w, h = SPEAKER_PIP_CROP
    assert w % 2 == 0 and h % 2 == 0, (
        f"crop dimensions ({w},{h}) must be even for libx264"
    )
    assert x % 2 == 0 and y % 2 == 0, (
        f"crop origin ({x},{y}) must be even for libx264"
    )


def test_name_clip_script_has_name_placeholder():
    assert "{name}" in NAME_CLIP_SCRIPT
    rendered = NAME_CLIP_SCRIPT.format(name="Jessica Alba")
    assert "Jessica Alba" in rendered
    assert "summer" in rendered.lower()


def test_format2_compose_error_is_runtime_error():
    assert issubclass(Format2ComposeError, RuntimeError)


def test_phase_timings_has_six_phases():
    assert len(PHASE_TIMINGS) == 6


def test_phase_timings_names_in_order():
    expected = ["collage", "reveal_summer", "reveal_spring",
                "reveal_autumn", "reveal_winter", "fullscreen"]
    assert [p.name for p in PHASE_TIMINGS] == expected


def test_phase_timings_enable_windows_monotonic():
    """Each phase's enable_start <= enable_end and adjacent phases overlap
    by at least 200ms (the crossfade duration).

    Phases that have fade-in AND fade-out margins both extended by CROSSFADE_S
    can overlap by up to 2 × CROSSFADE_S (e.g. reveal_summer → reveal_spring);
    phases where only one side has a margin (e.g. collage → reveal_summer)
    overlap by exactly CROSSFADE_S.  The invariant is:
        CROSSFADE_S <= overlap <= 2 * CROSSFADE_S
    """
    from smm.format2.compositor import CROSSFADE_S

    for p in PHASE_TIMINGS:
        assert p.enable_start <= p.enable_end, p.name
    for prev, curr in zip(PHASE_TIMINGS, PHASE_TIMINGS[1:]):
        # Curr starts BEFORE prev ends — overlap spans the crossfade window.
        if curr.name != "fullscreen":
            overlap = prev.enable_end - curr.enable_start
            assert CROSSFADE_S - 1e-6 <= overlap <= 2 * CROSSFADE_S + 1e-6, (
                f"{prev.name}->{curr.name} overlap = {overlap:.3f} "
                f"(expected {CROSSFADE_S:.2f}..{2*CROSSFADE_S:.2f})"
            )


def test_phase_timings_pip_geometry_consistent_with_overlay_holes():
    """Pip coords must match the WS4 overlay hole positions exactly."""
    from smm.format2.overlays import (
        PIP_HOLE_COLLAGE_X, PIP_HOLE_COLLAGE_Y,
        PIP_HOLE_COLLAGE_W, PIP_HOLE_COLLAGE_H,
        PIP_HOLE_REVEAL_X, PIP_HOLE_REVEAL_Y,
        PIP_HOLE_REVEAL_W, PIP_HOLE_REVEAL_H,
    )
    collage = next(p for p in PHASE_TIMINGS if p.name == "collage")
    assert (collage.pip_x, collage.pip_y) == (PIP_HOLE_COLLAGE_X, PIP_HOLE_COLLAGE_Y)
    assert (collage.pip_scale_w, collage.pip_scale_h) == (PIP_HOLE_COLLAGE_W, PIP_HOLE_COLLAGE_H)
    for season in ("summer", "spring", "autumn", "winter"):
        rev = next(p for p in PHASE_TIMINGS if p.name == f"reveal_{season}")
        assert (rev.pip_x, rev.pip_y) == (PIP_HOLE_REVEAL_X, PIP_HOLE_REVEAL_Y)
        assert (rev.pip_scale_w, rev.pip_scale_h) == (PIP_HOLE_REVEAL_W, PIP_HOLE_REVEAL_H)


def test_phase_timings_fullscreen_has_no_pip():
    full = PHASE_TIMINGS[-1]
    assert full.name == "fullscreen"
    assert full.pip_x is None and full.pip_y is None
    assert full.pip_scale_w is None and full.pip_scale_h is None
    assert full.fade_out_st is None


# ---------------------------------------------------------------------------
# Task 2: drawtext escape helper
# ---------------------------------------------------------------------------

from smm.format2.compositor import _escape_drawtext_text  # noqa: E402


def test_escape_drawtext_plain_text_unchanged():
    assert _escape_drawtext_text("Hello world") == "Hello world"


def test_escape_drawtext_escapes_single_quote():
    # drawtext rule: ' inside a single-quoted text= argument must be written
    # as the four-char sequence \'  (backslash, quote, end-of-quoted-region,
    # quote, start-of-quoted-region). We use the simpler form: replace ' with
    # the unicode right single quotation mark, since the cue text is
    # presentation copy and the typographic apostrophe reads better anyway.
    # If you prefer the literal escape, swap the rule and update this test.
    assert _escape_drawtext_text("don't") == "don’t"


def test_escape_drawtext_escapes_colon():
    assert _escape_drawtext_text("a:b") == "a\\:b"


def test_escape_drawtext_escapes_backslash():
    assert _escape_drawtext_text("a\\b") == "a\\\\b"


def test_escape_drawtext_escapes_percent():
    """drawtext expands %{...} sequences (e.g. %{n} for frame number).
    We escape literal % so user text containing it is shown as-is."""
    assert _escape_drawtext_text("50%") == "50\\%"


def test_escape_drawtext_combination():
    # Real-world worst case: every special char in one string.
    src = "100%: don't \\ go"
    expect = "100\\%\\: don’t \\\\ go"
    assert _escape_drawtext_text(src) == expect


def test_escape_drawtext_handles_empty_string():
    assert _escape_drawtext_text("") == ""


def test_escape_drawtext_template_srt_cues_4_through_7():
    """Sanity: the four cues that get burned in v1 each escape cleanly."""
    cues = [
        "What do you think her real color type is?",
        "Write your guess in the comments.",
        "And if you want to build your style based on your own data,",
        "just take the quick quiz in my bio.",
    ]
    for c in cues:
        out = _escape_drawtext_text(c)
        # These cues contain no ' or : so escaping is a no-op; this is a smoke check that real cue copy passes through cleanly. Apostrophe/colon escaping is covered by the dedicated tests above.
        assert "'" not in out
        assert ":" not in out or "\\:" in out


# ---------------------------------------------------------------------------
# Task 3: filter_complex builder (no captions)
# ---------------------------------------------------------------------------

import os  # noqa: E402
from pathlib import Path  # noqa: E402

from smm.format2.compositor import _build_filter_complex  # noqa: E402


_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm_format2_compositor"


def _read_baseline(name: str) -> str:
    return (_FIXTURE_DIR / name).read_text(encoding="utf-8")


def _maybe_update_baseline(name: str, actual: str) -> None:
    """If UPDATE_SMM_FORMAT2_BASELINES=1, overwrite the baseline file."""
    if os.environ.get("UPDATE_SMM_FORMAT2_BASELINES") == "1":
        path = _FIXTURE_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8")


def test_build_filter_complex_no_captions_matches_baseline():
    """Snapshot of the no-captions filter graph."""
    fc = _build_filter_complex(captions=[])
    _maybe_update_baseline("baseline_filter_graph_no_captions.txt", fc)
    expected = _read_baseline("baseline_filter_graph_no_captions.txt")
    assert fc == expected


def test_build_filter_complex_no_captions_contains_all_phases():
    fc = _build_filter_complex(captions=[])
    # Every phase's enable window appears literally somewhere.
    for phase in PHASE_TIMINGS:
        if phase.name == "fullscreen":
            assert f"gte(t,{phase.enable_start})" in fc, "fullscreen enable missing"
        else:
            tok = f"between(t,{phase.enable_start},{phase.enable_end})"
            assert tok in fc, f"{phase.name} enable window {tok!r} missing"


def test_build_filter_complex_no_captions_has_alphamerge_then_crop():
    fc = _build_filter_complex(captions=[])
    # Order: alphamerge produces [spk_rgba]; crop reads it.
    am_idx = fc.find("alphamerge")
    crop_idx = fc.find("crop=")
    assert 0 <= am_idx < crop_idx, "crop must follow alphamerge in graph order"


def test_build_filter_complex_crop_uses_ffmpeg_whxy_order():
    """ffmpeg crop syntax is crop=w:h:x:y. SPEAKER_PIP_CROP is (x, y, w, h).

    Regression: the graph previously emitted crop={x}:{y}:{w}:{h}, which
    ffmpeg parsed as w=x, h=y → a 378x100 eye-slice scaled up to 324x576,
    producing the garbled, vertically-smeared speaker pip.
    """
    x, y, w, h = SPEAKER_PIP_CROP
    fc = _build_filter_complex(captions=[])
    assert f"crop={w}:{h}:{x}:{y}" in fc, (
        f"expected ffmpeg crop=w:h:x:y i.e. crop={w}:{h}:{x}:{y}"
    )
    assert f"crop={x}:{y}:{w}:{h}" not in fc, (
        "crop must NOT use (x,y,w,h) order — ffmpeg reads crop as w:h:x:y"
    )


def test_reveal_pip_streams_are_split_not_reused():
    """Each reveal phase's pip overlay needs its OWN stream.

    Regression: `[spk_crop]scale=270:480[pip_reveal]` was consumed by all
    four reveal overlays (summer/spring/autumn/winter) and `[spk_crop]` by
    two scales. An ffmpeg filtergraph link connects one output to exactly
    one input, so only the first consumer (summer) got the pip; spring/
    autumn/winter received a dangling input and rendered the speaker's
    ceiling instead of the cut-out. A `split` must fan the stream out.
    """
    import re
    fc = _build_filter_complex(captions=[])
    # The four reveal pip overlays must each reference a DISTINCT input label.
    # (Reveal pip streams are named pip_<season>; pip_collage is the hook.)
    rev_pip_labels = [
        lbl for lbl in re.findall(r"\]\[(pip_[a-z]+)\]overlay", fc)
        if lbl != "pip_collage"
    ]
    assert len(rev_pip_labels) >= 4, rev_pip_labels
    assert len(set(rev_pip_labels)) == len(rev_pip_labels), (
        f"reveal pip input labels reused (need split): {rev_pip_labels}"
    )
    # spk_crop must be split (used once, by the split filter).
    assert "split=" in fc, "spk_crop must be split to feed multiple consumers"
    assert fc.count("[spk_crop]") == 2, (
        "spk_crop must be defined once and consumed exactly once (by split)"
    )
    # No bare reused [pip_reveal] label remains.
    assert fc.count("[pip_reveal]") == 0, "stale shared [pip_reveal] label"


def test_reveal_pip_is_full_recorded_figure():
    """User ask 2026-05-19 (follow-up): show the FULL recorded speaker
    figure in the pip, not a head+torso window.

    The speaker template films head→lap (no legs recorded; thighs sit at
    the bottom edge of the 1920 source). Using the entire frame as the crop
    source means the pip is the complete matted figure the camera captured,
    scaled undistorted into the 270x480 / 324x576 boxes and anchored
    bottom-right with a 40px inset — NO transparent footroom pad.

    Regression (2026-05-19): the crop window MUST still enclose the
    silhouette boundary (transparent margin around the figure). The earlier
    (378,100,324,576) value sat entirely *interior* to the matted figure
    (forehead/eyes only), so the crop discarded every transparent pixel and
    the pip rendered as an opaque rectangle of video instead of a
    background-free cut-out. The full frame trivially satisfies this.
    """
    x, y, w, h = SPEAKER_PIP_CROP
    assert (x, y, w, h) == (0, 0, 1080, 1920), (
        "crop must be the full recorded frame (0,0,1080,1920) so the pip is "
        "the complete head→lap figure the camera captured, not a window"
    )
    # The window must enclose the silhouette boundary (transparent margin
    # around the figure) — it cannot be a tight interior crop like the old
    # (378,100,324,576) which produced an opaque rectangle.
    assert y <= 120, "crop must start at/above the head so the figure is cut out"
    assert w >= 560, "crop must be wide enough for transparent margin around figure"
    rev = next(p for p in PHASE_TIMINGS if p.name == "reveal_summer")
    assert (rev.pip_scale_w, rev.pip_scale_h) == (270, 480), (
        "reveal pip must be the reference 270x480"
    )
    assert (rev.pip_x, rev.pip_y) == (770, 1400), (
        "reveal pip must sit bottom-right with a 40px inset (reference)"
    )
    fc = _build_filter_complex(captions=[])
    assert f"scale={rev.pip_scale_w}:{rev.pip_scale_h}" in fc, (
        "reveal pip must be a plain undistorted scale"
    )
    assert "pad=" not in fc, "no footroom pad in the reference layout"
    assert "color=black@0.0" not in fc, "no transparent footroom pad"
    # Stays bottom-right inside the 1080x1920 canvas with a margin.
    assert 0 < rev.pip_x and rev.pip_x + rev.pip_scale_w <= 1080
    assert 0 < rev.pip_y and rev.pip_y + rev.pip_scale_h <= 1920


def test_global_speedup_125x():
    """User ask: speed the whole reel up 1.25x (video + audio, in sync)."""
    from smm.format2.compositor import SPEED
    assert SPEED == 1.25
    fc = _build_filter_complex(captions=[])
    assert f"setpts=PTS/{SPEED}[v_final]" in fc, "video must be sped via setpts"
    assert f"[0:a]atempo={SPEED}[out_a]" in fc, "audio must be sped via atempo"


def test_winter_reveal_extended_to_align_with_audio():
    """User ask: winter ends too fast — give it ~0.6s more before fullscreen."""
    winter = next(p for p in PHASE_TIMINGS if p.name == "reveal_winter")
    full = next(p for p in PHASE_TIMINGS if p.name == "fullscreen")
    # Winter held ~0.96s before; now ~1.5s+ (visible window).
    assert winter.visible_end - winter.visible_start >= 1.4, (
        f"winter visible window too short: "
        f"{winter.visible_end - winter.visible_start:.2f}s"
    )
    # Fullscreen starts later by ~0.6s (was 11.36 enable / 11.56 visible).
    assert full.enable_start >= 11.9
    assert full.visible_start >= 12.1
    # Enable windows stay monotonic across all phases.
    starts = [p.enable_start for p in PHASE_TIMINGS]
    assert starts == sorted(starts), f"enable_start not monotonic: {starts}"


def test_build_filter_complex_no_captions_pip_scaled_twice():
    fc = _build_filter_complex(captions=[])
    col = next(p for p in PHASE_TIMINGS if p.name == "collage")
    rev = next(p for p in PHASE_TIMINGS if p.name == "reveal_summer")
    assert f"scale={col.pip_scale_w}:{col.pip_scale_h}" in fc, "collage pip missing"
    assert f"scale={rev.pip_scale_w}:{rev.pip_scale_h}" in fc, "reveal pip missing"


def test_build_filter_complex_no_captions_endpoints_terminal_label():
    """Without captions the final video label must still be [v_final]."""
    fc = _build_filter_complex(captions=[])
    assert "[v_final]" in fc
    # And a terminal audio label.
    assert "[out_a]" in fc


# ---------------------------------------------------------------------------
# Task 4: caption layer + full graph snapshot
# ---------------------------------------------------------------------------

from smm.format2.compositor import CaptionCue  # noqa: E402


def _fixture_caption_cues() -> list[CaptionCue]:
    """Cue 4-7 windows from the committed template SRT, escaped via the helper."""
    raw = [
        ("What do you think her real color type is?", 12.58, 14.98),
        ("Write your guess in the comments.", 15.52, 16.92),
        ("And if you want to build your style based on your own data,", 17.90, 20.96),
        ("just take the quick quiz in my bio.", 21.40, 23.42),
    ]
    return [
        CaptionCue(text=_escape_drawtext_text(t), enable_start=s, enable_end=e)
        for t, s, e in raw
    ]


def test_build_filter_complex_with_captions_matches_baseline():
    fc = _build_filter_complex(captions=_fixture_caption_cues())
    _maybe_update_baseline("baseline_filter_graph.txt", fc)
    expected = _read_baseline("baseline_filter_graph.txt")
    assert fc == expected


def test_build_filter_complex_with_captions_terminates_in_v_final():
    fc = _build_filter_complex(captions=_fixture_caption_cues())
    # Last drawtext writes to [v_final]; audio writes to [out_a].
    assert "[v_final]" in fc
    assert "[out_a]" in fc
    # No stray intermediate labels left dangling.
    assert "[vc7]" not in fc, "intermediate caption label leaked"


def test_build_filter_complex_with_captions_renders_typographic_apostrophe():
    """Cue 6 has 'don't'-style apostrophe (actually 'if you want', no apostrophe);
    we verify the escape helper output makes it into the graph for cues that DO
    have apostrophes (none of the v1 cues do — but the contract holds)."""
    cues = [CaptionCue(text=_escape_drawtext_text("don't"), enable_start=1.0, enable_end=2.0)]
    fc = _build_filter_complex(captions=cues)
    assert "don’t" in fc
    assert "don't" not in fc


def test_build_filter_complex_caption_drawtext_args_present():
    from smm.format2.compositor import _wrap_caption_lines, _CAPTION_FONT_SIZE
    cues = _fixture_caption_cues()
    fc = _build_filter_complex(captions=cues)
    # One drawtext per wrapped line; style args repeat per line.
    total_lines = sum(len(_wrap_caption_lines(c.text)) for c in cues)
    assert total_lines > 4, "fixture cues should wrap to more than 4 lines"
    assert fc.count("drawtext=") == total_lines
    assert fc.count("fontcolor=white") == total_lines
    assert fc.count("bordercolor=black:borderw=4") == total_lines
    assert fc.count(f"fontsize={_CAPTION_FONT_SIZE}") == total_lines
    # Reference layout: every line is horizontally centered and the wrapped
    # block is vertically centered on _CAPTION_CENTER_Y (lower-middle), not
    # pinned to the bottom margin.
    from smm.format2.compositor import _CAPTION_CENTER_Y
    assert fc.count(f"x=(w-text_w)/2:y={_CAPTION_CENTER_Y}") == total_lines
    assert "y=h-text_h-200" not in fc, "captions must not be bottom-anchored"


def test_captions_centered_on_reference_band():
    """Reference reel centers the spoken caption at cy≈1356 (lower-middle),
    horizontally centered — not at the bottom margin. A single-line cue must
    render exactly y=_CAPTION_CENTER_Y-text_h/2 (block of 1, zero offset).
    """
    from smm.format2.compositor import _CAPTION_CENTER_Y, _wrap_caption_lines
    assert 1300 <= _CAPTION_CENTER_Y <= 1410, (
        f"caption center {_CAPTION_CENTER_Y} outside reference band"
    )
    one = CaptionCue(text="hi", enable_start=1.0, enable_end=2.0)
    assert len(_wrap_caption_lines(one.text)) == 1
    fc = _build_filter_complex(captions=[one])
    assert f"x=(w-text_w)/2:y={_CAPTION_CENTER_Y}-text_h/2[" in fc, (
        "single-line caption must be centered on _CAPTION_CENTER_Y"
    )


def test_caption_lines_never_exceed_max_width():
    """Regression: long cues must wrap so no line can run off-screen.

    Cue 6 ("And if you want to build your style based on your own data,")
    previously rendered as a single 64px line ~2x the 1080px canvas width,
    clipped hard at both edges. Every wrapped line must respect the budget.
    """
    from smm.format2.compositor import _wrap_caption_lines, _CAPTION_MAX_LINE_CHARS
    for cue in _fixture_caption_cues():
        lines = _wrap_caption_lines(cue.text)
        assert lines, "wrap must produce at least one line"
        for ln in lines:
            # A line may exceed the budget only if it is a single long word.
            assert len(ln) <= _CAPTION_MAX_LINE_CHARS or " " not in ln, (
                f"caption line {ln!r} exceeds {_CAPTION_MAX_LINE_CHARS} chars"
            )


def test_speaker_pip_uses_matte_alpha_cutout():
    """Regression: the pip must be a background-free speaker cut-out.

    `[0:v][1:v]alphamerge` used the matte clip's luma (≈uniform; its RGB is
    the speaker over a decorative bg) as alpha → the pip showed the speaker's
    raw room as an opaque rectangle. The matte's real alpha must be pulled
    with alphaextract first, then applied to the clean spliced speaker.
    """
    fc = _build_filter_complex(captions=[])
    assert "[1:v]alphaextract[matte_a]" in fc
    assert "[0:v][matte_a]alphamerge[spk_rgba]" in fc
    assert "[0:v][1:v]alphamerge" not in fc, (
        "must not alphamerge the raw matte (uses its luma, not its alpha)"
    )


# ---------------------------------------------------------------------------
# Task 5: compose_reel() — argv + ffmpeg + atomic write
# ---------------------------------------------------------------------------

import pytest  # noqa: E402
from unittest import mock  # noqa: E402

from smm.format2.compositor import _probe_duration_s, compose_reel  # noqa: E402


def _make_inputs(tmp_path: Path):
    """Touch synthetic input files so existence checks pass."""
    spliced = tmp_path / "spliced.mp4"
    spliced.write_bytes(b"\x00")
    matte = tmp_path / "matte.mov"
    matte.write_bytes(b"\x00")
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    (overlays / "collage.png").write_bytes(b"\x00")
    for s in ("summer", "spring", "autumn", "winter"):
        (overlays / f"reveal_{s}.png").write_bytes(b"\x00")
    out = tmp_path / "reel.mp4"
    return spliced, matte, overlays, out


def _make_brief():
    """Minimal Format2Brief for compose_reel — only the bits compose_reel touches."""
    from smm.format2.brief import Format2Brief, CelebrityConfig
    return Format2Brief(
        schema_version=1,
        celebrity=CelebrityConfig(name="Test Celeb", photo="/tmp/photo.jpg"),
    )


def _make_srt_cues():
    """7 SRT cues mirroring the committed template (only cues 4-7 burned)."""
    from smm.heygen.srt import SrtCue
    return [
        SrtCue(index=1, start_s=0.000, end_s=3.040, text="Do you know what your color season actually is?"),
        SrtCue(index=2, start_s=3.620, end_s=6.360, text="Here's what Eva Longoria looks like as a summer."),
        SrtCue(index=3, start_s=7.080, end_s=11.560, text="Here's spring, here's autumn, and here's winter."),
        SrtCue(index=4, start_s=12.580, end_s=14.980, text="What do you think her real color type is?"),
        SrtCue(index=5, start_s=15.520, end_s=16.920, text="Write your guess in the comments."),
        SrtCue(index=6, start_s=17.900, end_s=20.960, text="And if you want to build your style based on your own data,"),
        SrtCue(index=7, start_s=21.400, end_s=23.420, text="just take the quick quiz in my bio."),
    ]


def test_compose_reel_returns_resolved_out_path(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace") as replace_mock:
        run_mock.return_value = mock.Mock(returncode=0, stdout="", stderr="")
        # Touch the .tmp output so os.replace has a "source" to move.
        result = compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    assert result == out.resolve()
    replace_mock.assert_called_once()


def test_compose_reel_invokes_ffmpeg_with_seven_inputs(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace"):
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    argv = run_mock.call_args.args[0]
    # Seven -i flags: 0=spliced, 1=matte, 2=collage, 3-6=reveals.
    assert argv.count("-i") == 7
    assert str(spliced) in argv
    assert str(matte) in argv
    assert str(overlays / "collage.png") in argv
    for s in ("summer", "spring", "autumn", "winter"):
        assert str(overlays / f"reveal_{s}.png") in argv


def test_compose_reel_argv_codec_and_duration_args(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace"):
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    argv = run_mock.call_args.args[0]
    # Codec + container + duration assertions.
    assert "-c:v" in argv and argv[argv.index("-c:v") + 1] == "libx264"
    assert "-pix_fmt" in argv and argv[argv.index("-pix_fmt") + 1] == "yuv420p"
    assert "-c:a" in argv and argv[argv.index("-c:a") + 1] == "aac"
    assert "-r" in argv and argv[argv.index("-r") + 1] == "25"
    # Output is the sped-up duration: input / SPEED.
    from smm.format2.compositor import SPEED
    assert "-t" in argv
    assert float(argv[argv.index("-t") + 1]) == pytest.approx(23.88 / SPEED)
    assert "-map" in argv and "[v_final]" in argv and "[out_a]" in argv


def test_compose_reel_writes_to_tmp_then_replaces(tmp_path):
    """Atomic write contract: ffmpeg writes to <out>.tmp; os.replace finalizes."""
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace") as replace_mock:
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    argv = run_mock.call_args.args[0]
    tmp_out = str(out) + ".tmp"
    assert tmp_out == argv[-1], "ffmpeg must write to <out>.tmp"
    src, dst = replace_mock.call_args.args
    assert str(src) == tmp_out
    assert str(dst) == str(out)


def test_compose_reel_only_burns_cues_4_through_7(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace"):
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    fc = next(a for a in run_mock.call_args.args[0] if "alphamerge" in a)
    # Pull only the drawtext caption strings (season names appear as filter
    # *labels* too, so we must not grep the whole graph).
    import re
    caption_text = " ".join(re.findall(r"drawtext=text='([^']*)'", fc))
    # Cues 1-3 must NOT be burned.
    assert "actually" not in caption_text   # cue 1
    assert "Longoria" not in caption_text   # cue 2
    assert "spring" not in caption_text     # cue 3
    # Cues 4-7 each present (distinctive single words; wrap-safe).
    for word in ("type", "guess", "style", "quiz"):
        assert word in caption_text, f"burned cue word {word!r} missing"


def test_compose_reel_loops_png_overlay_inputs(tmp_path):
    """Regression: collage + 4 reveal PNGs must be fed with `-loop 1`.

    A plain `-i image.png` decodes a single frame frozen at PTS 0. The
    reveal phases apply `fade=t=in:st=…:alpha=1`; on a frozen-at-0 frame
    that fade-in keeps alpha at 0 (fully transparent) for the whole reel,
    so the seasonal portraits never draw and the body is solid black.
    `-loop 1` produces a continuous frame stream so the time-based fade
    actually progresses. The speaker video and matte must NOT be looped.
    """
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run") as run_mock, \
         mock.patch("smm.format2.compositor.os.replace"):
        run_mock.return_value = mock.Mock(returncode=0)
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )
    argv = run_mock.call_args.args[0]
    png_idxs = [i for i, a in enumerate(argv)
                if isinstance(a, str) and a.endswith(".png")]
    assert len(png_idxs) == 5, "expected collage + 4 reveal PNG inputs"
    for i in png_idxs:
        assert argv[i - 1] == "-i", f"png at {i} not preceded by -i"
        assert argv[i - 3:i - 1] == ["-loop", "1"], (
            f"png input must be looped: ...{argv[i - 4:i + 1]}"
        )
    # Video/matte must be decoded normally (no -loop).
    sp_i = argv.index(str(spliced))
    assert argv[sp_i - 3:sp_i - 1] != ["-loop", "1"], "spliced must not loop"
    mt_i = argv.index(str(matte))
    assert argv[mt_i - 3:mt_i - 1] != ["-loop", "1"], "matte must not loop"


def test_compose_reel_ffmpeg_failure_raises_format2_compose_error(tmp_path):
    import subprocess as _sub
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    err = _sub.CalledProcessError(returncode=1, cmd=["ffmpeg"], stderr="boom")
    with mock.patch("smm.format2.compositor._probe_duration_s", return_value=23.88), \
         mock.patch("smm.format2.compositor.subprocess.run", side_effect=err), \
         mock.patch("smm.format2.compositor.os.replace") as replace_mock:
        with pytest.raises(Format2ComposeError, match="ffmpeg"):
            compose_reel(
                spliced=spliced, matte=matte, overlays_dir=overlays,
                brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
            )
    replace_mock.assert_not_called()


def test_compose_reel_missing_input_raises(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    spliced.unlink()
    with pytest.raises(Format2ComposeError, match="spliced"):
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )


def test_compose_reel_missing_overlay_png_raises(tmp_path):
    spliced, matte, overlays, out = _make_inputs(tmp_path)
    (overlays / "reveal_autumn.png").unlink()
    with pytest.raises(Format2ComposeError, match="reveal_autumn"):
        compose_reel(
            spliced=spliced, matte=matte, overlays_dir=overlays,
            brief=_make_brief(), srt_cues=_make_srt_cues(), out_path=out,
        )


def test_probe_duration_s_returns_float(tmp_path, monkeypatch):
    """_probe_duration_s wraps ffprobe and returns a float."""
    monkeypatch.setattr(
        "smm.format2.compositor.subprocess.run",
        lambda *a, **kw: mock.Mock(stdout="23.880000\n", returncode=0),
    )
    p = tmp_path / "x.mp4"
    p.write_bytes(b"\x00")
    assert _probe_duration_s(p) == 23.88


# ---------------------------------------------------------------------------
# append_cta (2026-05-20)
# ---------------------------------------------------------------------------

from smm.format2.compositor import (  # noqa: E402
    CTA_CUT_S,
    _build_cta_filter_complex,
    append_cta,
)


def _make_cta_inputs(tmp_path: Path):
    reel = tmp_path / "reel.mp4"
    reel.write_bytes(b"\x00")
    cta = tmp_path / "cta.mp4"
    cta.write_bytes(b"\x00")
    out = tmp_path / "reel_with_cta.mp4"
    return reel, cta, out


def test_cta_cut_s_default_is_14_seconds():
    """The user-facing contract: format-2 keeps its first 14s, then CTA appended."""
    assert CTA_CUT_S == 14.0


def test_build_cta_filter_complex_contains_trim_atrim_concat():
    fc = _build_cta_filter_complex(cut_s=14.0)
    # Trim both A and V of the reel at cut_s.
    assert "trim=end=14.0" in fc
    assert "atrim=end=14.0" in fc
    # Reset PTS on both halves so concat sees a clean baseline.
    assert "setpts=PTS-STARTPTS" in fc
    assert "asetpts=PTS-STARTPTS" in fc
    # Two pairs (v0/a0/v1/a1) concatenated into a single A/V pair.
    assert "concat=n=2:v=1:a=1" in fc
    assert "[v_out]" in fc and "[a_out]" in fc


def test_build_cta_filter_complex_honors_custom_cut_s():
    fc = _build_cta_filter_complex(cut_s=8.5)
    assert "trim=end=8.5" in fc
    assert "atrim=end=8.5" in fc


def test_append_cta_returns_resolved_out_path(tmp_path):
    reel, cta, out = _make_cta_inputs(tmp_path)
    # Reel must be longer than cut_s + 0.1s; cta must be >= 1s.
    durations = {str(reel.resolve()): 19.16, str(cta.resolve()): 5.60}
    with mock.patch(
        "smm.format2.compositor._probe_duration_s",
        side_effect=lambda p: durations[str(Path(p).resolve())],
    ), mock.patch(
        "smm.format2.compositor.subprocess.run"
    ) as run_mock, mock.patch(
        "smm.format2.compositor.os.replace"
    ) as replace_mock:
        run_mock.return_value = mock.Mock(returncode=0, stdout="", stderr="")
        result = append_cta(reel_path=reel, cta_path=cta, out_path=out)
    assert result == out.resolve()
    replace_mock.assert_called_once()


def test_append_cta_argv_has_two_inputs_and_concat_filter(tmp_path):
    reel, cta, out = _make_cta_inputs(tmp_path)
    durations = {str(reel.resolve()): 19.16, str(cta.resolve()): 5.60}
    with mock.patch(
        "smm.format2.compositor._probe_duration_s",
        side_effect=lambda p: durations[str(Path(p).resolve())],
    ), mock.patch(
        "smm.format2.compositor.subprocess.run"
    ) as run_mock, mock.patch(
        "smm.format2.compositor.os.replace"
    ):
        run_mock.return_value = mock.Mock(returncode=0)
        append_cta(reel_path=reel, cta_path=cta, out_path=out)
    argv = run_mock.call_args.args[0]
    assert argv.count("-i") == 2
    assert str(reel) in argv and str(cta) in argv
    # Filter graph carries the concat
    fc_idx = argv.index("-filter_complex")
    assert "concat=n=2:v=1:a=1" in argv[fc_idx + 1]
    # Map the final labels.
    assert "[v_out]" in argv and "[a_out]" in argv
    # Codec params match compose_reel.
    assert "-c:v" in argv and argv[argv.index("-c:v") + 1] == "libx264"
    assert "-c:a" in argv and argv[argv.index("-c:a") + 1] == "aac"
    assert "-r" in argv and argv[argv.index("-r") + 1] == "25"


def test_append_cta_writes_to_tmp_then_replaces(tmp_path):
    """Atomic write contract identical to compose_reel: <out>.tmp + os.replace."""
    reel, cta, out = _make_cta_inputs(tmp_path)
    durations = {str(reel.resolve()): 19.16, str(cta.resolve()): 5.60}
    with mock.patch(
        "smm.format2.compositor._probe_duration_s",
        side_effect=lambda p: durations[str(Path(p).resolve())],
    ), mock.patch(
        "smm.format2.compositor.subprocess.run"
    ) as run_mock, mock.patch(
        "smm.format2.compositor.os.replace"
    ) as replace_mock:
        run_mock.return_value = mock.Mock(returncode=0)
        append_cta(reel_path=reel, cta_path=cta, out_path=out)
    argv = run_mock.call_args.args[0]
    assert argv[-1] == str(out) + ".tmp"
    # `-f mp4` is required because `.mp4.tmp` is not auto-detected (silence_trim
    # hit the same bug; sub-spec 03 fixup).
    assert "-f" in argv and argv[argv.index("-f") + 1] == "mp4"
    src, dst = replace_mock.call_args.args
    assert str(src) == str(out) + ".tmp"
    assert str(dst) == str(out)


def test_append_cta_supports_in_place_overwrite(tmp_path):
    """`reel_path == out_path` must work — orchestrator overwrites the reel."""
    reel, cta, _ = _make_cta_inputs(tmp_path)
    durations = {str(reel.resolve()): 19.16, str(cta.resolve()): 5.60}
    with mock.patch(
        "smm.format2.compositor._probe_duration_s",
        side_effect=lambda p: durations[str(Path(p).resolve())],
    ), mock.patch(
        "smm.format2.compositor.subprocess.run"
    ) as run_mock, mock.patch(
        "smm.format2.compositor.os.replace"
    ):
        run_mock.return_value = mock.Mock(returncode=0)
        result = append_cta(reel_path=reel, cta_path=cta, out_path=reel)
    assert result == reel.resolve()
    # The .tmp buffer is what ffmpeg writes; os.replace moves it onto the input.
    argv = run_mock.call_args.args[0]
    assert argv[-1] == str(reel) + ".tmp"


def test_append_cta_missing_reel_raises(tmp_path):
    _, cta, out = _make_cta_inputs(tmp_path)
    missing = tmp_path / "no_such_reel.mp4"
    with pytest.raises(Format2ComposeError, match="reel does not exist"):
        append_cta(reel_path=missing, cta_path=cta, out_path=out)


def test_append_cta_missing_cta_raises(tmp_path):
    reel, _, out = _make_cta_inputs(tmp_path)
    missing = tmp_path / "no_such_cta.mp4"
    with pytest.raises(Format2ComposeError, match="cta clip does not exist"):
        append_cta(reel_path=reel, cta_path=missing, out_path=out)


def test_append_cta_rejects_reel_shorter_than_cut(tmp_path):
    reel, cta, out = _make_cta_inputs(tmp_path)
    # Reel only 10s — less than the 14s default cut.
    durations = {str(reel.resolve()): 10.0, str(cta.resolve()): 5.60}
    with mock.patch(
        "smm.format2.compositor._probe_duration_s",
        side_effect=lambda p: durations[str(Path(p).resolve())],
    ):
        with pytest.raises(Format2ComposeError, match="shorter than"):
            append_cta(reel_path=reel, cta_path=cta, out_path=out)


def test_append_cta_rejects_tiny_cta(tmp_path):
    reel, cta, out = _make_cta_inputs(tmp_path)
    durations = {str(reel.resolve()): 19.16, str(cta.resolve()): 0.5}
    with mock.patch(
        "smm.format2.compositor._probe_duration_s",
        side_effect=lambda p: durations[str(Path(p).resolve())],
    ):
        with pytest.raises(Format2ComposeError, match="< 1.0s"):
            append_cta(reel_path=reel, cta_path=cta, out_path=out)


def test_append_cta_ffmpeg_failure_raises_format2_compose_error(tmp_path):
    import subprocess as _sub
    reel, cta, out = _make_cta_inputs(tmp_path)
    durations = {str(reel.resolve()): 19.16, str(cta.resolve()): 5.60}
    err = _sub.CalledProcessError(returncode=1, cmd=["ffmpeg"], stderr="boom")
    with mock.patch(
        "smm.format2.compositor._probe_duration_s",
        side_effect=lambda p: durations[str(Path(p).resolve())],
    ), mock.patch(
        "smm.format2.compositor.subprocess.run", side_effect=err
    ), mock.patch(
        "smm.format2.compositor.os.replace"
    ) as replace_mock:
        with pytest.raises(Format2ComposeError, match="append_cta failed"):
            append_cta(reel_path=reel, cta_path=cta, out_path=out)
    replace_mock.assert_not_called()
