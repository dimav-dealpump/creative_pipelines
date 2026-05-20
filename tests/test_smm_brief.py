from pathlib import Path

import pytest
from PIL import Image

from smm.brief import (
    Brief, Segment, Half, Source, HeygenConfig, SourceArtifacts,
    CompositorConfig, OutroTemplateConfig, ModelRowConfig, TransitionsConfig, SfxConfig,
    Outro, BriefValidationError, load_brief, save_brief, validate_brief,
)
from smm.pantone import load_palette
from smm.heygen.srt import parse_srt

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm"


# ---------------------------------------------------------------------------
# Helpers for building minimal valid briefs in tests
# ---------------------------------------------------------------------------

def _make_source() -> Source:
    return Source(
        script="test",
        heygen=HeygenConfig(avatar_id="a", voice_id="v"),
        artifacts=SourceArtifacts(
            video_path="assets/full_sample.mp4",
            srt_path=str(FIXTURE_DIR / "full_sample.srt"),
            duration_s=33.802,
        ),
    )


def _make_segment(cue_range: list) -> Segment:
    return Segment(
        cue_range=cue_range,
        base="red",
        halves=[
            Half(contrast="black", adj="bold"),
            Half(contrast="cream", adj="elegant"),
        ],
    )


def _make_brief_with_outro(**outro_kwargs) -> Brief:
    """Brief with two single-cue segments and an outro."""
    return Brief(
        schema_version=1,
        source=_make_source(),
        segments=[_make_segment([1, 1]), _make_segment([2, 2])],
        outro=Outro(
            cue_range=outro_kwargs.get("cue_range", [7, 8]),
            text=outro_kwargs.get("text", "FIND YOUR STYLE"),
            cta_subtitle=outro_kwargs.get("cta_subtitle", 'COMMENT  "QUIZ"  →  BIO'),
        ),
    )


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
    with pytest.warns(UserWarning):  # fixture only covers cues 1-2 of 8; gap is expected
        validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_unknown_base_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].base = "zznotacolor"
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "zznotacolor" in str(exc.value)


def test_validate_brief_unknown_contrast_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].halves[0].contrast = "zznotacolor"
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
    b.segments[1].cue_range = [1, 1]   # same cue as segment 0 → overlap
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "overlap" in str(exc.value).lower()


def test_validate_brief_accepts_single_half_segment():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].halves = [b.segments[0].halves[0]]  # collapse to length 1
    # Should not raise — single-half segments are valid (one contrast per cue).
    validate_brief(b, palette=load_palette(),
                   srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_rejects_empty_halves():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.segments[0].halves = []
    with pytest.raises(BriefValidationError) as exc:
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
    assert "halves" in str(exc.value).lower()


def test_validate_brief_rejects_three_halves():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    h = b.segments[0].halves[0]
    b.segments[0].halves = [h, h, h]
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
    b.outro = Outro(cue_range=[2, 3], text="thanks",
                    cta_subtitle='COMMENT  "QUIZ"  →  BIO')  # overlaps seg 1 (cue range 2..2)
    with pytest.raises(BriefValidationError, match="outro"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


# ---------------------------------------------------------------------------
# New tests (Task 1: brief schema hardening)
# ---------------------------------------------------------------------------

def test_validate_brief_accepts_multi_cue_segment():
    """Multi-cue segments are valid (2026-05-12): a compound statement
    spanning several SRT cues renders as one image set with two halves.
    Replaced the v1 single-cue test."""
    b = Brief(
        schema_version=1,
        source=_make_source(),
        segments=[_make_segment([1, 2])],
    )
    # Should not raise; uncovered-cues warning is expected (covers cues 1-2 of 8).
    with pytest.warns(UserWarning, match="uncovered"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_rejects_inverted_cue_range():
    """Inverted cue_range (start > end) is always invalid."""
    b = Brief(
        schema_version=1,
        source=_make_source(),
        segments=[_make_segment([2, 1])],
    )
    with pytest.raises(BriefValidationError, match="inverted"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_accepts_multi_cue_outro(tmp_path):
    """Outro is allowed to span multiple cues — [7, 8] must not raise."""
    clothes = tmp_path / "clothes.mp4"
    clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"
    quiz.write_bytes(b"x")
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path=str(clothes),
        quiz_clip_path=str(quiz),
    )
    # Should not raise; uncovered-cues warning is expected (brief covers cues 1-2 + outro 7-8)
    with pytest.warns(UserWarning):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_rejects_float_cue_range():
    """Float entries in cue_range must raise."""
    b = Brief(
        schema_version=1,
        source=_make_source(),
        segments=[_make_segment([1.0, 1.0])],
    )
    with pytest.raises(BriefValidationError, match="int"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_rejects_bool_cue_range():
    """bool is a subclass of int but must be rejected (True == 1, False == 0)."""
    b = Brief(
        schema_version=1,
        source=_make_source(),
        segments=[_make_segment([True, False])],
    )
    with pytest.raises(BriefValidationError, match="int"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_rejects_empty_outro_text():
    b = _make_brief_with_outro(text="   ")
    with pytest.warns(UserWarning), pytest.raises(BriefValidationError, match="text"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_rejects_empty_cta_subtitle():
    b = _make_brief_with_outro(cta_subtitle="")
    with pytest.warns(UserWarning), pytest.raises(BriefValidationError, match="cta_subtitle"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_rejects_overlong_outro_text():
    b = _make_brief_with_outro(text="X" * 41)
    with pytest.warns(UserWarning), pytest.raises(BriefValidationError, match="too long"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_warns_on_uncovered_cues():
    """A brief that skips cue 3 in the middle should emit a UserWarning."""
    # segments cover cues 1,2 and 4,5; cue 3 is uncovered
    b = Brief(
        schema_version=1,
        source=_make_source(),
        segments=[
            _make_segment([1, 1]),
            _make_segment([2, 2]),
            _make_segment([4, 4]),
            _make_segment([5, 5]),
        ],
    )
    with pytest.warns(UserWarning, match="uncovered"):
        validate_brief(b, palette=load_palette(),
                       srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_compositor_transition_s_default():
    """CompositorConfig.transition_s defaults to 0.6 when not specified."""
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    assert b.compositor.transition_s == 0.6


def test_compositor_transition_s_override(tmp_path):
    """CompositorConfig.transition_s can be set to a custom value."""
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.transition_s = 0.7
    out = tmp_path / "brief.yaml"
    save_brief(b, out)
    b2 = load_brief(out)
    assert b2.compositor.transition_s == 0.7


def test_validate_brief_rejects_overlong_cta_subtitle():
    """cta_subtitle over _MAX_CTA_SUBTITLE_LEN (60) must raise."""
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    b = _make_brief_with_outro(cta_subtitle="x" * 61)
    with pytest.warns(UserWarning), pytest.raises(BriefValidationError, match="cta_subtitle too long"):
        validate_brief(b, palette=load_palette(), srt_cues=cues)


def test_validate_brief_rejects_outro_bool_cue_range():
    """bool entries in outro cue_range must be rejected (parity with segment check)."""
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    b = _make_brief_with_outro(cue_range=[True, False])
    # Note: the type-check fires before the uncovered-cues warning, so no UserWarning here
    with pytest.raises(BriefValidationError, match="cue_range entries must be int"):
        validate_brief(b, palette=load_palette(), srt_cues=cues)


def test_validate_brief_rejects_empty_adj():
    """Half.adj must be non-empty (LLM extractor must emit valid adjectives)."""
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    palette = load_palette()
    brief = _make_brief_with_outro()
    brief.segments[0].halves[0] = Half(contrast="black", adj="")
    # adj validation fires in the per-segment loop, before the coverage-warning
    # block — no UserWarning is emitted
    with pytest.raises(BriefValidationError, match="adj must be a non-empty"):
        validate_brief(brief, palette=palette, srt_cues=cues)


def test_validate_brief_rejects_whitespace_only_adj():
    """Half.adj of only whitespace is also rejected."""
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    palette = load_palette()
    brief = _make_brief_with_outro()
    brief.segments[0].halves[0] = Half(contrast="black", adj="   ")
    # adj validation fires in the per-segment loop, before the coverage-warning
    # block — no UserWarning is emitted
    with pytest.raises(BriefValidationError, match="adj must be a non-empty"):
        validate_brief(brief, palette=palette, srt_cues=cues)


def test_model_row_config_defaults_match_spec():
    """Big-centered profile (2026-05-06): slot 690×1050, overlap 0.7235, y_offset -210.
    Picked via scripts/render_size_variants.py."""
    cfg = ModelRowConfig()
    assert cfg.slot_w == 690
    assert cfg.slot_h == 1050
    assert cfg.overlap == 0.7235
    assert cfg.y_offset == -210


def test_palette_includes_demo_run_vocabulary():
    """FB1: Palette must cover the avatar's actual vocabulary.

    Without these entries, the LLM extractor silently substitutes (caramel→brown,
    beige→cream, olive→???) so brief.yaml lies about what the audio says. The
    full demo-run vocabulary is the floor; additional curated colors are fine.
    """
    palette = load_palette()
    required = {
        "caramel", "beige", "olive", "mustard", "chocolate", "blush", "tan",
        "sage", "coral", "teal", "mint", "charcoal", "peach", "lavender",
        "mauve", "rust", "terracotta",
    }
    missing = required - set(palette)
    assert not missing, f"palette missing FB1 entries: {sorted(missing)}"


def test_palette_hex_codes_are_well_formed():
    """Every palette entry maps to a lowercase '#rrggbb' string with valid hex digits.

    Without the int(..., 16) check the assertion would accept malformed values
    like '#zzzzzz' as long as len == 7 — the test name implies a stronger
    contract than that.
    """
    import re
    palette = load_palette()
    pattern = re.compile(r"^#[0-9a-f]{6}$")
    bad = {k: palette[k] for k in palette if not pattern.fullmatch(palette[k])}
    assert not bad, f"palette entries with malformed hex: {bad}"


def test_brief_parses_model_pool_size_with_default():
    """FB3: CompositorConfig.model_pool_size parses (and defaults to 12 if absent)."""
    from smm.brief import CompositorConfig, _brief_from_dict
    cfg = CompositorConfig()
    assert cfg.model_pool_size == 12

    # YAML round-trip: explicit value preserved
    import yaml
    minimal_yaml = """
schema_version: 1
source:
  script: hi
  heygen: {avatar_id: a, voice_id: v}
  artifacts: {video_path: x.mp4, srt_path: x.srt, duration_s: 10.0}
segments:
  - cue_range: [1, 1]
    base: red
    halves:
      - {contrast: black, adj: bold}
      - {contrast: cream, adj: elegant}
compositor:
  model_pool_size: 8
"""
    brief = _brief_from_dict(yaml.safe_load(minimal_yaml))
    assert brief.compositor.model_pool_size == 8


def test_brief_parses_heygen_speed_with_default():
    """FB2: Source.heygen.speed defaults to 1.0; explicit value round-trips."""
    from smm.brief import HeygenConfig, _brief_from_dict
    cfg = HeygenConfig(avatar_id="a", voice_id="v")
    assert cfg.speed == 1.0

    import yaml
    minimal = """
schema_version: 1
source:
  script: hi
  heygen: {avatar_id: a, voice_id: v, speed: 1.15}
  artifacts: {video_path: x.mp4, srt_path: x.srt, duration_s: 10.0}
segments:
  - cue_range: [1, 1]
    base: red
    halves:
      - {contrast: black, adj: bold}
      - {contrast: cream, adj: elegant}
"""
    brief = _brief_from_dict(yaml.safe_load(minimal))
    assert brief.source.heygen.speed == 1.15


def test_brief_parses_trim_audio_speedup_with_default():
    """FB2: TrimConfig.audio_speedup defaults to 1.0; explicit value round-trips."""
    from smm.brief import TrimConfig, _brief_from_dict
    cfg = TrimConfig()
    assert cfg.audio_speedup == 1.0

    import yaml
    minimal = """
schema_version: 1
source:
  script: hi
  heygen: {avatar_id: a, voice_id: v}
  artifacts: {video_path: x.mp4, srt_path: x.srt, duration_s: 10.0}
segments:
  - cue_range: [1, 1]
    base: red
    halves:
      - {contrast: black, adj: bold}
      - {contrast: cream, adj: elegant}
trim:
  applied: true
  silence_threshold_db: -30.0
  silence_min_s: 0.4
  removed_total_s: 1.5
  audio_speedup: 1.15
"""
    brief = _brief_from_dict(yaml.safe_load(minimal))
    assert brief.trim is not None and brief.trim.audio_speedup == 1.15


# ---------------------------------------------------------------------------
# FB6 T1: per-element TransitionsConfig fields + validation
# ---------------------------------------------------------------------------

def test_transitions_config_per_element_defaults():
    from smm.brief import TransitionsConfig
    cfg = TransitionsConfig()
    assert cfg.left_card == "alpha_fade"
    assert cfg.right_card == "alpha_fade"
    assert cfg.model_row == "alpha_fade"
    assert cfg.caption == "alpha_fade"
    assert cfg.segment_boundary == "alpha_fade"


def test_transitions_config_drops_unused_default_field():
    """The pre-FB6 `default` field was informational-only; FB6 removes it."""
    import dataclasses
    from smm.brief import TransitionsConfig
    field_names = {f.name for f in dataclasses.fields(TransitionsConfig)}
    assert "default" not in field_names
    assert field_names == {
        "left_card", "right_card", "model_row", "caption", "segment_boundary",
    }


@pytest.mark.parametrize(
    "field_name", ["left_card", "right_card", "model_row", "caption", "segment_boundary"],
)
def test_validate_brief_rejects_unknown_transition_value(field_name, tmp_path):
    """Each transition field rejects values outside the supported set."""
    src = (FIXTURE_DIR / "sample_brief.yaml").read_text()
    # Replace the existing compositor.transitions block with one that has
    # an invalid value for `field_name`.
    block = "compositor:\n  transitions:\n    " + field_name + ": flip_world\n  sfx: { enabled: false }\n"
    src = src.split("compositor:")[0] + block
    p = tmp_path / "bad.yaml"
    p.write_text(src)

    brief = load_brief(p)
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    palette = load_palette()
    with pytest.raises(BriefValidationError, match=field_name):
        validate_brief(brief, palette=palette, srt_cues=cues)


def test_validate_brief_accepts_all_supported_transition_kinds(tmp_path):
    """All four supported names plus alpha_fade pass validation."""
    src = (FIXTURE_DIR / "sample_brief.yaml").read_text()
    block = (
        "compositor:\n  transitions:\n"
        "    left_card: slide_left\n"
        "    right_card: slide_right\n"
        "    model_row: slide_down\n"
        "    caption: alpha_fade\n"
        "    segment_boundary: alpha_fade\n"
        "  sfx: { enabled: false }\n"
    )
    src = src.split("compositor:")[0] + block
    p = tmp_path / "ok.yaml"
    p.write_text(src)

    brief = load_brief(p)
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    palette = load_palette()
    validate_brief(brief, palette=palette, srt_cues=cues)  # must not raise


# ---------------------------------------------------------------------------
# OutroTemplateConfig schema + CompositorConfig.outro_template wiring
# ---------------------------------------------------------------------------

def test_outro_template_config_defaults_when_omitted(tmp_path):
    """When 'compositor.outro_template' is omitted from yaml, OutroTemplateConfig
    has None clip paths and the documented numeric defaults."""
    from smm.brief import load_brief
    brief_yaml = """
schema_version: 1
source:
  script: "hi"
  heygen: {avatar_id: "a", voice_id: "v"}
  artifacts: {video_path: "/tmp/v.mp4", srt_path: "/tmp/v.srt", duration_s: 10.0}
segments: []
compositor: {}
"""
    p = tmp_path / "brief.yaml"
    p.write_text(brief_yaml)
    brief = load_brief(str(p))
    ot = brief.compositor.outro_template
    assert ot is not None  # field has a default factory
    assert ot.clothes_clip_path is None
    assert ot.quiz_clip_path is None
    assert ot.phase_a_pip_pct == 0.50
    assert ot.phase_b_quiz_pct == 0.44
    assert ot.corner_margin_px == 32
    assert ot.chroma_similarity == 0.10
    assert ot.chroma_blend == 0.06


def test_outro_template_config_loads_explicit_values(tmp_path):
    """Explicit outro_template block in yaml overrides defaults."""
    from smm.brief import load_brief
    brief_yaml = """
schema_version: 1
source:
  script: "hi"
  heygen: {avatar_id: "a", voice_id: "v"}
  artifacts: {video_path: "/tmp/v.mp4", srt_path: "/tmp/v.srt", duration_s: 10.0}
segments: []
compositor:
  outro_template:
    clothes_clip_path: "/some/clothes.mp4"
    quiz_clip_path: "/some/quiz.mp4"
    phase_a_pip_pct: 0.30
    phase_b_quiz_pct: 0.25
    corner_margin_px: 48
    chroma_similarity: 0.12
    chroma_blend: 0.08
"""
    p = tmp_path / "brief.yaml"
    p.write_text(brief_yaml)
    brief = load_brief(str(p))
    ot = brief.compositor.outro_template
    assert ot.clothes_clip_path == "/some/clothes.mp4"
    assert ot.quiz_clip_path == "/some/quiz.mp4"
    assert ot.phase_a_pip_pct == 0.30
    assert ot.phase_b_quiz_pct == 0.25
    assert ot.corner_margin_px == 48
    assert ot.chroma_similarity == 0.12
    assert ot.chroma_blend == 0.08


# ---------------------------------------------------------------------------
# Task 2: outro_template validation (replaces FB7 endcard validation block)
# ---------------------------------------------------------------------------

def test_validate_brief_requires_outro_template_clip_paths_when_outro_present():
    """Outro present but outro_template.clothes_clip_path is None → BriefValidationError."""
    b = _make_brief_with_outro(cue_range=[7, 8])
    # outro_template defaults have clothes_clip_path=None, quiz_clip_path=None
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.raises(BriefValidationError, match="clothes_clip_path"):
        with pytest.warns(UserWarning):  # cue-coverage warning is expected
            validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_requires_outro_template_files_to_exist(tmp_path):
    """clothes_clip_path / quiz_clip_path must resolve to actual files."""
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path="/nope/does_not_exist.mp4",
        quiz_clip_path=str(tmp_path / "exists.mp4"),
    )
    (tmp_path / "exists.mp4").write_bytes(b"x")
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.raises(BriefValidationError, match="does not resolve to a file"):
        with pytest.warns(UserWarning):
            validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_pct_bounds(tmp_path):
    """phase_a_pip_pct and phase_b_quiz_pct must be in (0, 1]."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")  # existence-only; ffprobe-readability not validated here

    def _make(**kwargs):
        b = _make_brief_with_outro(cue_range=[7, 8])
        b.compositor.outro_template = OutroTemplateConfig(
            clothes_clip_path=str(clip),
            quiz_clip_path=str(clip),
            **kwargs,
        )
        return b

    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.raises(BriefValidationError, match="phase_a_pip_pct"):
        with pytest.warns(UserWarning):
            validate_brief(_make(phase_a_pip_pct=0.0),
                           palette=palette, srt_cues=cues)
    with pytest.raises(BriefValidationError, match="phase_b_quiz_pct"):
        with pytest.warns(UserWarning):
            validate_brief(_make(phase_b_quiz_pct=1.5),
                           palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_corner_margin_must_be_non_negative(tmp_path):
    """corner_margin_px must be a non-negative int."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path=str(clip),
        quiz_clip_path=str(clip),
        corner_margin_px=-5,
    )
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.raises(BriefValidationError, match="corner_margin_px"):
        with pytest.warns(UserWarning):
            validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_valid_passes(tmp_path):
    """All outro_template fields valid + clip files exist → no error."""
    clothes = tmp_path / "clothes.mp4"
    clothes.write_bytes(b"x")
    quiz = tmp_path / "quiz.mp4"
    quiz.write_bytes(b"x")
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path=str(clothes),
        quiz_clip_path=str(quiz),
    )
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.warns(UserWarning):  # cue-coverage warning is expected
        validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_ignored_without_outro():
    """outro_template block on a brief with outro=None must NOT raise."""
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.outro = None
    # Set invalid clip paths — but with outro=None, these should be ignored
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path="/nope/does_not_exist.mp4",
        quiz_clip_path="/also/missing.mp4",
    )
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.warns(UserWarning):  # cue-coverage warning still fires; outro_template check skipped
        validate_brief(b, palette=palette, srt_cues=cues)  # must not raise


def test_validate_brief_quiz_clip_path_none_with_clothes_set_raises(tmp_path):
    """clothes_clip_path set but quiz_clip_path=None → the quiz-specific raise fires."""
    clothes = tmp_path / "clothes.mp4"
    clothes.write_bytes(b"x")
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path=str(clothes),
        quiz_clip_path=None,
    )
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.raises(BriefValidationError, match="quiz_clip_path"):
        with pytest.warns(UserWarning):
            validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_rejects_bool_pct(tmp_path):
    """phase_a_pip_pct=True technically equals 1.0 but is rejected per project convention."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path=str(clip),
        quiz_clip_path=str(clip),
        phase_a_pip_pct=True,  # type: ignore[arg-type]
    )
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.raises(BriefValidationError, match="phase_a_pip_pct"):
        with pytest.warns(UserWarning):
            validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_rejects_bool_corner_margin(tmp_path):
    """corner_margin_px=True is int (True==1) but rejected per project convention."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    b = _make_brief_with_outro(cue_range=[7, 8])
    b.compositor.outro_template = OutroTemplateConfig(
        clothes_clip_path=str(clip),
        quiz_clip_path=str(clip),
        corner_margin_px=True,  # type: ignore[arg-type]
    )
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    with pytest.raises(BriefValidationError, match="corner_margin_px"):
        with pytest.warns(UserWarning):
            validate_brief(b, palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_chroma_similarity_bounds(tmp_path):
    """chroma_similarity must be in [0.01, 1.0]; out-of-range values raise."""
    clip = tmp_path / "clip.mp4"; clip.write_bytes(b"x")
    def _make(sim):
        b = _make_brief_with_outro(cue_range=[7, 8])
        b.compositor.outro_template = OutroTemplateConfig(
            clothes_clip_path=str(clip), quiz_clip_path=str(clip),
            chroma_similarity=sim,
        )
        return b
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(BriefValidationError, match="chroma_similarity"):
            with pytest.warns(UserWarning):
                validate_brief(_make(bad), palette=palette, srt_cues=cues)


def test_validate_brief_outro_template_chroma_blend_bounds(tmp_path):
    """chroma_blend must be in [0.0, 1.0]; out-of-range values raise."""
    clip = tmp_path / "clip.mp4"; clip.write_bytes(b"x")
    def _make(blend):
        b = _make_brief_with_outro(cue_range=[7, 8])
        b.compositor.outro_template = OutroTemplateConfig(
            clothes_clip_path=str(clip), quiz_clip_path=str(clip),
            chroma_blend=blend,
        )
        return b
    palette = load_palette()
    cues = parse_srt(FIXTURE_DIR / "full_sample.srt")
    for bad in (-0.01, 1.5):
        with pytest.raises(BriefValidationError, match="chroma_blend"):
            with pytest.warns(UserWarning):
                validate_brief(_make(bad), palette=palette, srt_cues=cues)


# ---------------------------------------------------------------------------
# Task 1 (smm-reel-speedup): compositor.speedup field
# ---------------------------------------------------------------------------

def test_compositor_speedup_defaults_to_one():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    assert b.compositor.speedup == 1.0


def test_compositor_speedup_roundtrips(tmp_path):
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 1.5
    out = tmp_path / "rt.yaml"
    save_brief(b, out)
    b2 = load_brief(out)
    assert b2.compositor.speedup == 1.5


# ---------------------------------------------------------------------------
# Task 2 (smm-reel-speedup): speedup domain validation in validate_brief
# ---------------------------------------------------------------------------

def test_validate_brief_speedup_above_max_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 2.5
    with pytest.raises(BriefValidationError, match="speedup"):
        validate_brief(b, palette=load_palette(),
                        srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_speedup_below_one_raises():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 0.8
    with pytest.raises(BriefValidationError, match="speedup"):
        validate_brief(b, palette=load_palette(),
                        srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))


def test_validate_brief_speedup_in_range_ok():
    b = load_brief(FIXTURE_DIR / "sample_brief.yaml")
    b.compositor.speedup = 1.5
    validate_brief(b, palette=load_palette(),
                   srt_cues=parse_srt(FIXTURE_DIR / "full_sample.srt"))
