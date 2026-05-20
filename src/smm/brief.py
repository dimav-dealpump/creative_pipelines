"""Brief schema: dataclasses + YAML load/save + strict validation.

The Brief is the contract between the LLM/extraction half of the pipeline
and the deterministic rendering half. See src/smm/specs/00-architecture.md.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from smm.heygen.srt import SrtCue
from smm.pantone import Palette


@dataclass
class HeygenConfig:
    avatar_id: str
    voice_id: str
    aspect_ratio: str = "9:16"
    # FB2: HeyGen-side speech-rate multiplier; 1.0 = no change. Provenance
    # only — `smm render <brief.yaml>` does NOT re-apply this; it consumes the
    # already-rendered MP4 referenced by Source.artifacts.video_path.
    speed: float = 1.0


@dataclass
class SourceArtifacts:
    video_path: str
    srt_path: str
    duration_s: float


@dataclass
class Source:
    script: str
    heygen: HeygenConfig
    artifacts: SourceArtifacts


@dataclass
class TrimConfig:
    applied: bool = False
    silence_threshold_db: float = -30.0
    silence_min_s: float = 0.2
    removed_total_s: float = 0.0
    trimmed_video_path: Optional[str] = None
    retimed_srt_path: Optional[str] = None
    # FB2: post-trim atempo filter; 1.0 = no change. Provenance only —
    # `smm render <brief.yaml>` does NOT re-apply this; it consumes the
    # already-trimmed MP4 referenced by trimmed_video_path.
    audio_speedup: float = 1.0


@dataclass
class Half:
    contrast: str
    adj: str


@dataclass
class Segment:
    cue_range: list[int]      # [start_idx, end_idx], 1-based, inclusive
    base: str
    halves: list[Half]


@dataclass
class Outro:
    cue_range: list[int]
    text: str           # large CTA title (e.g. "FIND YOUR STYLE")
    cta_subtitle: str   # smaller pill subtitle (e.g. 'COMMENT "QUIZ" TO BIO')


@dataclass
class ModelRowConfig:
    # Defaults bumped 2026-05-06 to the "big-centered" profile chosen via
    # scripts/render_size_variants.py: ~+50% size, ~17.7% step between centers,
    # row pushed below the caption with ~210 px clipping below canvas (intentional).
    slot_w: int = 690
    slot_h: int = 1050
    overlap: float = 0.7235
    y_offset: int = -210


@dataclass
class TransitionsConfig:
    # Per-element transition kinds. Each value must be one of:
    # "slide_left", "slide_right", "slide_down", "alpha_fade".
    # See sub-spec 06b (docs/superpowers/specs/2026-05-06-smm-sub-spec-06b-transitions.md).
    left_card: str = "alpha_fade"
    right_card: str = "alpha_fade"
    model_row: str = "alpha_fade"
    caption: str = "alpha_fade"
    segment_boundary: str = "alpha_fade"


@dataclass
class SfxConfig:
    enabled: bool = False
    volume_db: float = -10.0


@dataclass
class OutroTemplateConfig:
    """Outro 2-phase video-clip overlay (2026-05-11 redesign).

    Replaces FB7's EndcardConfig. Drives the outro composition with two pre-split
    ШАБЛОН clips: a clothes-flatlay clip for Phase A (full-canvas, plays for its
    own duration) and a green-bg quiz clip for Phase B (chroma-keyed, scaled to
    `phase_b_quiz_pct` of canvas width, bottom-left).

    Both clip paths are None for legacy briefs without an outro; when the brief
    has an outro, both must resolve to readable files at `validate_brief` time.
    """
    clothes_clip_path: Optional[str] = None
    quiz_clip_path: Optional[str] = None
    # Demo-iteration defaults (2026-05-12): larger speaker PiP during Phase A
    # and a larger quiz card in Phase B, per operator feedback. Both must stay
    # in (0, 1] — validate_brief enforces this.
    phase_a_pip_pct: float = 0.50
    phase_b_quiz_pct: float = 0.44
    corner_margin_px: int = 32
    chroma_similarity: float = 0.10
    chroma_blend: float = 0.06


@dataclass
class CompositorConfig:
    model_row: ModelRowConfig = field(default_factory=ModelRowConfig)
    transitions: TransitionsConfig = field(default_factory=TransitionsConfig)
    sfx: SfxConfig = field(default_factory=SfxConfig)
    transition_s: float = 0.6
    model_pool_size: int = 12  # FB3: per-segment cutout pool size; 4 are sampled.
    speedup: float = 1.0  # Global reel speedup (opt-in). 1.0 = off (no retime).
    outro_template: OutroTemplateConfig = field(default_factory=OutroTemplateConfig)


@dataclass
class Brief:
    schema_version: int
    source: Source
    segments: list[Segment]
    compositor: CompositorConfig = field(default_factory=CompositorConfig)
    trim: Optional[TrimConfig] = None
    outro: Optional[Outro] = None


class BriefValidationError(ValueError):
    """Raised when a Brief fails validation against palette/cues/schema."""


_MAX_CTA_TITLE_LEN = 40
_MAX_CTA_SUBTITLE_LEN = 60
_SUPPORTED_TRANSITION_KINDS: frozenset[str] = frozenset(
    {"slide_left", "slide_right", "slide_down", "alpha_fade"}
)


def _half_from_dict(d: dict) -> Half:
    return Half(contrast=d["contrast"], adj=d["adj"])


def _segment_from_dict(d: dict) -> Segment:
    return Segment(
        cue_range=list(d["cue_range"]),
        base=d["base"],
        halves=[_half_from_dict(h) for h in d.get("halves", [])],
    )


def _brief_from_dict(d: dict) -> Brief:
    src_d = d["source"]
    source = Source(
        script=src_d["script"],
        heygen=HeygenConfig(**src_d["heygen"]),
        artifacts=SourceArtifacts(**src_d["artifacts"]),
    )
    comp_d = d.get("compositor", {})
    ot_d = comp_d.get("outro_template", {}) or {}
    ot_kwargs: dict = {}
    for k in ("clothes_clip_path", "quiz_clip_path",
              "phase_a_pip_pct", "phase_b_quiz_pct",
              "corner_margin_px", "chroma_similarity", "chroma_blend"):
        if k in ot_d:
            ot_kwargs[k] = ot_d[k]
    compositor = CompositorConfig(
        model_row=ModelRowConfig(**comp_d.get("model_row", {})),
        transitions=TransitionsConfig(**comp_d.get("transitions", {})),
        sfx=SfxConfig(**comp_d.get("sfx", {})),
        transition_s=float(comp_d.get("transition_s", 0.6)),
        model_pool_size=int(comp_d.get("model_pool_size", 12)),
        speedup=float(comp_d.get("speedup", 1.0)),
        outro_template=OutroTemplateConfig(**ot_kwargs),
    )
    trim = TrimConfig(**d["trim"]) if d.get("trim") else None
    outro_d = d.get("outro")
    if outro_d is not None:
        outro = Outro(
            cue_range=list(outro_d["cue_range"]),
            text=outro_d["text"],
            cta_subtitle=outro_d["cta_subtitle"],  # required; KeyError if missing
        )
    else:
        outro = None
    return Brief(
        schema_version=int(d["schema_version"]),
        source=source,
        segments=[_segment_from_dict(s) for s in d["segments"]],
        compositor=compositor,
        trim=trim,
        outro=outro,
    )


def load_brief(path: Path | str) -> Brief:
    with Path(path).open() as f:
        return _brief_from_dict(yaml.safe_load(f))


def save_brief(brief: Brief, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        yaml.safe_dump(asdict(brief), f, sort_keys=False)
    return p


def validate_brief(
    brief: Brief,
    *,
    palette: Palette,
    srt_cues: list[SrtCue],
) -> None:
    """Strict validation. Raises BriefValidationError on any issue."""
    if brief.schema_version != 1:
        raise BriefValidationError(
            f"unsupported schema_version: {brief.schema_version}"
        )

    if not brief.segments:
        raise BriefValidationError("brief has no segments")

    sp = brief.compositor.speedup
    if not (1.0 <= sp <= 2.0):
        raise BriefValidationError(
            f"compositor.speedup must be in [1.0, 2.0]; got {sp!r} "
            f"(values >2.0 exceed single-atempo exactness; <1.0 slow-down "
            f"is out of scope)"
        )

    n_cues = len(srt_cues)

    # Per-segment validation
    for i, seg in enumerate(brief.segments):
        if seg.base not in palette:
            raise BriefValidationError(
                f"segment {i}: base color {seg.base!r} not in palette"
            )
        if not 1 <= len(seg.halves) <= 2:
            raise BriefValidationError(
                f"segment {i}: halves must be length 1 or 2; got {len(seg.halves)}"
            )
        for j, h in enumerate(seg.halves):
            if h.contrast not in palette:
                raise BriefValidationError(
                    f"segment {i} half {j}: contrast {h.contrast!r} not in palette"
                )
            if not h.adj.strip():
                raise BriefValidationError(
                    f"segment {i} half {j}: adj must be a non-empty string"
                )
        if len(seg.cue_range) != 2:
            raise BriefValidationError(
                f"segment {i}: cue_range must be [start, end]; got {seg.cue_range!r}"
            )
        # 1.4 Type-check cue_range entries (reject bool subclass too)
        if not all(isinstance(x, int) and not isinstance(x, bool)
                   for x in seg.cue_range):
            raise BriefValidationError(
                f"segment {i}: cue_range entries must be int; got {seg.cue_range!r}"
            )
        start, end = seg.cue_range
        if start < 1 or end > n_cues:
            raise BriefValidationError(
                f"segment {i}: cue_range {seg.cue_range} out of bounds "
                f"(valid range is [1, {n_cues}])"
            )
        if start > end:
            raise BriefValidationError(
                f"segment {i}: cue_range {seg.cue_range} is inverted "
                f"(start > end)"
            )
        # Multi-cue segments are supported (2026-05-12): a logical "color combo"
        # statement may span multiple SRT cues, e.g. "Cobalt with black feels
        # sharp, but with silver, it feels futuristic" gets split into 3 SRT
        # cues but renders as ONE segment with two halves. cue_range_to_seconds
        # uses the first cue's start and the last cue's end to define the
        # rendered state's duration.

    # Cross-segment: no overlap, ordering monotonic
    prev_end = 0
    for i, seg in enumerate(brief.segments):
        start, end = seg.cue_range
        if start <= prev_end:
            raise BriefValidationError(
                f"segment {i}: cue_range {seg.cue_range} overlaps previous "
                f"(previous ended at {prev_end})"
            )
        prev_end = end

    # 1.6 Timeline-coverage warning (gaps allowed but reported)
    uncovered: list[int] = []
    _prev_end = 0
    for seg in brief.segments:
        s, e = seg.cue_range
        if s > _prev_end + 1:
            uncovered.extend(range(_prev_end + 1, s))
        _prev_end = e
    outro_start = brief.outro.cue_range[0] if brief.outro else n_cues + 1
    if outro_start > _prev_end + 1:
        uncovered.extend(range(_prev_end + 1, outro_start))
    if uncovered:
        warnings.warn(
            f"brief leaves cues {uncovered} uncovered (no segment or outro). "
            f"Compositor will show blurred-bg with no overlay during those cues.",
            UserWarning,
            stacklevel=2,
        )

    # Per-element transition kinds (sub-spec 06b)
    transitions = brief.compositor.transitions
    for field_name in ("left_card", "right_card", "model_row", "caption", "segment_boundary"):
        kind = getattr(transitions, field_name)
        if kind not in _SUPPORTED_TRANSITION_KINDS:
            supported_list = sorted(_SUPPORTED_TRANSITION_KINDS)
            raise BriefValidationError(
                f"compositor.transitions.{field_name} = {kind!r} is not supported; "
                f"must be one of {supported_list}"
            )

    # Outro (if present)
    if brief.outro is not None:
        if len(brief.outro.cue_range) != 2:
            raise BriefValidationError(
                f"outro: cue_range must be [start, end]; got {brief.outro.cue_range!r}"
            )
        if not all(isinstance(x, int) and not isinstance(x, bool)
                   for x in brief.outro.cue_range):
            raise BriefValidationError(
                f"outro: cue_range entries must be int; got {brief.outro.cue_range!r}"
            )
        start, end = brief.outro.cue_range
        if start < 1 or end > n_cues:
            raise BriefValidationError(
                f"outro: cue_range {brief.outro.cue_range} out of bounds "
                f"(valid range is [1, {n_cues}])"
            )
        if start > end:
            raise BriefValidationError(
                f"outro: cue_range {brief.outro.cue_range} is inverted "
                f"(start > end)"
            )
        if start <= prev_end:
            raise BriefValidationError(
                f"outro: cue_range {brief.outro.cue_range} overlaps last "
                f"segment (ended at {prev_end})"
            )
        # 1.5 Validate outro text and cta_subtitle length + non-empty
        for label, value, max_len in (
            ("text", brief.outro.text, _MAX_CTA_TITLE_LEN),
            ("cta_subtitle", brief.outro.cta_subtitle, _MAX_CTA_SUBTITLE_LEN),
        ):
            if not value.strip():
                raise BriefValidationError(f"outro.{label} must be non-empty")
            if len(value) > max_len:
                raise BriefValidationError(
                    f"outro.{label} too long ({len(value)} > {max_len})"
                )

        # 2026-05-11 outro template: outro requires both clip paths set + readable.
        ot = brief.compositor.outro_template
        if ot.clothes_clip_path is None:
            raise BriefValidationError(
                "outro present but compositor.outro_template.clothes_clip_path is null; "
                "supply a path to the Part 1 (clothes) clip"
            )
        if ot.quiz_clip_path is None:
            raise BriefValidationError(
                "outro present but compositor.outro_template.quiz_clip_path is null; "
                "supply a path to the Part 2 (quiz) clip"
            )
        for label, path_str in (("clothes_clip_path", ot.clothes_clip_path),
                                ("quiz_clip_path", ot.quiz_clip_path)):
            if not Path(path_str).is_file():
                raise BriefValidationError(
                    f"compositor.outro_template.{label} does not resolve to a file: "
                    f"{path_str}"
                )
        for label, val in (("phase_a_pip_pct", ot.phase_a_pip_pct),
                           ("phase_b_quiz_pct", ot.phase_b_quiz_pct)):
            if isinstance(val, bool) or not (
                isinstance(val, (int, float)) and 0.0 < float(val) <= 1.0
            ):
                raise BriefValidationError(
                    f"compositor.outro_template.{label} must be in (0, 1]; got {val!r}"
                )
        if not (isinstance(ot.corner_margin_px, int)
                and not isinstance(ot.corner_margin_px, bool)
                and ot.corner_margin_px >= 0):
            raise BriefValidationError(
                f"compositor.outro_template.corner_margin_px must be a non-negative int; "
                f"got {ot.corner_margin_px!r}"
            )
        # ffmpeg chromakey filter accepts similarity in [0.01, 1.0] and blend in [0.0, 1.0].
        # Out-of-range values either crash compose or silently degrade keying.
        for label, val, lo, hi in (
            ("chroma_similarity", ot.chroma_similarity, 0.01, 1.0),
            ("chroma_blend", ot.chroma_blend, 0.0, 1.0),
        ):
            if isinstance(val, bool) or not (
                isinstance(val, (int, float)) and lo <= float(val) <= hi
            ):
                raise BriefValidationError(
                    f"compositor.outro_template.{label} must be in [{lo}, {hi}]; "
                    f"got {val!r}"
                )
