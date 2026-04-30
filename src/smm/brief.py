"""Brief schema: dataclasses + YAML load/save + strict validation.

The Brief is the contract between the LLM/extraction half of the pipeline
and the deterministic rendering half. See src/smm/specs/00-architecture.md.
"""
from __future__ import annotations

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
    silence_min_s: float = 0.4
    removed_total_s: float = 0.0
    trimmed_video_path: Optional[str] = None
    retimed_srt_path: Optional[str] = None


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
    text: str


@dataclass
class ModelRowConfig:
    slot_w: int = 360
    slot_h: int = 540
    overlap: float = 0.28
    y_offset: int = 20


@dataclass
class TransitionsConfig:
    default: str = "alpha_fade"
    segment_boundary: str = "alpha_fade"


@dataclass
class SfxConfig:
    enabled: bool = False
    volume_db: float = -10.0


@dataclass
class CompositorConfig:
    model_row: ModelRowConfig = field(default_factory=ModelRowConfig)
    transitions: TransitionsConfig = field(default_factory=TransitionsConfig)
    sfx: SfxConfig = field(default_factory=SfxConfig)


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
    compositor = CompositorConfig(
        model_row=ModelRowConfig(**comp_d.get("model_row", {})),
        transitions=TransitionsConfig(**comp_d.get("transitions", {})),
        sfx=SfxConfig(**comp_d.get("sfx", {})),
    )
    trim = TrimConfig(**d["trim"]) if d.get("trim") else None
    outro_d = d.get("outro")
    outro = Outro(cue_range=list(outro_d["cue_range"]), text=outro_d["text"]) \
        if outro_d else None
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

    n_cues = len(srt_cues)

    # Per-segment validation
    for i, seg in enumerate(brief.segments):
        if seg.base not in palette:
            raise BriefValidationError(
                f"segment {i}: base color {seg.base!r} not in palette"
            )
        if len(seg.halves) != 2:
            raise BriefValidationError(
                f"segment {i}: halves must be length 2 in v1; got {len(seg.halves)}"
            )
        for j, h in enumerate(seg.halves):
            if h.contrast not in palette:
                raise BriefValidationError(
                    f"segment {i} half {j}: contrast {h.contrast!r} not in palette"
                )
        if len(seg.cue_range) != 2:
            raise BriefValidationError(
                f"segment {i}: cue_range must be [start, end]; got {seg.cue_range!r}"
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

    # Outro (if present)
    if brief.outro is not None:
        if len(brief.outro.cue_range) != 2:
            raise BriefValidationError(
                f"outro: cue_range must be [start, end]; got {brief.outro.cue_range!r}"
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
