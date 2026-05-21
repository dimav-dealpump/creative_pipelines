"""Format-2 brief schema. Per-celebrity entry contract for the seasonal-portrait
reel pipeline. See docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from PIL import Image, UnidentifiedImageError

from smm.heygen.srt import parse_srt
from smm.paths import (
    REEL2_TEMPLATE,
    REEL2_TEMPLATE_MATTE,
    REEL2_TEMPLATE_SRT,
)


class Format2BriefError(ValueError):
    """Raised by load_brief / validate_brief on schema or content failures."""


MAX_NAME_LEN = 40


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CelebrityConfig:
    name: str
    photo: str  # CWD-relative path; resolved by validate_brief


@dataclass
class TemplateConfig:
    video_path: str = str(REEL2_TEMPLATE)
    srt_path: str = str(REEL2_TEMPLATE_SRT)
    matte_path: str = str(REEL2_TEMPLATE_MATTE)
    name_cue_index: int = 2


@dataclass
class HeygenLookConfig:
    look_id: str = "85f45a9e538d4d5a8af8b33825030367"
    voice_id: Optional[str] = None
    speed: float = 1.0
    aspect_ratio: str = "9:16"


@dataclass
class CollageStyle:
    grid_gap_px: int = 8
    banner_color: str = "#E10600"
    banner_text_color: str = "#FFFFFF"
    banner_font_size: int = 92


@dataclass
class RevealStyle:
    label_font_size: int = 64
    label_corner: str = "bottom_left"  # "bottom_left" | "bottom_right"


@dataclass
class PipPlacement:
    width_pct: float
    anchor: str  # "center" | "bottom_right"


@dataclass
class SpeakerPipPlacements:
    collage: PipPlacement = field(
        default_factory=lambda: PipPlacement(width_pct=0.30, anchor="center")
    )
    reveal: PipPlacement = field(
        default_factory=lambda: PipPlacement(width_pct=0.25, anchor="bottom_right")
    )


@dataclass
class BurnedCaptionStyle:
    enabled: bool = True
    font: str = "Inter-Bold"
    color: str = "#FFFFFF"
    stroke_color: str = "#000000"


@dataclass
class Format2CompositorConfig:
    collage: CollageStyle = field(default_factory=CollageStyle)
    reveal: RevealStyle = field(default_factory=RevealStyle)
    speaker_pip: SpeakerPipPlacements = field(default_factory=SpeakerPipPlacements)
    burned_captions: BurnedCaptionStyle = field(default_factory=BurnedCaptionStyle)
    # Optional CTA tail (2026-05-20). When set, the orchestrator appends this
    # clip to the composed reel after trimming the reel to CTA_CUT_S. The clip
    # is a pre-baked crop of the format-1 outro (clothes flatlay + quiz card)
    # — see scripts/build_format2_cta.sh. None = skip the append step (current
    # behavior). Path is CWD-relative; validated by validate_brief().
    cta_clip_path: Optional[str] = None
    # Global playback speedup applied at the end of the compose ffmpeg pass.
    # Mechanically identical to `SPEED` in compositor.py: setpts=PTS/speed on
    # video + atempo=speed on audio. Default 1.25 matches the hardcoded SPEED
    # constant so existing briefs are byte-identical (2026-05-21). Range
    # [1.0, 2.0] — 1.0 = no speedup, atempo is exact up to 2.0.
    speed: float = 1.25


@dataclass
class Format2Brief:
    schema_version: int
    celebrity: CelebrityConfig
    template: TemplateConfig = field(default_factory=TemplateConfig)
    heygen: HeygenLookConfig = field(default_factory=HeygenLookConfig)
    compositor: Format2CompositorConfig = field(default_factory=Format2CompositorConfig)
    run_dir: Optional[str] = None


# ---------------------------------------------------------------------------
# YAML I/O
# ---------------------------------------------------------------------------

def load_brief(path: Path) -> Format2Brief:
    """Read YAML at `path` and return a Format2Brief. Defaults fill in missing keys.

    Pure parsing — does NOT call validate_brief. Callers should validate explicitly.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise Format2BriefError(f"{path}: YAML root must be a mapping; got {type(data).__name__}")
    return _from_dict(data, source=path)


def save_brief(brief: Format2Brief, path: Path) -> None:
    """Serialize via dataclasses.asdict + yaml.safe_dump. Atomic via .tmp+replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        yaml.safe_dump(asdict(brief), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    tmp.replace(path)


def _from_dict(data: dict, *, source: Path) -> Format2Brief:
    cel_raw = data.get("celebrity")
    if not isinstance(cel_raw, dict):
        raise Format2BriefError(f"{source}: missing required `celebrity:` block")
    try:
        cel = CelebrityConfig(name=str(cel_raw["name"]), photo=str(cel_raw["photo"]))
    except KeyError as e:
        raise Format2BriefError(f"{source}: celebrity is missing required field {e}") from e

    tmpl_raw = data.get("template") or {}
    tmpl = TemplateConfig(**tmpl_raw)

    heygen_raw = data.get("heygen") or {}
    heygen = HeygenLookConfig(**heygen_raw)

    comp_raw = data.get("compositor", {}) or {}
    collage = CollageStyle(**(comp_raw.get("collage") or {}))
    reveal = RevealStyle(**(comp_raw.get("reveal") or {}))
    pip_raw = comp_raw.get("speaker_pip", {}) or {}
    sp = SpeakerPipPlacements(
        collage=PipPlacement(**pip_raw.get("collage", {"width_pct": 0.30, "anchor": "center"})),
        reveal=PipPlacement(**pip_raw.get("reveal", {"width_pct": 0.25, "anchor": "bottom_right"})),
    )
    caps = BurnedCaptionStyle(**(comp_raw.get("burned_captions") or {}))
    cta_raw = comp_raw.get("cta_clip_path")
    cta = str(cta_raw) if cta_raw else None
    speed_raw = comp_raw.get("speed", 1.25)
    try:
        speed = float(speed_raw)
    except (TypeError, ValueError) as e:
        raise Format2BriefError(
            f"{source}: compositor.speed must be a number; got {speed_raw!r}"
        ) from e
    compositor = Format2CompositorConfig(
        collage=collage, reveal=reveal, speaker_pip=sp, burned_captions=caps,
        cta_clip_path=cta, speed=speed,
    )

    return Format2Brief(
        schema_version=int(data.get("schema_version", 1)),
        celebrity=cel,
        template=tmpl,
        heygen=heygen,
        compositor=compositor,
        run_dir=data.get("run_dir"),
    )


# ---------------------------------------------------------------------------
# validate_brief
# ---------------------------------------------------------------------------

def validate_brief(brief: Format2Brief, *, require_matte: bool = True) -> None:
    """Enforce the spec's validation rules. Raises Format2BriefError on failure.

    Args:
        brief: the brief to validate.
        require_matte: if True (default), the template matte file must exist.
            CLI passes False when --rebuild-matte is set.
    """
    # 1. Name
    name = (brief.celebrity.name or "").strip()
    if not name:
        raise Format2BriefError("celebrity.name must be non-empty (got blank/whitespace)")
    if len(name) > MAX_NAME_LEN:
        raise Format2BriefError(
            f"celebrity.name length {len(name)} exceeds {MAX_NAME_LEN}: {name!r}"
        )

    # 2. Photo exists and is a real image
    photo = Path(brief.celebrity.photo)
    if not photo.is_file():
        raise Format2BriefError(f"celebrity.photo does not exist: {photo}")
    try:
        with Image.open(photo) as im:
            im.verify()
    except (OSError, UnidentifiedImageError) as e:
        raise Format2BriefError(
            f"celebrity.photo is not a valid image: {photo}: {e}"
        ) from e

    # 3. Template
    tv = Path(brief.template.video_path)
    if not tv.is_file():
        raise Format2BriefError(f"template.video_path does not exist: {tv}")
    ts = Path(brief.template.srt_path)
    if not ts.is_file():
        raise Format2BriefError(f"template.srt_path does not exist: {ts}")
    try:
        cues = parse_srt(ts)
    except Exception as e:
        raise Format2BriefError(f"template.srt_path failed to parse: {ts}: {e}") from e
    idx = brief.template.name_cue_index
    if not any(c.index == idx for c in cues):
        raise Format2BriefError(
            f"template.name_cue_index={idx} not present in {ts} "
            f"(have indices {sorted({c.index for c in cues})})"
        )

    # 4. Matte (optional via require_matte)
    if require_matte:
        tm = Path(brief.template.matte_path)
        if not tm.is_file():
            raise Format2BriefError(
                f"template.matte_path does not exist: {tm} — "
                f"pass --rebuild-matte to generate"
            )

    # 5. CTA clip (optional; only checked when non-None)
    if brief.compositor.cta_clip_path is not None:
        cta = Path(brief.compositor.cta_clip_path)
        if not cta.is_file():
            raise Format2BriefError(
                f"compositor.cta_clip_path does not exist: {cta} — "
                f"run scripts/build_format2_cta.sh to generate"
            )

    # 6. Global compositor speed must be in [1.0, 2.0] — atempo's exact range.
    if not (1.0 <= brief.compositor.speed <= 2.0):
        raise Format2BriefError(
            f"compositor.speed must be in [1.0, 2.0]; got {brief.compositor.speed}"
        )
