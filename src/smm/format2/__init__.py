"""Format-2 (seasonal-portrait reel) pipeline.

Workstream 1 (bootstrap): brief schema, seasons loader, CLI stub.
Workstream 2 (portrait gen): cache-keyed Gemini stylize → 4 seasonal portraits.
Workstream 3 (splice + matte): ffmpeg name-clip splice + sha-keyed RVM matte cache.
Subsequent workstreams add overlays, compositor, orchestrator.
See:
  docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
"""
from __future__ import annotations

from smm.format2.brief import (
    Format2Brief,
    Format2BriefError,
    load_brief,
    save_brief,
    validate_brief,
)
from smm.format2.matte_cache import (
    Format2MatteError,
    matte_template,
    template_sha,
)
from smm.format2.portrait_cache import (
    Format2PortraitCache,
    PortraitCacheEntry,
    PortraitCacheError,
)
from smm.format2.portrait_gen import (
    Format2PortraitError,
    generate_seasonal_portraits,
    photo_hash,
)
from smm.format2.overlays import (
    Format2OverlayError,
    render_collage,
    render_reveal,
)
from smm.format2.seasons import (
    SEASON_ORDER,
    Season,
    SeasonsConfigError,
    get_seasons,
    load_seasons,
    prompt_version,
)
from smm.format2.splice import (
    Format2SpliceError,
    SpliceBudget,
    splice_name_clip,
)
from smm.format2.compositor import (
    Format2ComposeError,
    NAME_CLIP_SCRIPT,
    PHASE_TIMINGS,
    PhaseSpec,
    SPEAKER_PIP_CROP,
    compose_reel,
)
from smm.format2.orchestrator import (
    Format2Error,
    reel,
)

__all__ = [
    # Brief schema
    "Format2Brief",
    "Format2BriefError",
    "load_brief",
    "save_brief",
    "validate_brief",
    # Seasons
    "SEASON_ORDER",
    "Season",
    "SeasonsConfigError",
    "get_seasons",
    "load_seasons",
    "prompt_version",
    # Portrait cache
    "Format2PortraitCache",
    "PortraitCacheEntry",
    "PortraitCacheError",
    # Portrait generation
    "Format2PortraitError",
    "generate_seasonal_portraits",
    "photo_hash",
    # Splice (WS3)
    "Format2SpliceError",
    "SpliceBudget",
    "splice_name_clip",
    # Matte (WS3)
    "Format2MatteError",
    "matte_template",
    "template_sha",
    # Overlays (WS4)
    "Format2OverlayError",
    "render_collage",
    "render_reveal",
    # Compositor (WS5)
    "compose_reel",
    "Format2ComposeError",
    "NAME_CLIP_SCRIPT",
    "PHASE_TIMINGS",
    "PhaseSpec",
    "SPEAKER_PIP_CROP",
    # Orchestrator (WS5)
    "Format2Error",
    "reel",
]
