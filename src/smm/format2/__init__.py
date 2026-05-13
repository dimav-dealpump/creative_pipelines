"""Format-2 (seasonal-portrait reel) pipeline.

Workstream 1 (bootstrap): brief schema, seasons loader, CLI stub.
Subsequent workstreams add portrait_gen, splice, overlays, compositor,
orchestrator. See:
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
from smm.format2.seasons import (
    SEASON_ORDER,
    Season,
    SeasonsConfigError,
    get_seasons,
    load_seasons,
    prompt_version,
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
]
