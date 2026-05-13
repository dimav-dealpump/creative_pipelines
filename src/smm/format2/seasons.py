"""Season palette definitions for format-2 reels.

The four-season archetype prompts live in `assets/smm/seasons.json` so they
can be tuned without code edits. Bump the JSON's `version` field to
invalidate the portrait recolor cache (used as `prompt_version` in the
cache key — see workstream 2 / portrait_gen.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from smm.paths import SEASON_PROMPTS_PATH

SEASON_ORDER: tuple[str, ...] = ("summer", "spring", "autumn", "winter")
"""Canonical reveal order. Matches the template script line in cue 3:
   'Here's spring, here's autumn, and here's winter.' (cue 2 introduces summer)."""


@dataclass(frozen=True)
class Season:
    name: str
    label: str
    prompt: str


class SeasonsConfigError(RuntimeError):
    """Raised when seasons.json is missing, malformed, or out of contract."""


def load_seasons(path: Path = SEASON_PROMPTS_PATH) -> tuple[int, Mapping[str, Season]]:
    """Parse `path` and return `(version, {name: Season, ...})`.

    Validates that `order` equals `SEASON_ORDER` and that every entry in
    `seasons` has a non-empty `label` and `prompt`. Raises SeasonsConfigError
    on any failure.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SeasonsConfigError(f"cannot read {path}: {e}") from e
    try:
        version = int(data["version"])
        order = tuple(data["order"])
        raw_seasons = data["seasons"]
    except (KeyError, TypeError) as e:
        raise SeasonsConfigError(f"{path}: missing required field: {e}") from e
    if order != SEASON_ORDER:
        raise SeasonsConfigError(
            f"{path}: 'order' must equal {SEASON_ORDER!r}; got {order!r}"
        )
    seasons: dict[str, Season] = {}
    for name in SEASON_ORDER:
        try:
            row = raw_seasons[name]
            seasons[name] = Season(
                name=name,
                label=str(row["label"]),
                prompt=str(row["prompt"]),
            )
        except (KeyError, TypeError) as e:
            raise SeasonsConfigError(
                f"{path}: malformed entry for season {name!r}: {e}"
            ) from e
    return version, seasons


# Module-level cache so callers don't re-parse the file repeatedly.
_CACHE: tuple[int, Mapping[str, Season]] | None = None


def get_seasons() -> tuple[int, Mapping[str, Season]]:
    """Memoized loader. Hits disk on first call only."""
    global _CACHE
    if _CACHE is None:
        _CACHE = load_seasons()
    return _CACHE


def prompt_version() -> int:
    """Just the version int. Used as part of the portrait recolor cache key."""
    return get_seasons()[0]
