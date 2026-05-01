"""SMM color palette: name → hex lookup with strict validation."""
from __future__ import annotations

import json
from pathlib import Path

from smm.paths import PALETTE_JSON

DEFAULT_PALETTE_PATH = PALETTE_JSON


class UnknownColorError(KeyError):
    """Raised when a color name is not in the palette."""


class Palette:
    """Immutable name → hex mapping. Use `load_palette()` to construct."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self._m = dict(mapping)

    def __getitem__(self, name: str) -> str:
        if name not in self._m:
            known = ", ".join(sorted(self._m))
            raise UnknownColorError(
                f"unknown color {name!r}; known colors: {known}"
            )
        return self._m[name]

    def __contains__(self, name: object) -> bool:
        return name in self._m

    def __iter__(self):
        return iter(self._m)

    def __len__(self) -> int:
        return len(self._m)


def load_palette(path: Path | None = None) -> Palette:
    """Load the SMM palette from JSON. Defaults to assets/smm/palette.json."""
    p = Path(path) if path else DEFAULT_PALETTE_PATH
    with p.open() as f:
        return Palette(json.load(f))
