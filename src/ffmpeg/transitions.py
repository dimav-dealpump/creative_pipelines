from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TransitionType(str, Enum):
    """All ffmpeg xfade transition types plus NONE (hard cut)."""

    # Special
    NONE = "none"

    # Fades
    FADE = "fade"
    FADEBLACK = "fadeblack"
    FADEWHITE = "fadewhite"
    FADEGRAYS = "fadegrays"
    FADEFAST = "fadefast"
    FADESLOW = "fadeslow"
    DISSOLVE = "dissolve"

    # Wipes (directional)
    WIPELEFT = "wipeleft"
    WIPERIGHT = "wiperight"
    WIPEUP = "wipeup"
    WIPEDOWN = "wipedown"
    WIPETL = "wipetl"
    WIPETR = "wipetr"
    WIPEBL = "wipebl"
    WIPEBR = "wipebr"

    # Slides
    SLIDELEFT = "slideleft"
    SLIDERIGHT = "slideright"
    SLIDEUP = "slideup"
    SLIDEDOWN = "slidedown"

    # Smooth (blur-slide)
    SMOOTHLEFT = "smoothleft"
    SMOOTHRIGHT = "smoothright"
    SMOOTHUP = "smoothup"
    SMOOTHDOWN = "smoothdown"

    # Cover
    COVERLEFT = "coverleft"
    COVERRIGHT = "coverright"
    COVERUP = "coverup"
    COVERDOWN = "coverdown"

    # Reveal
    REVEALLEFT = "revealleft"
    REVEALRIGHT = "revealright"
    REVEALUP = "revealup"
    REVEALDOWN = "revealdown"

    # Geometric
    CIRCLECROP = "circlecrop"
    RECTCROP = "rectcrop"
    CIRCLEOPEN = "circleopen"
    CIRCLECLOSE = "circleclose"
    VERTOPEN = "vertopen"
    VERTCLOSE = "vertclose"
    HORZOPEN = "horzopen"
    HORZCLOSE = "horzclose"
    DIAGTL = "diagtl"
    DIAGTR = "diagtr"
    DIAGBL = "diagbl"
    DIAGBR = "diagbr"
    RADIAL = "radial"
    DISTANCE = "distance"

    # Slices
    HLSLICE = "hlslice"
    HRSLICE = "hrslice"
    VUSLICE = "vuslice"
    VDSLICE = "vdslice"

    # Wind
    HLWIND = "hlwind"
    HRWIND = "hrwind"
    VUWIND = "vuwind"
    VDWIND = "vdwind"

    # Other
    HBLUR = "hblur"
    PIXELIZE = "pixelize"
    SQUEEZEH = "squeezeh"
    SQUEEZEV = "squeezev"
    ZOOMIN = "zoomin"


@dataclass
class TransitionEffect:
    """A transition effect to apply between two clips."""

    name: TransitionType = TransitionType.DISSOLVE
    duration: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.name, str):
            self.name = TransitionType(self.name)
        if not 0.1 <= self.duration <= 2.0:
            raise ValueError(
                f"Transition duration must be between 0.1 and 2.0 seconds, "
                f"got {self.duration}"
            )


def get_available_transitions() -> list[str]:
    """Return all real xfade transition names (excludes NONE)."""
    return [t.value for t in TransitionType if t != TransitionType.NONE]


CURATED_TRANSITIONS: list[str] = [
    "dissolve",
    "fade",
    "fadeblack",
    "fadewhite",
    "wipeleft",
    "wiperight",
    "wipeup",
    "wipedown",
    "slideleft",
    "slideright",
    "circleopen",
    "circleclose",
    "radial",
    "pixelize",
    "zoomin",
]

TRANSITION_CATEGORIES: dict[str, list[str]] = {
    "Fades": ["fade", "fadeblack", "fadewhite", "fadegrays", "fadefast", "fadeslow", "dissolve"],
    "Wipes": ["wipeleft", "wiperight", "wipeup", "wipedown", "wipetl", "wipetr", "wipebl", "wipebr"],
    "Slides": ["slideleft", "slideright", "slideup", "slidedown"],
    "Smooth": ["smoothleft", "smoothright", "smoothup", "smoothdown"],
    "Cover": ["coverleft", "coverright", "coverup", "coverdown"],
    "Reveal": ["revealleft", "revealright", "revealup", "revealdown"],
    "Geometric": [
        "circlecrop", "rectcrop", "circleopen", "circleclose",
        "vertopen", "vertclose", "horzopen", "horzclose",
        "diagtl", "diagtr", "diagbl", "diagbr", "radial", "distance",
    ],
    "Slices": ["hlslice", "hrslice", "vuslice", "vdslice"],
    "Wind": ["hlwind", "hrwind", "vuwind", "vdwind"],
    "Other": ["hblur", "pixelize", "squeezeh", "squeezev", "zoomin"],
}
