"""Format-2 overlay renderers (workstream 4).

Two public callables — `render_collage` and `render_reveal` — produce the
static 1080×1920 RGBA PNG overlays the WS5 compositor will composite onto
the matted speaker template:

- `collage.png`     2×2 portrait grid + red "WHAT SEASON IS {NAME}?" banner
- `reveal_<season>.png` × 4  full-frame portrait + lowercase season label

Both renderers reserve a fully-transparent rectangle where the speaker pip
will land. The WS5 ffmpeg pass overlays the pip on top of the PNG; the hole
is insurance against future compositor refactors (see plan §"Deliberate
divergence from spec").

All file writes are atomic (.tmp + os.replace). All outputs are deterministic
given identical inputs (PIL save(optimize=True), no timestamps in metadata).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from smm.format2.seasons import SEASON_ORDER

# ---------------------------------------------------------------------------
# Canvas + pip-hole constants. The pip-hole values are derived from the
# brief defaults (compositor.speaker_pip.{collage,reveal}.width_pct) and
# the implied scale=324:576 / scale=270:480 in the spec's filter graph
# (§"Compositor"). See plan §"Deliberate divergence from spec" — these
# are TODO(ws5): confirm with the WS5 compositor's actual pip rect.
# ---------------------------------------------------------------------------

CANVAS_W: int = 1080
CANVAS_H: int = 1920

# Collage phase: pip centered, 30% width.
PIP_HOLE_COLLAGE_W: int = 324                       # round(1080 * 0.30)
PIP_HOLE_COLLAGE_H: int = 576                       # 324 * (1920/1080) = 576
PIP_HOLE_COLLAGE_X: int = (CANVAS_W - PIP_HOLE_COLLAGE_W) // 2   # 378
PIP_HOLE_COLLAGE_Y: int = (CANVAS_H - PIP_HOLE_COLLAGE_H) // 2   # 672

# Reveal phase: pip bottom-right, 25% width, 40-px inset.
PIP_HOLE_REVEAL_W: int = 270                        # round(1080 * 0.25)
PIP_HOLE_REVEAL_H: int = 480                        # 270 * (1920/1080) = 480
PIP_HOLE_REVEAL_INSET: int = 40
PIP_HOLE_REVEAL_X: int = CANVAS_W - PIP_HOLE_REVEAL_W - PIP_HOLE_REVEAL_INSET  # 770
PIP_HOLE_REVEAL_Y: int = CANVAS_H - PIP_HOLE_REVEAL_H - PIP_HOLE_REVEAL_INSET  # 1400


class Format2OverlayError(RuntimeError):
    """Raised by render_collage / render_reveal on input or I/O failure.

    Workstream 5 will wrap this in `Format2Error("overlays", run_dir, cause)`
    at the orchestrator boundary.
    """


def render_collage(
    *,
    portraits: dict[str, Path],
    name: str,
    output_path: Path,
) -> Path:
    """Render the 1080×1920 collage hook PNG.

    Layout (top-down):
      - 2×2 grid of seasonal portraits in SEASON_ORDER (summer top-left,
        spring top-right, autumn bottom-left, winter bottom-right).
      - Red "WHAT SEASON IS {NAME}?" banner.
      - Transparent rect at (378, 672) of size (324, 576) reserved for
        the centered speaker pip.

    Args:
        portraits: dict mapping season name → portrait PNG path. Must have
            exactly the four SEASON_ORDER keys.
        name: celebrity display name (uppercased into the banner).
        output_path: where to write the resulting PNG. Parent dir must exist.

    Returns:
        The same `output_path` after a successful atomic write.

    Raises:
        Format2OverlayError on input validation or write failure.
    """
    raise NotImplementedError("filled in by Task 3")


def render_reveal(
    *,
    portrait_path: Path,
    season: str,
    output_path: Path,
) -> Path:
    """Render a 1080×1920 reveal PNG for one season.

    Layout:
      - Full-frame seasonal portrait (cover-cropped to 1080×1920).
      - Lowercase season label rendered at bottom_left (brief default).
      - Transparent rect at (770, 1400) of size (270, 480) reserved for
        the bottom-right speaker pip.

    Args:
        portrait_path: source portrait PNG path.
        season: one of SEASON_ORDER.
        output_path: where to write the resulting PNG. Parent dir must exist.

    Returns:
        The same `output_path` after a successful atomic write.

    Raises:
        Format2OverlayError on input validation or write failure.
    """
    raise NotImplementedError("filled in by Task 2")
