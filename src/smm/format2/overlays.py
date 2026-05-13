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

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from smm.format2.seasons import SEASON_ORDER
from smm.overlays.pantone_card import (
    FONT_BOLD_CANDIDATES,
    _pick_font,
)

# ---------------------------------------------------------------------------
# Canvas + pip-hole constants. See plan §"Deliberate divergence from spec".
# TODO(ws5): confirm these match the WS5 compositor's actual pip rect.
# ---------------------------------------------------------------------------

CANVAS_W: int = 1080
CANVAS_H: int = 1920

# Collage phase: pip centered, 30% width.
PIP_HOLE_COLLAGE_W: int = 324
PIP_HOLE_COLLAGE_H: int = 576
PIP_HOLE_COLLAGE_X: int = (CANVAS_W - PIP_HOLE_COLLAGE_W) // 2   # 378
PIP_HOLE_COLLAGE_Y: int = (CANVAS_H - PIP_HOLE_COLLAGE_H) // 2   # 672

# Reveal phase: pip bottom-right, 25% width, 40-px inset.
PIP_HOLE_REVEAL_W: int = 270
PIP_HOLE_REVEAL_H: int = 480
PIP_HOLE_REVEAL_INSET: int = 40
PIP_HOLE_REVEAL_X: int = CANVAS_W - PIP_HOLE_REVEAL_W - PIP_HOLE_REVEAL_INSET   # 770
PIP_HOLE_REVEAL_Y: int = CANVAS_H - PIP_HOLE_REVEAL_H - PIP_HOLE_REVEAL_INSET   # 1400

# Reveal label.
_REVEAL_LABEL_FONT_SIZE: int = 64
_REVEAL_LABEL_MARGIN_X: int = 56
_REVEAL_LABEL_MARGIN_Y: int = 80

# Collage banner.
_COLLAGE_BANNER_COLOR: tuple[int, int, int] = (225, 6, 0)        # "#E10600"
_COLLAGE_BANNER_TEXT: tuple[int, int, int] = (255, 255, 255)
_COLLAGE_BANNER_FONT_SIZE: int = 92
_COLLAGE_BANNER_Y: int = 120
_COLLAGE_BANNER_PAD_X: int = 48
_COLLAGE_BANNER_PAD_Y: int = 28


class Format2OverlayError(RuntimeError):
    """Raised by render_collage / render_reveal on input or I/O failure."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_portrait_rgba(path: Path) -> Image.Image:
    """Open `path` and return an RGBA copy. Raises Format2OverlayError on failure."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.convert("RGBA")
    except FileNotFoundError as e:
        raise Format2OverlayError(f"portrait not found: {path}") from e
    except (OSError, UnidentifiedImageError) as e:
        raise Format2OverlayError(f"cannot decode portrait {path}: {e}") from e


def _cover_resize(src: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Cover-crop `src` to exactly (target_w, target_h), preserving aspect."""
    sw, sh = src.size
    if sw == 0 or sh == 0:
        raise Format2OverlayError(f"portrait has zero dimension: {src.size}")
    scale = max(target_w / sw, target_h / sh)
    new_w = max(1, round(sw * scale))
    new_h = max(1, round(sh * scale))
    resized = src.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _punch_hole(canvas: Image.Image, x: int, y: int, w: int, h: int) -> None:
    """Set the (w, h) rect at (x, y) to fully transparent in-place."""
    hole = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.paste(hole, (x, y))  # no mask → overwrites RGBA including alpha


def _atomic_save_png(image: Image.Image, output_path: Path) -> None:
    """Atomically write `image` to `output_path` via .tmp + os.replace."""
    output_path = Path(output_path)
    if not output_path.parent.is_dir():
        raise Format2OverlayError(
            f"output_path parent does not exist: {output_path.parent}"
        )
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        image.save(tmp, format="PNG", optimize=True)
    except OSError as e:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise Format2OverlayError(f"failed to write {tmp}: {e}") from e
    try:
        tmp.replace(output_path)
    except OSError as e:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise Format2OverlayError(
            f"failed to rename {tmp} -> {output_path}: {e}"
        ) from e


def _font(size: int) -> ImageFont.FreeTypeFont:
    """Bold system font, same family as smm.overlays.pantone_card."""
    return _pick_font(FONT_BOLD_CANDIDATES, size, bold_idx=1)


# ---------------------------------------------------------------------------
# Public renderers
# ---------------------------------------------------------------------------

def render_reveal(
    *,
    portrait_path: Path,
    season: str,
    output_path: Path,
) -> Path:
    """Render a 1080×1920 reveal PNG for one season."""
    if season not in SEASON_ORDER:
        raise Format2OverlayError(
            f"unknown season {season!r}; expected one of {SEASON_ORDER}"
        )

    portrait = _load_portrait_rgba(Path(portrait_path))

    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    full = _cover_resize(portrait, CANVAS_W, CANVAS_H)
    canvas.paste(full, (0, 0))

    # Lowercase label at bottom_left with subtle 1-px shadow.
    draw = ImageDraw.Draw(canvas)
    label = season.lower()
    font = _font(_REVEAL_LABEL_FONT_SIZE)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_h = bbox[3] - bbox[1]
    text_y = CANVAS_H - _REVEAL_LABEL_MARGIN_Y - text_h
    draw.text(
        (_REVEAL_LABEL_MARGIN_X + 2, text_y - bbox[1] + 2),
        label, font=font, fill=(0, 0, 0, 200),
    )
    draw.text(
        (_REVEAL_LABEL_MARGIN_X, text_y - bbox[1]),
        label, font=font, fill=(255, 255, 255, 255),
    )

    _punch_hole(
        canvas,
        PIP_HOLE_REVEAL_X,
        PIP_HOLE_REVEAL_Y,
        PIP_HOLE_REVEAL_W,
        PIP_HOLE_REVEAL_H,
    )

    _atomic_save_png(canvas, output_path)
    return Path(output_path)


def render_collage(
    *,
    portraits: dict[str, Path],
    name: str,
    output_path: Path,
) -> Path:
    """Render the 1080×1920 collage hook PNG."""
    if not isinstance(name, str) or not name.strip():
        raise Format2OverlayError(f"name must be non-empty string; got {name!r}")
    got = set(portraits.keys())
    expected = set(SEASON_ORDER)
    missing = expected - got
    extra = got - expected
    if missing:
        raise Format2OverlayError(
            f"portraits missing required season(s): {sorted(missing)}"
        )
    if extra:
        raise Format2OverlayError(
            f"portraits has unknown season(s): {sorted(extra)}"
        )

    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    cell_w = CANVAS_W // 2     # 540
    cell_h = CANVAS_H // 2     # 960
    positions = [
        (0, 0),
        (cell_w, 0),
        (0, cell_h),
        (cell_w, cell_h),
    ]
    for season, (x, y) in zip(SEASON_ORDER, positions):
        portrait = _load_portrait_rgba(Path(portraits[season]))
        cell_img = _cover_resize(portrait, cell_w, cell_h)
        canvas.paste(cell_img, (x, y))

    # Red banner "WHAT SEASON IS {NAME}?"
    draw = ImageDraw.Draw(canvas)
    banner_text = f"WHAT SEASON IS {name.upper()}?"
    font = _font(_COLLAGE_BANNER_FONT_SIZE)
    bbox = draw.textbbox((0, 0), banner_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pill_w = text_w + 2 * _COLLAGE_BANNER_PAD_X
    pill_h = text_h + 2 * _COLLAGE_BANNER_PAD_Y
    pill_x = (CANVAS_W - pill_w) // 2
    pill_y = _COLLAGE_BANNER_Y
    draw.rounded_rectangle(
        (pill_x, pill_y, pill_x + pill_w, pill_y + pill_h),
        radius=24,
        fill=_COLLAGE_BANNER_COLOR + (255,),
    )
    draw.text(
        (pill_x + _COLLAGE_BANNER_PAD_X, pill_y + _COLLAGE_BANNER_PAD_Y - bbox[1]),
        banner_text,
        font=font,
        fill=_COLLAGE_BANNER_TEXT + (255,),
    )

    _punch_hole(
        canvas,
        PIP_HOLE_COLLAGE_X,
        PIP_HOLE_COLLAGE_Y,
        PIP_HOLE_COLLAGE_W,
        PIP_HOLE_COLLAGE_H,
    )

    _atomic_save_png(canvas, output_path)
    return Path(output_path)
