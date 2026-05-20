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

# Bold font used by BOTH the baked season labels (Pillow) and the outro
# burned captions (ffmpeg drawtext) — user ask 2026-05-20: "use same font
# for later part of video as it is in counting summer/winter".
# Arial Bold is shipped as a standalone .ttf on macOS and is visually
# indistinguishable from Helvetica Bold (designed metric-compatible). The
# Helvetica.ttc that the banner uses is a TrueType *Collection* whose bold
# face can't be selected by ffmpeg drawtext, so we switch both layers to
# this standalone bold TTF instead. Falls back to _font() if absent.
FORMAT2_LABEL_FONT_PATH: str = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
)

# Collage phase: pip centred, reference size 324x576 (2026-05-19 user ask:
# match reel_format_2.mp4). These document where the WS5 compositor lands
# the pip; they must stay in lock-step with the collage PhaseSpec.pip_*.
PIP_HOLE_COLLAGE_W: int = 324
PIP_HOLE_COLLAGE_H: int = 576
PIP_HOLE_COLLAGE_X: int = (CANVAS_W - PIP_HOLE_COLLAGE_W) // 2   # 378
# Upper-centre (not screen-centre): the pip bottom must clear the
# vertically-centred banner so the head sits above it (reference layout).
PIP_HOLE_COLLAGE_Y: int = 232

# Reveal phase: pip bottom-right, 40-px inset, reference size 270x480
# (2026-05-19 user ask: match reel_format_2.mp4). Lock-step with the
# reveal PhaseSpec.pip_* values.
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
# Banner pill is vertically centered on the canvas. The reference reel
# (reel_format_2.mp4) places it ~35px BELOW exact centre (pixel-measured
# cy≈995); pill_y is derived from the final pill height at render time plus
# this bias so the small upper-centre speaker pip sits cleanly above it.
_COLLAGE_BANNER_CENTER_BIAS: int = 35
_COLLAGE_BANNER_PAD_X: int = 48
_COLLAGE_BANNER_PAD_Y: int = 28
# The banner is rendered on two lines ("WHAT SEASON IS" / "{NAME}?"), and
# the font is shrunk until the widest line + horizontal padding fits inside
# the canvas with this much clear space on each side. Long celebrity names
# (e.g. "Jennifer Lawrence") previously overflowed a single unwrapped line.
_COLLAGE_BANNER_SAFE_MARGIN: int = 32
_COLLAGE_BANNER_MIN_FONT_SIZE: int = 44
_COLLAGE_BANNER_LINE_SPACING: int = 12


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


def _label_font(size: int) -> ImageFont.FreeTypeFont:
    """Standalone bold TTF — shared with the ffmpeg drawtext layer.

    See FORMAT2_LABEL_FONT_PATH docstring. Falls back to Helvetica.ttc bold
    via _font() if the standalone .ttf isn't on disk.
    """
    try:
        return ImageFont.truetype(FORMAT2_LABEL_FONT_PATH, size)
    except (OSError, IOError):
        return _font(size)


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

    # Lowercase season label CENTRED on the canvas (user ask 2026-05-20:
    # "captions 'spring, winter' etc should be in the centre of screen").
    # 1-px shadow preserved for legibility.
    draw = ImageDraw.Draw(canvas)
    label = season.lower()
    # Use the shared label font so the outro captions match it (user ask
    # 2026-05-20).
    font = _label_font(_REVEAL_LABEL_FONT_SIZE)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    text_x = (CANVAS_W - text_w) // 2
    text_y = (CANVAS_H - text_h) // 2
    draw.text(
        (text_x + 2 - bbox[0], text_y - bbox[1] + 2),
        label, font=font, fill=(0, 0, 0, 200),
    )
    draw.text(
        (text_x - bbox[0], text_y - bbox[1]),
        label, font=font, fill=(255, 255, 255, 255),
    )

    # No pip hole: WS5 composites the background-free speaker cut-out on
    # top of this full portrait (matches the reference reel). The
    # PIP_HOLE_REVEAL_* constants still document where that pip lands.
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

    # 2026-05-20: collage.png is now the 2x2 grid ONLY. The red banner is
    # written to a sibling collage_banner.png on a transparent canvas and
    # composited by ffmpeg as a separate layer ABOVE the speaker pip
    # (user ask: "text card should be a higher layer than speaking head").
    # No pip hole — the matted speaker cut-out has its own transparency.
    output_path = Path(output_path)
    _atomic_save_png(canvas, output_path)

    banner_path = output_path.with_name("collage_banner.png")
    _render_collage_banner_png(name=name, output_path=banner_path)
    return output_path


def _render_collage_banner_png(*, name: str, output_path: Path) -> Path:
    """Render the red "WHAT SEASON IS {NAME}?" pill on a transparent canvas.

    Produced as a sibling of collage.png so the ffmpeg compositor can stack
    it ABOVE the speaker pip (user ask 2026-05-20). Two lines, auto-shrunk
    so long names don't clip the canvas, centred vertically on the canvas
    with the same +35-px bias used by the reference layout.
    """
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    banner_text = "WHAT SEASON IS\n" + f"{name.upper()}?"
    max_text_w = CANVAS_W - 2 * (_COLLAGE_BANNER_SAFE_MARGIN + _COLLAGE_BANNER_PAD_X)
    font_size = _COLLAGE_BANNER_FONT_SIZE
    while True:
        font = _font(font_size)
        bbox = draw.multiline_textbbox(
            (0, 0), banner_text, font=font, align="center",
            spacing=_COLLAGE_BANNER_LINE_SPACING,
        )
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        if text_w <= max_text_w or font_size <= _COLLAGE_BANNER_MIN_FONT_SIZE:
            break
        font_size -= 4
    pill_w = text_w + 2 * _COLLAGE_BANNER_PAD_X
    pill_h = text_h + 2 * _COLLAGE_BANNER_PAD_Y
    pill_x = (CANVAS_W - pill_w) // 2
    pill_y = (CANVAS_H - pill_h) // 2 + _COLLAGE_BANNER_CENTER_BIAS
    draw.rounded_rectangle(
        (pill_x, pill_y, pill_x + pill_w, pill_y + pill_h),
        radius=24,
        fill=_COLLAGE_BANNER_COLOR + (255,),
    )
    draw.multiline_text(
        (pill_x + _COLLAGE_BANNER_PAD_X - bbox[0],
         pill_y + _COLLAGE_BANNER_PAD_Y - bbox[1]),
        banner_text,
        font=font,
        fill=_COLLAGE_BANNER_TEXT + (255,),
        align="center",
        spacing=_COLLAGE_BANNER_LINE_SPACING,
    )
    _atomic_save_png(canvas, output_path)
    return Path(output_path)
