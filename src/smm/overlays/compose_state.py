"""Per-state per-element overlay PNG generators.

A `StateSpec` describes one timeline slot (a half of a segment, or the outro).
Four per-element renderers produce independent RGBA layers for that slot:
`render_left_card_state`, `render_right_card_state`, `render_caption_state`,
and `render_models_row_state`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from smm.overlays.pantone_card import (
    FONT_BOLD_CANDIDATES, _pick_font, _parse_hex, _alpha_paste,
    render_left_card_overlay, render_right_card_overlay,
)
from smm.pantone import Palette


@dataclass
class StateSpec:
    kind: str                    # "halfA" | "halfB" | "outro"
    start_s: float
    end_s: float
    base: Optional[str]
    contrast: Optional[str]
    adj: Optional[str]


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    return _pick_font(FONT_BOLD_CANDIDATES, size, bold_idx=1 if bold else 0)


# Caption-pill auto-fit bounds. The curated palette (pre ADR-015) was short
# enough that 64px always fit a 1080-wide frame; the expanded xkcd palette
# has long multi-word names ("sunshine yellow + chocolate brown") that
# overflowed and clipped at both edges. We shrink the font (never below a
# readable floor) so the pill always fits, while leaving names that already
# fit at 64px byte-identical (same size -> same bbox -> same pixels).
_PILL_FONT_MAX = 64
_PILL_FONT_MIN = 30


def _fit_font(
    draw: ImageDraw.ImageDraw, text: str, *, max_width: int,
    max_size: int = _PILL_FONT_MAX, min_size: int = _PILL_FONT_MIN,
) -> ImageFont.FreeTypeFont:
    """Largest bold font in [min_size, max_size] whose `text` width fits
    `max_width`. Returns `max_size` when it already fits (no-op for short
    names → byte-stable); clamps at `min_size` for pathological lengths."""
    for size in range(max_size, min_size - 1, -1):
        f = _font(size)
        b = draw.textbbox((0, 0), text, font=f)
        if b[2] - b[0] <= max_width:
            return f
    return _font(min_size)


def render_caption(
    *, base: str, contrast: str, adj: str,
    canvas_w: int, palette: Palette,
) -> Image.Image:
    """Pill `{BASE} + {CONTRAST}` over `feels {adj}` on a transparent strip."""
    canvas = Image.new("RGBA", (canvas_w, 280), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    pill_text = f"{base.upper()} + {contrast.upper()}"
    pad_x, pad_y = 32, 14
    # Keep the pill (incl. padding) at least this far from each frame edge.
    safe_margin = 24
    max_text_w = canvas_w - 2 * safe_margin - 2 * pad_x
    fpill = _fit_font(draw, pill_text, max_width=max_text_w)
    bbox = draw.textbbox((0, 0), pill_text, font=fpill)
    pw = bbox[2] - bbox[0] + pad_x * 2
    ph = bbox[3] - bbox[1] + pad_y * 2
    px = (canvas_w - pw) // 2
    py = 0
    pill_rgb = _parse_hex(palette[base])
    text_color = (255, 255, 255) if sum(pill_rgb) / 3 < 128 else (15, 15, 15)
    draw.rounded_rectangle((px, py, px + pw, py + ph), radius=18, fill=pill_rgb)
    draw.text((px + pad_x, py + pad_y - bbox[1]), pill_text, font=fpill, fill=text_color)
    feel_text = f"feels {adj}"
    ffeel = _font(80)
    bbox2 = draw.textbbox((0, 0), feel_text, font=ffeel)
    fw = bbox2[2] - bbox2[0]
    fx = (canvas_w - fw) // 2
    fy = py + ph + 20
    draw.text((fx + 3, fy + 3 - bbox2[1]), feel_text, font=ffeel, fill=(0, 0, 0, 180))
    draw.text((fx, fy - bbox2[1]), feel_text, font=ffeel, fill=(255, 255, 255))
    return canvas



MAX_UPSCALE = 2.0
"""Maximum upward scale factor applied to a cropped cutout when fitting
to slot_h in render_models_row. Prevents pathological inflation of
tiny-bbox inputs (e.g. head-only crops) by 5×+. When the clamp engages,
the cutout is bottom-anchored within the slot.
"""


def compute_model_row_step(*, slot_w: int, n: int, overlap: float) -> tuple[int, int]:
    """Step (px between adjacent slot left edges) and total row width."""
    step = int(slot_w * (1 - overlap))
    total_w = step * (n - 1) + slot_w if n > 0 else 0
    return step, total_w


def render_models_row(
    cutouts: list[Path],
    *,
    canvas_size: tuple[int, int],
    slot_w: int, slot_h: int, overlap: float, y_offset: int,
) -> Image.Image:
    """Bottom-anchored row of model cutouts at evenly-spaced canvas-width fractions.

    Slot centers land at i*W/(n+1) for i in 1..n. With n=4 → 20/40/60/80% of W.

    Each cutout is cropped to its alpha bounding box (so the visible person —
    not the PNG canvas — is what we're laying out), then resized so the
    cropped image's height equals `slot_h` exactly. Heads share `y_top`,
    feet share `y_top + slot_h`. Width is whatever the source's body
    proportions dictate; adjacent slots may overlap horizontally and that's
    intentional.

    `MAX_UPSCALE = 2.0` clamps pathological inputs (e.g. a head-only crop
    that would otherwise be inflated 5×). When the clamp engages,
    `target_h < slot_h`; the cutout is bottom-anchored within the slot,
    so its head sits below `y_top` but its feet still share `y_top + slot_h`.

    The `overlap` parameter is retained for brief-schema compatibility but is
    a no-op; spacing is determined by canvas width and n.
    """
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    n = len(cutouts)
    if n == 0:
        return canvas
    step = W // (n + 1)
    y_top = H - slot_h - y_offset
    for i, p in enumerate(cutouts):
        m = Image.open(p).convert("RGBA")
        alpha_bbox = m.split()[-1].getbbox()
        if alpha_bbox is None:
            continue  # fully-transparent cutout — skip, don't crash
        m = m.crop(alpha_bbox)
        desired_scale = slot_h / m.size[1]
        scale = min(desired_scale, MAX_UPSCALE)
        target_w = max(1, round(m.size[0] * scale))
        target_h = max(1, round(m.size[1] * scale))
        m = m.resize((target_w, target_h), Image.LANCZOS)
        center_x = step * (i + 1)
        x = center_x - target_w // 2
        y = y_top + (slot_h - target_h)
        _alpha_paste(canvas, m, (x, y))
    return canvas


def render_left_card_state(
    spec: StateSpec, *,
    palette: Palette,
    canvas_size: tuple[int, int],
    cards_dir: Path | None = None,
) -> Image.Image:
    """Left Pantone card layer for one state. Outro → fully transparent."""
    if spec.kind == "outro":
        return Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    assert spec.base is not None
    kwargs: dict = dict(base=spec.base, palette=palette, canvas_size=canvas_size)
    if cards_dir is not None:
        kwargs["cards_dir"] = cards_dir
    return render_left_card_overlay(**kwargs)


def render_right_card_state(
    spec: StateSpec, *,
    palette: Palette,
    canvas_size: tuple[int, int],
    cards_dir: Path | None = None,
) -> Image.Image:
    """Right Pantone card layer for one state. Outro → fully transparent."""
    if spec.kind == "outro":
        return Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    assert spec.contrast is not None
    kwargs: dict = dict(contrast=spec.contrast, palette=palette, canvas_size=canvas_size)
    if cards_dir is not None:
        kwargs["cards_dir"] = cards_dir
    return render_right_card_overlay(**kwargs)


def render_caption_state(
    spec: StateSpec, *,
    palette: Palette,
    canvas_size: tuple[int, int],
    caption_y: int = 920,
) -> Image.Image:
    """Caption layer for one state. Outro → fully transparent."""
    W, H = canvas_size
    if spec.kind == "outro":
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not (spec.base and spec.contrast and spec.adj):
        raise ValueError(
            f"render_caption_state requires non-empty base/contrast/adj for "
            f"non-outro state; got base={spec.base!r}, contrast={spec.contrast!r}, "
            f"adj={spec.adj!r}"
        )
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cap = render_caption(
        base=spec.base, contrast=spec.contrast, adj=spec.adj,
        canvas_w=W, palette=palette,
    )
    _alpha_paste(canvas, cap, ((W - cap.size[0]) // 2, caption_y))
    return canvas


def render_models_row_state(
    spec: StateSpec, *,
    cutouts: list[Path],
    canvas_size: tuple[int, int],
    slot_w: int, slot_h: int, overlap: float, y_offset: int,
) -> Image.Image:
    """Model row layer for one state. Outro → fully transparent."""
    W, H = canvas_size
    if spec.kind == "outro":
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    return render_models_row(
        cutouts, canvas_size=(W, H),
        slot_w=slot_w, slot_h=slot_h, overlap=overlap, y_offset=y_offset,
    )

