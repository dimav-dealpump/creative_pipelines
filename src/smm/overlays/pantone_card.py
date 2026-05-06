"""Pantone-style color card renderer + per-element card overlays.

`render_card` is ported from scripts/generate_pantone_card.py (visual design
preserved). `render_left_card_overlay` and `render_right_card_overlay` produce
single-card transparent canvases used as per-element layers by the compositor.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from smm.pantone import Palette
from smm.paths import CARDS_DIR

FONT_BOLD_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
]
FONT_REGULAR_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
]

def _parse_hex(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"hex must be 6 chars, got: {s!r}")
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError as e:
        raise ValueError(f"hex contains non-hex chars: {s!r}") from e


def _pick_font(candidates: list[str], size: int, bold_idx: int = 0):
    for path in candidates:
        try:
            if path.endswith(".ttc"):
                return ImageFont.truetype(path, size, index=bold_idx)
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def render_card(
    hex_color: str,
    label: str,
    code: str | None = None,
    size: tuple[int, int] = (1080, 1350),
) -> Image.Image:
    """Render a single Pantone-style card. Visual design matches the POC."""
    W, H = size
    rgb = _parse_hex(hex_color)

    canvas = Image.new("RGB", (W, H), (245, 245, 244))
    margin = int(min(W, H) * 0.04)
    card_w = W - margin * 2
    card_h = H - margin * 2
    color_h = int(card_h * 0.78)
    footer_h = card_h - color_h

    shadow = Image.new("RGBA", (card_w + 24, card_h + 24), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rectangle([(12, 12), (card_w + 12, card_h + 12)], fill=(0, 0, 0, 38))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    canvas.paste(shadow, (margin - 12, margin - 12), shadow)

    canvas.paste(Image.new("RGB", (card_w, color_h), rgb), (margin, margin))
    canvas.paste(Image.new("RGB", (card_w, footer_h), (255, 255, 255)),
                 (margin, margin + color_h))

    draw = ImageDraw.Draw(canvas)
    sz_brand = max(int(footer_h * 0.13), 24)
    sz_label = max(int(footer_h * 0.30), 36)
    sz_meta = max(int(footer_h * 0.13), 22)

    f_brand = _pick_font(FONT_BOLD_CANDIDATES, sz_brand, bold_idx=1)
    f_label = _pick_font(FONT_BOLD_CANDIDATES, sz_label, bold_idx=1)
    f_meta = _pick_font(FONT_REGULAR_CANDIDATES, sz_meta, bold_idx=0)

    pad_x = int(card_w * 0.06)
    pad_y_top = int(footer_h * 0.18)
    fy = margin + color_h + pad_y_top
    draw.text((margin + pad_x, fy), "PANTONE®", fill=(0, 0, 0), font=f_brand)
    fy_label = fy + sz_brand + int(footer_h * 0.10)
    draw.text((margin + pad_x, fy_label), label, fill=(0, 0, 0), font=f_label)
    fy_meta = fy_label + sz_label + int(footer_h * 0.06)
    meta_text = f"{code} · {hex_color.upper()}" if code else hex_color.upper()
    draw.text((margin + pad_x, fy_meta), meta_text, fill=(70, 70, 70), font=f_meta)
    return canvas


def _alpha_paste(base: Image.Image, top: Image.Image, xy: tuple[int, int]) -> None:
    base.paste(top, xy, top if top.mode == "RGBA" else None)


def render_left_card_overlay(
    *,
    base: str,
    palette: Palette,
    canvas_size: tuple[int, int] = (1080, 1920),
    cards_dir: Path = CARDS_DIR,
    card_size: tuple[int, int] = (380, 530),
) -> Image.Image:
    """Left Pantone card on a transparent canvas. -3° rotation; same x/y placement
    as the previous combined `render_segment_back_overlay`.

    Validates `base` against the palette (raises UnknownColorError on miss).
    """
    base_hex = palette[base]
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    card_w, card_h = card_size
    pad_top = 80

    def _load_or_render(name: str, hex_color: str) -> Image.Image:
        p = cards_dir / f"card_{name}.png"
        if p.exists():
            return Image.open(p).convert("RGBA").resize((card_w, card_h), Image.LANCZOS)
        return render_card(hex_color, name.title(), size=(card_w, card_h)).convert("RGBA")

    base_img = _load_or_render(base, base_hex)
    base_rot = base_img.rotate(-3, resample=Image.BICUBIC, expand=True)
    _alpha_paste(canvas, base_rot,
                 ((W // 2) - card_w - 60 - (base_rot.size[0] - card_w) // 2,
                  pad_top - (base_rot.size[1] - card_h) // 2))
    return canvas


def render_right_card_overlay(
    *,
    contrast: str,
    palette: Palette,
    canvas_size: tuple[int, int] = (1080, 1920),
    cards_dir: Path = CARDS_DIR,
    card_size: tuple[int, int] = (380, 530),
) -> Image.Image:
    """Right Pantone card on a transparent canvas. +4° rotation; same x/y
    placement as the previous combined `render_segment_back_overlay`.

    Validates `contrast` against the palette (raises UnknownColorError on miss).
    """
    contrast_hex = palette[contrast]
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    card_w, card_h = card_size
    pad_top = 80

    def _load_or_render(name: str, hex_color: str) -> Image.Image:
        p = cards_dir / f"card_{name}.png"
        if p.exists():
            return Image.open(p).convert("RGBA").resize((card_w, card_h), Image.LANCZOS)
        return render_card(hex_color, name.title(), size=(card_w, card_h)).convert("RGBA")

    c_img = _load_or_render(contrast, contrast_hex)
    c_rot = c_img.rotate(4, resample=Image.BICUBIC, expand=True)
    _alpha_paste(canvas, c_rot,
                 ((W // 2) + 60 - (c_rot.size[0] - card_w) // 2,
                  pad_top - (c_rot.size[1] - card_h) // 2))
    return canvas
