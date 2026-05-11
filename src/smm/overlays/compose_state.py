"""Per-state per-element overlay PNG generators.

A `StateSpec` describes one timeline slot (a half of a segment, or the outro).
Five per-element renderers produce independent RGBA layers for that slot:
`render_left_card_state`, `render_right_card_state`, `render_caption_state`,
`render_models_row_state`, and `render_cta_state`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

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


def render_caption(
    *, base: str, contrast: str, adj: str,
    canvas_w: int, palette: Palette,
) -> Image.Image:
    """Pill `{BASE} + {CONTRAST}` over `feels {adj}` on a transparent strip."""
    canvas = Image.new("RGBA", (canvas_w, 280), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    pill_text = f"{base.upper()} + {contrast.upper()}"
    fpill = _font(64)
    bbox = draw.textbbox((0, 0), pill_text, font=fpill)
    pad_x, pad_y = 32, 14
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


def render_cta(
    *,
    title: str = "FIND YOUR STYLE",
    subtitle: str = 'COMMENT "QUIZ" TO BIO',
    canvas_w: int = 1080,
) -> Image.Image:
    """Outro CTA overlay with configurable title and subtitle pill."""
    canvas = Image.new("RGBA", (canvas_w, 380), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    f1 = _font(94)
    bb1 = draw.textbbox((0, 0), title, font=f1)
    tx = (canvas_w - (bb1[2] - bb1[0])) // 2
    draw.text((tx + 3, 5 - bb1[1]), title, font=f1, fill=(0, 0, 0, 200))
    draw.text((tx, 0 - bb1[1]), title, font=f1, fill=(255, 255, 255))
    f2 = _font(72)
    bb2 = draw.textbbox((0, 0), subtitle, font=f2)
    sw, sh = bb2[2] - bb2[0], bb2[3] - bb2[1]
    sx = (canvas_w - sw) // 2
    sy = 130
    pad = 28
    draw.rounded_rectangle((sx - pad, sy - 10, sx + sw + pad, sy + sh + 24),
                            radius=24, fill=(15, 15, 15, 235))
    draw.text((sx, sy - bb2[1]), subtitle, font=f2, fill=(255, 255, 255))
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


def render_cta_state(
    spec: StateSpec, *,
    canvas_size: tuple[int, int],
    cta_y: int = 1380,
    cta_title: str | None = None,
    cta_subtitle: str | None = None,
) -> Image.Image:
    """CTA layer for one state. Non-outro → fully transparent."""
    W, H = canvas_size
    if spec.kind != "outro":
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cta_kwargs: dict[str, Any] = {"canvas_w": W}
    if cta_title is not None:
        cta_kwargs["title"] = cta_title
    if cta_subtitle is not None:
        cta_kwargs["subtitle"] = cta_subtitle
    cta = render_cta(**cta_kwargs)
    _alpha_paste(canvas, cta, ((W - cta.size[0]) // 2, cta_y))
    return canvas


def render_endcard_mockup_state(
    spec: StateSpec, *,
    mockup_path: Path,
    mockup_box: tuple[int, int, int, int],
    canvas_size: tuple[int, int],
) -> Image.Image:
    """Mockup PNG layer for the outro state (FB7).

    Non-outro states return a fully transparent canvas (used as a no-op layer
    in the compositor's per-state PNG list).

    The mockup is loaded as RGBA, scaled fit-inside `mockup_box` (aspect
    preserved via thumbnail), then centered within the box on a transparent
    canvas-sized layer.
    """
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if spec.kind != "outro":
        return canvas
    x0, y0, x1, y1 = mockup_box
    box_w, box_h = x1 - x0, y1 - y0
    m = Image.open(mockup_path).convert("RGBA")
    m.thumbnail((box_w, box_h), Image.LANCZOS)
    paste_x = x0 + (box_w - m.size[0]) // 2
    paste_y = y0 + (box_h - m.size[1]) // 2
    _alpha_paste(canvas, m, (paste_x, paste_y))
    return canvas


def render_endcard_hero_state(
    spec: StateSpec, *,
    hero_cutout: Path,
    hero_box: tuple[int, int, int, int],
    canvas_size: tuple[int, int],
) -> Image.Image:
    """Hero cutout layer for the outro state (FB7).

    Non-outro → fully transparent canvas (no-op layer).

    The cutout is alpha-bbox-cropped (so transparent borders don't bias
    placement), scaled so the visible body height fits ``hero_box`` height
    (with the shared ``MAX_UPSCALE`` clamp), bottom-anchored at
    ``hero_box[3]``, horizontally centered on
    ``(hero_box[0] + hero_box[2]) // 2``.
    """
    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if spec.kind != "outro":
        return canvas
    x0, y0, x1, y1 = hero_box
    target_h_max = y1 - y0
    m = Image.open(hero_cutout).convert("RGBA")
    bbox = m.split()[-1].getbbox()
    if bbox is None:
        return canvas  # fully-transparent input — nothing to draw
    m = m.crop(bbox)
    desired_scale = target_h_max / m.size[1]
    scale = min(desired_scale, MAX_UPSCALE)
    new_w = max(1, round(m.size[0] * scale))
    new_h = max(1, round(m.size[1] * scale))
    m = m.resize((new_w, new_h), Image.LANCZOS)
    center_x = (x0 + x1) // 2
    paste_x = center_x - new_w // 2
    paste_y = y1 - new_h
    _alpha_paste(canvas, m, (paste_x, paste_y))
    return canvas
