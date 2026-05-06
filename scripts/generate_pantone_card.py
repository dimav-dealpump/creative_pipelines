"""Render a Pantone-style color card given a hex color and name.

Looks up colors from assets/smm/pantone_colors.json (slugified names + hex)
or accepts manual --hex / --label overrides.

Usage:
    # Lookup by slugified name from the dataset:
    python scripts/generate_pantone_card.py --name very-peri

    # Random pick from the dataset:
    python scripts/generate_pantone_card.py --random

    # Manual color:
    python scripts/generate_pantone_card.py --hex "#FF5733" --label "Sunset Orange"

    # Gallery of N random cards in a grid:
    python scripts/generate_pantone_card.py --gallery 6

Output defaults to assets/smm/pantone_<slug>.png (or pantone_gallery.png).

Note: "PANTONE" is a trademark of Pantone LLC. The wordmark on the rendered
card is for stylistic reference only — review usage rights before publishing
commercially.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA_PATH = Path("assets/smm/pantone_colors.json")
OUT_DIR = Path("assets/smm")

# macOS system fonts — fall back through these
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


def load_dataset() -> dict[str, str]:
    """Return {slug: hex} from the Pantone dataset."""
    if not DATA_PATH.exists():
        sys.exit(f"ERROR: {DATA_PATH} not found. Re-download dataset.")
    raw = json.loads(DATA_PATH.read_text())
    return dict(zip(raw["names"], raw["values"]))


def slug_to_display(slug: str) -> str:
    return slug.replace("-", " ").title()


def parse_hex(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"hex must be 6 chars, got: {s}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def pick_font(candidates: list[str], size: int, bold_idx: int = 0) -> ImageFont.FreeTypeFont:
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
    """Render one Pantone-style card. Top 78% color block, bottom footer with text."""
    W, H = size
    rgb = parse_hex(hex_color)

    # Outer canvas: subtle off-white background to suggest "paper / chip on surface"
    canvas = Image.new("RGB", (W, H), (245, 245, 244))

    # Card geometry: small outer margin, no shadow for the simple version
    margin = int(min(W, H) * 0.04)
    card_w = W - margin * 2
    card_h = H - margin * 2

    # Color block height: 78% of card. Footer: remaining 22%.
    color_h = int(card_h * 0.78)
    footer_h = card_h - color_h

    # Drop a subtle shadow under the card
    shadow = Image.new("RGBA", (card_w + 24, card_h + 24), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rectangle(
        [(12, 12), (card_w + 12, card_h + 12)],
        fill=(0, 0, 0, 38),
    )
    shadow = shadow.filter(__import__("PIL.ImageFilter", fromlist=["GaussianBlur"]).GaussianBlur(8))
    canvas.paste(shadow, (margin - 12, margin - 12), shadow)

    # Color block
    block = Image.new("RGB", (card_w, color_h), rgb)
    canvas.paste(block, (margin, margin))
    # White footer
    footer = Image.new("RGB", (card_w, footer_h), (255, 255, 255))
    canvas.paste(footer, (margin, margin + color_h))

    # ---- Footer text ----
    draw = ImageDraw.Draw(canvas)

    # Sizes scaled to canvas height
    sz_brand = max(int(footer_h * 0.13), 24)
    sz_label = max(int(footer_h * 0.30), 36)
    sz_meta = max(int(footer_h * 0.13), 22)

    f_brand = pick_font(FONT_BOLD_CANDIDATES, sz_brand, bold_idx=1)
    f_label = pick_font(FONT_BOLD_CANDIDATES, sz_label, bold_idx=1)
    f_meta = pick_font(FONT_REGULAR_CANDIDATES, sz_meta, bold_idx=0)

    pad_x = int(card_w * 0.06)
    pad_y_top = int(footer_h * 0.18)
    fy = margin + color_h + pad_y_top

    # PANTONE wordmark
    draw.text((margin + pad_x, fy), "PANTONE®", fill=(0, 0, 0), font=f_brand)

    # Color name (label) below the wordmark
    fy_label = fy + sz_brand + int(footer_h * 0.10)
    draw.text((margin + pad_x, fy_label), label, fill=(0, 0, 0), font=f_label)

    # Hex / code line under the label
    fy_meta = fy_label + sz_label + int(footer_h * 0.06)
    meta_text = f"{code} · {hex_color.upper()}" if code else hex_color.upper()
    draw.text((margin + pad_x, fy_meta), meta_text, fill=(70, 70, 70), font=f_meta)

    return canvas


def build_gallery(n: int, dataset: dict[str, str]) -> Image.Image:
    """Render N random cards in a grid."""
    cols = 3 if n >= 3 else n
    rows = (n + cols - 1) // cols
    card_w, card_h = 540, 675  # half size each
    pad = 20
    grid_w = cols * card_w + (cols + 1) * pad
    grid_h = rows * card_h + (rows + 1) * pad
    grid = Image.new("RGB", (grid_w, grid_h), (240, 240, 238))

    sample = random.sample(list(dataset.items()), n)
    for i, (slug, hx) in enumerate(sample):
        card = render_card(hx, slug_to_display(slug), size=(card_w, card_h))
        r, c = divmod(i, cols)
        x = pad + c * (card_w + pad)
        y = pad + r * (card_h + pad)
        grid.paste(card, (x, y))
    return grid


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--name", help="Slug from pantone_colors.json (e.g. very-peri)")
    g.add_argument("--hex", help="Manual hex color (with or without #)")
    g.add_argument("--random", action="store_true", help="Pick a random color")
    g.add_argument("--gallery", type=int, metavar="N", help="Generate N-card grid preview")
    p.add_argument("--label", help="Override display label (only with --hex)")
    p.add_argument("--code", help="Optional Pantone code line (e.g. '17-3938 TPX')")
    p.add_argument("--out", type=Path, help="Output PNG path")
    p.add_argument("--width", type=int, default=1080, help="Card width")
    p.add_argument("--height", type=int, default=1350, help="Card height (4:5 default)")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.gallery:
        ds = load_dataset()
        grid = build_gallery(args.gallery, ds)
        out = args.out or OUT_DIR / "pantone_gallery.png"
        grid.save(out, optimize=True)
        print(f"DONE: {out}  ({grid.size[0]}x{grid.size[1]})")
        return 0

    if args.random:
        ds = load_dataset()
        slug, hx = random.choice(list(ds.items()))
        label = slug_to_display(slug)
    elif args.name:
        ds = load_dataset()
        if args.name not in ds:
            sys.exit(f"ERROR: '{args.name}' not in dataset. Try --gallery to browse.")
        slug = args.name
        hx = ds[slug]
        label = slug_to_display(slug)
    else:  # --hex
        hx = args.hex if args.hex.startswith("#") else f"#{args.hex}"
        label = args.label or hx.upper()
        slug = label.lower().replace(" ", "-")

    card = render_card(hx, label, code=args.code, size=(args.width, args.height))
    out = args.out or OUT_DIR / f"pantone_{slug}.png"
    card.save(out, optimize=True)
    print(f"DONE: {out}  ({card.size[0]}x{card.size[1]})  hex={hx}  label={label!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
