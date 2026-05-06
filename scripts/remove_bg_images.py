"""Remove backgrounds from a directory of model/portrait images using RVM.

Reuses the same RVM checkpoint as scripts/test_rvm_matte.py (mobilenetv3 by
default; pass --variant resnet50 for higher-quality stills if needed).
Writes matted PNGs with straight (non-premultiplied) alpha into <out>/.

Also writes a checkerboard-preview grid so you can eyeball edge quality in
one image without opening each PNG.

Usage:
    python scripts/remove_bg_images.py [--src assets/smm/models]
                                       [--out assets/smm/models/cutouts]
                                       [--variant mobilenetv3|resnet50]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def matte_image(model, img: Image.Image, device: str, downsample: float) -> Image.Image:
    """Run RVM on one PIL image, return RGBA PIL image with alpha cutout."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)  # H x W x 3
    H, W, _ = arr.shape
    src = torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    with torch.no_grad():
        fgr, pha, *_ = model(src, None, None, None, None, downsample)
    fgr_np = (fgr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
    pha_np = (pha.squeeze().clamp(0, 1) * 255).byte().cpu().numpy()
    rgba = np.dstack([fgr_np, pha_np])  # H x W x 4
    return Image.fromarray(rgba, mode="RGBA")


def checkerboard(size: tuple[int, int], cell: int = 24) -> Image.Image:
    """Generate a checkerboard background for previewing alpha cutouts."""
    W, H = size
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    a, b = 220, 240
    for y in range(0, H, cell):
        for x in range(0, W, cell):
            c = a if ((x // cell + y // cell) & 1) else b
            arr[y:y + cell, x:x + cell] = c
    return Image.fromarray(arr, mode="RGB")


def build_preview_grid(rgbas: list[Image.Image], cols: int = 5) -> Image.Image:
    """Composite each RGBA cutout onto a checkerboard, then arrange in a grid."""
    cell_w, cell_h = 360, 540
    pad = 16
    rows = (len(rgbas) + cols - 1) // cols
    grid_w = cols * cell_w + (cols + 1) * pad
    grid_h = rows * cell_h + (rows + 1) * pad
    grid = Image.new("RGB", (grid_w, grid_h), (32, 32, 32))
    for i, im in enumerate(rgbas):
        thumb = im.copy()
        thumb.thumbnail((cell_w, cell_h), Image.LANCZOS)
        bg = checkerboard(thumb.size)
        bg.paste(thumb, (0, 0), thumb)  # alpha-aware paste
        r, c = divmod(i, cols)
        x = pad + c * (cell_w + pad) + (cell_w - thumb.size[0]) // 2
        y = pad + r * (cell_h + pad) + (cell_h - thumb.size[1]) // 2
        grid.paste(bg, (x, y))
    return grid


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=Path("assets/smm/models"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--variant", choices=("mobilenetv3", "resnet50"), default="mobilenetv3")
    p.add_argument("--downsample", type=float, default=0.5)
    p.add_argument("--preview", type=Path, default=None,
                   help="Path for checkerboard preview grid (default: <out>/_preview.png)")
    args = p.parse_args()

    if not args.src.is_dir():
        sys.exit(f"ERROR: {args.src} is not a directory")
    out_dir = args.out or args.src / "cutouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_path = args.preview or out_dir / "_preview.png"

    files = sorted(f for f in args.src.iterdir() if f.suffix.lower() in IMG_EXTS)
    if not files:
        sys.exit(f"ERROR: no images found in {args.src}")
    print(f"found {len(files)} images in {args.src}")

    device = pick_device()
    print(f"device={device}, variant={args.variant}, downsample={args.downsample}")
    print(f"loading RVM/{args.variant}…")
    model = torch.hub.load(
        "PeterL1n/RobustVideoMatting", args.variant, trust_repo=True
    ).to(device).eval()

    rgbas: list[Image.Image] = []
    t0 = time.time()
    for i, f in enumerate(files, 1):
        img = Image.open(f)
        rgba = matte_image(model, img, device, args.downsample)
        out_path = out_dir / f"{f.stem}.png"
        rgba.save(out_path, optimize=True)
        rgbas.append(rgba)
        print(f"  [{i:>3}/{len(files)}] {f.name} → {out_path.name}  ({rgba.size[0]}x{rgba.size[1]})")

    preview = build_preview_grid(rgbas)
    preview.save(preview_path, optimize=True)
    print(f"\npreview grid: {preview_path}  ({preview.size[0]}x{preview.size[1]})")
    print(f"total: {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
