"""Compose a "Color Combos" reel from full_sample.mp4 + Pantone cards + model cutouts.

Layers (back → front):
  1. blurred full_sample (gblur)         — back
  2. Pantone card pair (base + contrast) — top, partially occluded by speaker
  3. RVM-matted speaker                  — full frame
  4. caption pill (base+contrast / feels adj)
  5. 4-model cutout row                  — bottom

Driven by SRT timing in assets/full_sample_text.srt. Each color segment is split
into two halves (contrast_a / contrast_b) with a 0.4s crossfade at the boundary.
Outro (segments 7+8) shows speaker + a centered CTA card.

Output: assets/composite_color_combos.mp4
"""
from __future__ import annotations

import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ------------------- config -------------------
W, H = 1080, 1920
FPS = 25
SRC = Path("assets/full_sample.mp4")
OUT = Path("assets/composite_color_combos.mp4")
CARDS_DIR = Path("assets/smm/combo_cards")
CUTOUTS_DIR = Path("assets/smm/models/cutouts")
BLUR_SIGMA = 24
DOWNSAMPLE = 0.25
TRANSITION_S = 0.4

# Color hex (matches assets/smm/combo_cards/card_<key>.png)
HEX = {
    "red": "#d01c1f", "pink": "#f5b0bd", "blue": "#00539c", "yellow": "#f6d155",
    "gray": "#848283", "purple": "#5f4b8b", "black": "#2d2c2f", "white": "#f4f5f0",
    "cream": "#f4d8c6", "navy": "#223a5e", "brown": "#4e403b", "burgundy": "#582b36",
}

# (start, end, base, contrast_a, adj_a, contrast_b, adj_b) — from full_sample_text.srt
SEGMENTS = [
    (0.000,  4.356, "red",    "black", "bold",     "cream",    "elegant"),
    (4.356,  8.712, "pink",   "white", "soft",     "navy",     "refined"),
    (8.712, 13.416, "blue",   "white", "fresh",    "brown",    "expensive"),
    (13.416, 18.295, "yellow", "white", "bright",   "black",    "powerful"),
    (18.295, 23.000, "gray",   "black", "minimal",  "burgundy", "rich"),
    (23.000, 27.878, "purple", "white", "dreamy",   "black",    "dramatic"),
]
OUTRO = (27.878, 33.802)

FONT_BOLD = "/System/Library/Fonts/Helvetica.ttc"


# ------------------- helpers -------------------
def hex_to_rgb(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_BOLD, size, index=1 if bold else 0)
    except OSError:
        return ImageFont.load_default()


def pick_device() -> str:
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


def alpha_paste(base: Image.Image, top: Image.Image, xy: tuple[int, int]) -> None:
    """Alpha-aware paste in place (base must be RGBA or RGB)."""
    base.paste(top, xy, top if top.mode == "RGBA" else None)


def render_caption(base: str, contrast: str, adj: str) -> Image.Image:
    """Render the caption layer: '{BASE} + {CONTRAST}' pill above 'feels {adj}'."""
    canvas = Image.new("RGBA", (W, 280), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Pill (base color background) — "BASE + CONTRAST"
    pill_text = f"{base.upper()} + {contrast.upper()}"
    fpill = font(64)
    bbox = draw.textbbox((0, 0), pill_text, font=fpill)
    pad_x, pad_y = 32, 14
    pw = bbox[2] - bbox[0] + pad_x * 2
    ph = bbox[3] - bbox[1] + pad_y * 2
    px = (W - pw) // 2
    py = 0
    pill_rgb = hex_to_rgb(HEX[base])
    # Light pill if base is dark, contrasting text
    is_dark_base = sum(pill_rgb) / 3 < 128
    text_color = (255, 255, 255) if is_dark_base else (15, 15, 15)
    draw.rounded_rectangle((px, py, px + pw, py + ph), radius=18, fill=pill_rgb)
    draw.text((px + pad_x, py + pad_y - bbox[1]), pill_text, font=fpill, fill=text_color)

    # "feels ADJ" below in white with shadow for legibility
    feel_text = f"feels {adj}"
    ffeel = font(80)
    bbox2 = draw.textbbox((0, 0), feel_text, font=ffeel)
    fw = bbox2[2] - bbox2[0]
    fx = (W - fw) // 2
    fy = py + ph + 20
    # shadow
    draw.text((fx + 3, fy + 3 - bbox2[1]), feel_text, font=ffeel, fill=(0, 0, 0, 180))
    draw.text((fx, fy - bbox2[1]), feel_text, font=ffeel, fill=(255, 255, 255))
    return canvas


def render_cta() -> Image.Image:
    """Outro card: 'FIND YOUR STYLE / COMMENT \"QUIZ\" 💬'."""
    canvas = Image.new("RGBA", (W, 380), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    title = "FIND YOUR STYLE"
    f1 = font(94)
    bb1 = draw.textbbox((0, 0), title, font=f1)
    tx = (W - (bb1[2] - bb1[0])) // 2
    draw.text((tx + 3, 5 - bb1[1]), title, font=f1, fill=(0, 0, 0, 200))
    draw.text((tx, 0 - bb1[1]), title, font=f1, fill=(255, 255, 255))

    sub = 'COMMENT  "QUIZ"  →  BIO'
    f2 = font(72)
    bb2 = draw.textbbox((0, 0), sub, font=f2)
    sw = bb2[2] - bb2[0]
    sh = bb2[3] - bb2[1]
    sx = (W - sw) // 2
    sy = 130
    pad = 28
    draw.rounded_rectangle(
        (sx - pad, sy - 10, sx + sw + pad, sy + sh + 24),
        radius=24, fill=(15, 15, 15, 235),
    )
    draw.text((sx, sy - bb2[1]), sub, font=f2, fill=(255, 255, 255))
    return canvas


def card_overlay(base_key: str, contrast_key: str | None) -> Image.Image:
    """Two-card overlay: base top-left, contrast top-right. Behind speaker."""
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not base_key:
        return canvas

    card_w, card_h = 380, 530
    pad_top = 80

    base_img = Image.open(CARDS_DIR / f"card_{base_key}.png").convert("RGBA")
    base_img = base_img.resize((card_w, card_h), Image.LANCZOS)
    # Slight rotation for editorial feel
    base_rot = base_img.rotate(-3, resample=Image.BICUBIC, expand=True)
    alpha_paste(canvas, base_rot,
                ((W // 2) - card_w - 60 - (base_rot.size[0] - card_w) // 2,
                 pad_top - (base_rot.size[1] - card_h) // 2))

    if contrast_key:
        c_img = Image.open(CARDS_DIR / f"card_{contrast_key}.png").convert("RGBA")
        c_img = c_img.resize((card_w, card_h), Image.LANCZOS)
        c_rot = c_img.rotate(4, resample=Image.BICUBIC, expand=True)
        alpha_paste(canvas, c_rot,
                    ((W // 2) + 60 - (c_rot.size[0] - card_w) // 2,
                     pad_top - (c_rot.size[1] - card_h) // 2))
    return canvas


def models_row(cutouts: list[Path]) -> Image.Image:
    """Bottom row of 4 model cutouts on transparent canvas."""
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    n = len(cutouts)
    if n == 0:
        return canvas
    # Each model fits into ~250 wide × 380 tall slot at bottom
    slot_w, slot_h = 250, 400
    total_w = n * slot_w
    gap = (W - total_w) // (n + 1)
    y_top = H - slot_h - 30
    for i, p in enumerate(cutouts):
        m = Image.open(p).convert("RGBA")
        m.thumbnail((slot_w, slot_h), Image.LANCZOS)
        x = gap + i * (slot_w + gap) + (slot_w - m.size[0]) // 2
        y = y_top + (slot_h - m.size[1])
        alpha_paste(canvas, m, (x, y))
    return canvas


# ------------------- pre-render states -------------------
def build_states() -> list[dict]:
    """Return list of state dicts with back/front overlays + start/end times."""
    cutouts = sorted(CUTOUTS_DIR.glob("*.png"))
    cutouts = [p for p in cutouts if not p.stem.startswith("_")]
    print(f"  found {len(cutouts)} model cutouts")
    rng = random.Random(42)  # reproducible model picks

    states = []
    for (s, e, base, ca, adj_a, cb, adj_b) in SEGMENTS:
        mid = (s + e) / 2
        seg_models = rng.sample(cutouts, k=min(4, len(cutouts)))
        models_layer = models_row(seg_models)
        # half A
        states.append({
            "start": s, "end": mid,
            "back": card_overlay(base, ca),
            "front": _front_layer(render_caption(base, ca, adj_a), models_layer),
        })
        # half B
        states.append({
            "start": mid, "end": e,
            "back": card_overlay(base, cb),
            "front": _front_layer(render_caption(base, cb, adj_b), models_layer),
        })
    # outro
    states.append({
        "start": OUTRO[0], "end": OUTRO[1],
        "back": Image.new("RGBA", (W, H), (0, 0, 0, 0)),
        "front": _outro_front(render_cta()),
    })
    return states


def _front_layer(caption: Image.Image, models: Image.Image) -> Image.Image:
    """Combine caption + models into one front overlay."""
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # Caption near y=900 (just below speaker's chin in 1080×1920)
    alpha_paste(canvas, caption, ((W - caption.size[0]) // 2, 920))
    alpha_paste(canvas, models, (0, 0))  # already positioned in models_row
    return canvas


def _outro_front(cta: Image.Image) -> Image.Image:
    """Outro front: just the CTA card, no models."""
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    alpha_paste(canvas, cta, ((W - cta.size[0]) // 2, 1380))
    return canvas


def state_at(states: list[dict], t: float) -> tuple[int, float]:
    """Return (state_idx, blend_to_next) where blend_to_next ∈ [0, 1].
    blend=0 means fully on state[idx]; blend>0 means crossfading to state[idx+1].
    """
    half = TRANSITION_S / 2
    for i, st in enumerate(states):
        if t < st["end"] - half:
            return i, 0.0
        if t < st["end"] + half:
            # transition window straddles boundary
            return i, (t - (st["end"] - half)) / TRANSITION_S
    return len(states) - 1, 0.0


def blend_overlay(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Linear blend of two RGBA uint8 arrays."""
    if w <= 0.0: return a
    if w >= 1.0: return b
    return (a.astype(np.float32) * (1 - w) + b.astype(np.float32) * w).astype(np.uint8)


def composite_rgba_over_rgb(bg_rgb: np.ndarray, top_rgba: np.ndarray) -> np.ndarray:
    """Composite uint8 RGBA over uint8 RGB; return uint8 RGB."""
    alpha = top_rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = top_rgba[..., :3].astype(np.float32)
    out = rgb * alpha + bg_rgb.astype(np.float32) * (1 - alpha)
    return out.astype(np.uint8)


def composite_rgba_over_rgba(bg_rgba: np.ndarray, top_rgba: np.ndarray) -> np.ndarray:
    """Standard 'A over B' alpha compositing for two RGBA uint8 arrays."""
    a_t = top_rgba[..., 3:4].astype(np.float32) / 255.0
    a_b = bg_rgba[..., 3:4].astype(np.float32) / 255.0
    a_o = a_t + a_b * (1 - a_t)
    rgb_o = (top_rgba[..., :3].astype(np.float32) * a_t
             + bg_rgba[..., :3].astype(np.float32) * a_b * (1 - a_t)) / np.clip(a_o, 1e-6, 1)
    out = np.dstack([rgb_o.astype(np.uint8), (a_o * 255).astype(np.uint8)])
    return out


# ------------------- main -------------------
def main() -> int:
    if not SRC.exists(): sys.exit(f"missing {SRC}")
    if not CARDS_DIR.exists(): sys.exit(f"missing {CARDS_DIR}")
    if not CUTOUTS_DIR.exists(): sys.exit(f"missing {CUTOUTS_DIR}")

    device = pick_device()
    print(f"device={device}, output={OUT}")

    print("pre-rendering overlay states…")
    states = build_states()
    # numpy versions for fast blending
    backs_np = [np.asarray(s["back"]) for s in states]
    fronts_np = [np.asarray(s["front"]) for s in states]
    # boundary times for state_at
    boundary_states = [{"end": s["end"]} for s in states]
    print(f"  built {len(states)} states")

    print("loading RVM/mobilenetv3…")
    model = torch.hub.load(
        "PeterL1n/RobustVideoMatting", "mobilenetv3", trust_repo=True
    ).to(device).eval()

    # Two ffmpeg input pipes from the same source: one clean, one blurred
    src_proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(SRC),
         "-r", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=10**8,
    )
    bg_proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(SRC),
         "-vf", f"gblur=sigma={BLUR_SIGMA}", "-r", str(FPS),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=10**8,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    silent_out = OUT.with_suffix(".silent.mp4")
    enc_proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
         str(silent_out)],
        stdin=subprocess.PIPE,
    )

    fbytes = W * H * 3
    rec = [None] * 4
    t0 = time.time()
    i = 0
    with torch.no_grad():
        while True:
            sb = src_proc.stdout.read(fbytes)
            if len(sb) < fbytes: break
            bb = bg_proc.stdout.read(fbytes)
            t = i / FPS

            src_np = np.frombuffer(sb, dtype=np.uint8).reshape(H, W, 3).copy()
            bg_np = np.frombuffer(bb, dtype=np.uint8).reshape(H, W, 3).copy()

            # RVM matte
            src_t = torch.from_numpy(src_np).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255
            fgr, pha, *rec = model(src_t, *rec, DOWNSAMPLE)
            fgr_np = (fgr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
            pha_np = (pha.squeeze().clamp(0, 1) * 255).byte().cpu().numpy()
            speaker_rgba = np.dstack([fgr_np, pha_np])

            # Pick state(s)
            idx, w_next = state_at(boundary_states, t)
            nxt = min(idx + 1, len(states) - 1)
            back = blend_overlay(backs_np[idx], backs_np[nxt], w_next)
            front = blend_overlay(fronts_np[idx], fronts_np[nxt], w_next)

            # Composite: bg → back → speaker → front
            frame = composite_rgba_over_rgb(bg_np, back)
            frame = composite_rgba_over_rgb(frame, speaker_rgba)
            frame = composite_rgba_over_rgb(frame, front)

            enc_proc.stdin.write(frame.tobytes())
            i += 1
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  frame {i}/845  ({el:.1f}s, {i/el:.2f}fps)")

    enc_proc.stdin.close()
    enc_proc.wait()
    src_proc.wait(); bg_proc.terminate()
    print(f"silent composite: {silent_out}  [{i} frames in {time.time()-t0:.1f}s]")

    print("muxing audio…")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", str(silent_out), "-i", str(SRC),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-map", "0:v:0", "-map", "1:a:0", "-shortest", str(OUT)],
        check=True,
    )
    silent_out.unlink()
    print(f"DONE: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
