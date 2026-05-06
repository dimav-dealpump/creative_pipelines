"""Color-Combos compositing — ffmpeg-native pipeline.

Three steps:
    1. Generate matted speaker MOV (ProRes 4444 with alpha) via RVM — cached
       at assets/full_sample_matted.mov, skipped if already present.
    2. Pre-render 13 back-overlay + 13 front-overlay PNGs to
       assets/smm/combo_overlays/.
    3. Single ffmpeg filter_complex composites all layers with crossfade
       transitions (0.4s) and muxes the original audio.

The state machine + per-state overlay design is the same as
scripts/build_color_combos.py (see docs/color_combos_python_compose.md).
The difference: compositing runs in ffmpeg's filter graph, not a Python
frame loop, so it's many times faster and idiomatic to the rest of the
project's ffmpeg-driven pipeline.

Usage:
    python scripts/build_color_combos_ffmpeg.py [--rebuild-matte] [--rebuild-overlays]
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# ------------------- config -------------------
W, H = 1080, 1920
FPS = 25
TRANSITION_S = 0.4

SRC = Path("assets/full_sample.mp4")
MATTED_MOV = Path("assets/full_sample_matted.mov")
OVERLAYS_DIR = Path("assets/smm/combo_overlays")
CARDS_DIR = Path("assets/smm/combo_cards")
CUTOUTS_DIR = Path("assets/smm/models/cutouts")
OUT = Path("assets/composite_color_combos_v2.mp4")

BLUR_SIGMA = 24
DOWNSAMPLE = 0.25

HEX = {
    "red": "#d01c1f", "pink": "#f5b0bd", "blue": "#00539c", "yellow": "#f6d155",
    "gray": "#848283", "purple": "#5f4b8b", "black": "#2d2c2f", "white": "#f4f5f0",
    "cream": "#f4d8c6", "navy": "#223a5e", "brown": "#4e403b", "burgundy": "#582b36",
}

SEGMENTS = [
    (0.000,  4.356, "red",    "black", "bold",     "cream",    "elegant"),
    (4.356,  8.712, "pink",   "white", "soft",     "navy",     "refined"),
    (8.712, 13.416, "blue",   "white", "fresh",    "brown",    "expensive"),
    (13.416, 18.295, "yellow", "white", "bright",  "black",    "powerful"),
    (18.295, 23.000, "gray",   "black", "minimal", "burgundy", "rich"),
    (23.000, 27.878, "purple", "white", "dreamy",  "black",    "dramatic"),
]
OUTRO = (27.878, 33.802)
FONT_PATH = "/System/Library/Fonts/Helvetica.ttc"


# ------------------- shared helpers -------------------
def hex_to_rgb(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_PATH, size, index=1 if bold else 0)
    except OSError:
        return ImageFont.load_default()


def alpha_paste(base: Image.Image, top: Image.Image, xy: tuple[int, int]) -> None:
    base.paste(top, xy, top if top.mode == "RGBA" else None)


# ------------------- step 1: matted MOV -------------------
def pick_device() -> str:
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


def ensure_matted_mov(force: bool = False) -> None:
    if MATTED_MOV.exists() and not force:
        print(f"[matte] cached: {MATTED_MOV} ({MATTED_MOV.stat().st_size/1e6:.1f} MB)")
        return

    device = pick_device()
    print(f"[matte] generating {MATTED_MOV} via RVM on {device}…")
    model = torch.hub.load(
        "PeterL1n/RobustVideoMatting", "mobilenetv3", trust_repo=True
    ).to(device).eval()

    # Read full_sample as raw RGB
    src_proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(SRC),
         "-r", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=10**8,
    )
    # Encode RGBA → ProRes 4444 with alpha
    MATTED_MOV.parent.mkdir(parents=True, exist_ok=True)
    enc_proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-",
         "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
         "-vendor", "ap10", str(MATTED_MOV)],
        stdin=subprocess.PIPE,
    )

    fbytes = W * H * 3
    rec = [None] * 4
    t0 = time.time()
    i = 0
    with torch.no_grad():
        while True:
            sb = src_proc.stdout.read(fbytes)
            if len(sb) < fbytes:
                break
            arr = np.frombuffer(sb, dtype=np.uint8).reshape(H, W, 3).copy()
            src_t = torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255
            fgr, pha, *rec = model(src_t, *rec, DOWNSAMPLE)
            fgr_np = (fgr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
            pha_np = (pha.squeeze().clamp(0, 1) * 255).byte().cpu().numpy()
            rgba = np.dstack([fgr_np, pha_np])
            enc_proc.stdin.write(rgba.tobytes())
            i += 1
            if i % 50 == 0:
                el = time.time() - t0
                print(f"  [matte] {i} frames ({i/el:.1f} fps)")
    enc_proc.stdin.close()
    enc_proc.wait()
    src_proc.wait()
    print(f"[matte] done: {MATTED_MOV} ({MATTED_MOV.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)")


# ------------------- step 2: overlay PNGs -------------------
def render_caption(base: str, contrast: str, adj: str) -> Image.Image:
    canvas = Image.new("RGBA", (W, 280), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    pill_text = f"{base.upper()} + {contrast.upper()}"
    fpill = font(64)
    bbox = draw.textbbox((0, 0), pill_text, font=fpill)
    pad_x, pad_y = 32, 14
    pw = bbox[2] - bbox[0] + pad_x * 2
    ph = bbox[3] - bbox[1] + pad_y * 2
    px = (W - pw) // 2
    py = 0
    pill_rgb = hex_to_rgb(HEX[base])
    text_color = (255, 255, 255) if sum(pill_rgb) / 3 < 128 else (15, 15, 15)
    draw.rounded_rectangle((px, py, px + pw, py + ph), radius=18, fill=pill_rgb)
    draw.text((px + pad_x, py + pad_y - bbox[1]), pill_text, font=fpill, fill=text_color)
    feel_text = f"feels {adj}"
    ffeel = font(80)
    bbox2 = draw.textbbox((0, 0), feel_text, font=ffeel)
    fw = bbox2[2] - bbox2[0]
    fx = (W - fw) // 2
    fy = py + ph + 20
    draw.text((fx + 3, fy + 3 - bbox2[1]), feel_text, font=ffeel, fill=(0, 0, 0, 180))
    draw.text((fx, fy - bbox2[1]), feel_text, font=ffeel, fill=(255, 255, 255))
    return canvas


def render_cta() -> Image.Image:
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
    sw, sh = bb2[2] - bb2[0], bb2[3] - bb2[1]
    sx = (W - sw) // 2
    sy = 130
    pad = 28
    draw.rounded_rectangle((sx - pad, sy - 10, sx + sw + pad, sy + sh + 24),
                           radius=24, fill=(15, 15, 15, 235))
    draw.text((sx, sy - bb2[1]), sub, font=f2, fill=(255, 255, 255))
    return canvas


def card_overlay(base_key: str | None, contrast_key: str | None) -> Image.Image:
    """Pantone card pair (placed behind speaker)."""
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not base_key:
        return canvas
    card_w, card_h = 380, 530
    pad_top = 80
    base_img = Image.open(CARDS_DIR / f"card_{base_key}.png").convert("RGBA")
    base_img = base_img.resize((card_w, card_h), Image.LANCZOS)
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


def models_row_overlap(cutouts: list[Path]) -> Image.Image:
    """Bigger model row with reference-style horizontal overlap.

    Each cutout fits in a 360w × 540h slot. Adjacent cutouts overlap
    horizontally by ~28% so they "fan" together like the reference.
    """
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    n = len(cutouts)
    if n == 0:
        return canvas
    slot_w, slot_h = 360, 540
    overlap = 0.28
    step = int(slot_w * (1 - overlap))                      # 259
    total_w = step * (n - 1) + slot_w                       # 1137 for 4 models
    x0 = (W - total_w) // 2                                 # negative if total_w > W
    y_top = H - slot_h - 20
    for i, p in enumerate(cutouts):
        m = Image.open(p).convert("RGBA")
        m.thumbnail((slot_w, slot_h), Image.LANCZOS)
        x = x0 + i * step + (slot_w - m.size[0]) // 2
        y = y_top + (slot_h - m.size[1])
        alpha_paste(canvas, m, (x, y))
    return canvas


def build_state_specs() -> list[dict]:
    """Build the state list with timing + overlay paths (PNGs not yet rendered)."""
    states = []
    for (s, e, base, ca, adj_a, cb, adj_b) in SEGMENTS:
        mid = (s + e) / 2
        states.append({"start": s, "end": mid, "kind": "halfA",
                       "base": base, "contrast": ca, "adj": adj_a})
        states.append({"start": mid, "end": e, "kind": "halfB",
                       "base": base, "contrast": cb, "adj": adj_b})
    states.append({"start": OUTRO[0], "end": OUTRO[1], "kind": "outro"})
    return states


def render_overlays(states: list[dict], force: bool = False) -> None:
    """Pre-render <state>_back.png and <state>_front.png for each state."""
    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    cutouts = sorted(p for p in CUTOUTS_DIR.glob("*.png") if not p.stem.startswith("_"))
    print(f"[overlays] {len(cutouts)} model cutouts available")
    rng = random.Random(42)

    for i, st in enumerate(states):
        back_p = OVERLAYS_DIR / f"state_{i:02d}_back.png"
        front_p = OVERLAYS_DIR / f"state_{i:02d}_front.png"
        if back_p.exists() and front_p.exists() and not force:
            continue

        # back: cards (or empty for outro)
        if st["kind"] == "outro":
            back = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        else:
            back = card_overlay(st["base"], st["contrast"])
        back.save(back_p)

        # front: caption + model row (or CTA-only for outro)
        front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if st["kind"] == "outro":
            cta = render_cta()
            alpha_paste(front, cta, ((W - cta.size[0]) // 2, 1380))
        else:
            cap = render_caption(st["base"], st["contrast"], st["adj"])
            alpha_paste(front, cap, ((W - cap.size[0]) // 2, 920))
            seg_models = rng.sample(cutouts, k=min(4, len(cutouts)))
            mrow = models_row_overlap(seg_models)
            alpha_paste(front, mrow, (0, 0))
        front.save(front_p)
    print(f"[overlays] rendered {len(states)} states → {OVERLAYS_DIR}/")


# ------------------- step 3: ffmpeg filter_complex -------------------
def build_and_run_compositor(states: list[dict]) -> None:
    """Build one big ffmpeg command that does the full composite."""
    half = TRANSITION_S / 2
    inputs: list[str] = []
    filters: list[str] = []

    # Input 0: full_sample.mp4 (clean — used for blurred bg + audio)
    inputs += ["-i", str(SRC)]
    # Input 1: matted speaker MOV with alpha
    inputs += ["-i", str(MATTED_MOV)]

    # Inputs 2..2+N-1: back overlay PNGs (one per state)
    # Inputs 2+N..2+2N-1: front overlay PNGs
    # Use -loop 1 -t <dur>; time-shift with setpts inside the filter (more
    # reliable than -itsoffset when combined with the fade filter)
    for i, st in enumerate(states):
        start_vis = max(0.0, st["start"] - half)
        end_vis = st["end"] + half
        dur = end_vis - start_vis
        back_p = OVERLAYS_DIR / f"state_{i:02d}_back.png"
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(back_p)]
    for i, st in enumerate(states):
        start_vis = max(0.0, st["start"] - half)
        end_vis = st["end"] + half
        dur = end_vis - start_vis
        front_p = OVERLAYS_DIR / f"state_{i:02d}_front.png"
        inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(front_p)]

    N = len(states)
    # Filter graph
    # [bg]: blurred full_sample at the right fps
    filters.append(f"[0:v]gblur=sigma={BLUR_SIGMA},fps={FPS},format=yuva420p[bg]")

    # Each overlay PNG: fade in/out on its local timeline (0..dur),
    # then setpts to shift onto the output timeline (start_vis..end_vis).
    for i, st in enumerate(states):
        in_idx = 2 + i
        start_vis = max(0.0, st["start"] - half)
        end_vis = st["end"] + half
        dur = end_vis - start_vis
        fade_in = "" if st["start"] <= 0.001 else f"fade=t=in:st=0:d={TRANSITION_S}:alpha=1,"
        fade_out = f"fade=t=out:st={dur-TRANSITION_S:.3f}:d={TRANSITION_S}:alpha=1"
        filters.append(
            f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},setpts=PTS+{start_vis:.3f}/TB[b{i}]"
        )

    for i, st in enumerate(states):
        in_idx = 2 + N + i
        start_vis = max(0.0, st["start"] - half)
        end_vis = st["end"] + half
        dur = end_vis - start_vis
        fade_in = "" if st["start"] <= 0.001 else f"fade=t=in:st=0:d={TRANSITION_S}:alpha=1,"
        fade_out = f"fade=t=out:st={dur-TRANSITION_S:.3f}:d={TRANSITION_S}:alpha=1"
        filters.append(
            f"[{in_idx}:v]format=rgba,{fade_in}{fade_out},setpts=PTS+{start_vis:.3f}/TB[f{i}]"
        )

    # Chain back overlays onto bg
    cur = "bg"
    for i in range(N):
        nxt = f"vb{i}"
        st = states[i]
        # enable window covers the full visible range incl. fade-in/out
        en_start = max(0.0, st["start"] - half)
        en_end = st["end"] + half
        filters.append(
            f"[{cur}][b{i}]overlay=enable='between(t,{en_start:.3f},{en_end:.3f})':format=auto[{nxt}]"
        )
        cur = nxt

    # Speaker on top of cards
    filters.append(f"[{cur}][1:v]overlay=format=auto[withSpk]")
    cur = "withSpk"

    # Front overlays on top of speaker
    for i in range(N):
        nxt = f"vf{i}" if i < N - 1 else "vout"
        st = states[i]
        en_start = max(0.0, st["start"] - half)
        en_end = st["end"] + half
        filters.append(
            f"[{cur}][f{i}]overlay=enable='between(t,{en_start:.3f},{en_end:.3f})':format=auto[{nxt}]"
        )
        cur = nxt

    filter_complex = ";".join(filters)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-stats",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "0:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(OUT),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ffmpeg] running compositor with {len(inputs)//2} inputs, "
          f"{len(filters)} filter nodes…")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[ffmpeg] done in {time.time()-t0:.1f}s → {OUT}")


# ------------------- main -------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild-matte", action="store_true",
                   help="Force re-running RVM (otherwise reuse cached MOV)")
    p.add_argument("--rebuild-overlays", action="store_true",
                   help="Force re-rendering overlay PNGs")
    p.add_argument("--no-cache", action="store_true",
                   help="Delete the matted MOV and overlay PNGs after compositing "
                        "(use this for one-shot runs to avoid the ~2 GB cache)")
    args = p.parse_args()

    ensure_matted_mov(force=args.rebuild_matte)
    states = build_state_specs()
    render_overlays(states, force=args.rebuild_overlays)
    build_and_run_compositor(states)

    if args.no_cache:
        print("[cleanup] --no-cache: removing intermediates")
        if MATTED_MOV.exists():
            sz = MATTED_MOV.stat().st_size / 1e6
            MATTED_MOV.unlink()
            print(f"  deleted {MATTED_MOV} ({sz:.1f} MB)")
        if OVERLAYS_DIR.exists():
            n = 0
            for p_ in OVERLAYS_DIR.glob("state_*_*.png"):
                p_.unlink()
                n += 1
            try:
                OVERLAYS_DIR.rmdir()
            except OSError:
                pass
            print(f"  deleted {n} overlay PNGs from {OVERLAYS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
