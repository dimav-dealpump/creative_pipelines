"""Probe RVM (Robust Video Matting) on an avatar video and composite over a background.

Compares ML-based human matting vs. our chromakey pipeline for the same scene.
Streams frames through ffmpeg pipes (no PyAV/torchvision dep needed).

Usage:
    python scripts/test_rvm_matte.py \\
        [--src assets/full_sample.mp4] \\
        [--bg assets/0_Smartphone_Online_Shopping_2160x3840.mp4] \\
        [--out assets/composite_rvm_test.mp4] \\
        [--variant mobilenetv3|resnet50]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def video_dims(path: Path) -> tuple[int, int, float, int]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
         "-of", "csv=p=0", str(path)],
        text=True,
    ).strip()
    w, h, rate, nframes = out.split(",")
    num, den = rate.split("/")
    return int(w), int(h), float(num) / float(den), int(nframes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("assets/full_sample.mp4"))
    parser.add_argument("--bg", type=Path, default=Path("assets/0_Smartphone_Online_Shopping_2160x3840.mp4"))
    parser.add_argument("--out", type=Path, default=Path("assets/composite_rvm_test.mp4"))
    parser.add_argument("--variant", choices=("mobilenetv3", "resnet50"), default="mobilenetv3")
    parser.add_argument("--downsample", type=float, default=0.25,
                        help="RVM internal downsample (0.25 recommended for 1080p)")
    args = parser.parse_args()

    device = pick_device()
    print(f"device={device}")

    W, H, fps, nframes = video_dims(args.src)
    print(f"src: {args.src} {W}x{H} @ {fps:.2f}fps {nframes} frames")

    print(f"loading RVM/{args.variant} (first run downloads weights)…")
    model = torch.hub.load(
        "PeterL1n/RobustVideoMatting",
        args.variant,
        trust_repo=True,
    ).to(device).eval()

    # Avatar source as raw RGB
    src_proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(args.src),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=10**8,
    )
    # Background scaled to avatar dims, looped if shorter
    bg_proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-stream_loop", "-1", "-i", str(args.bg),
         "-vf", f"scale={W}:{H}:flags=lanczos:force_original_aspect_ratio=increase,crop={W}:{H}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=10**8,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    silent_out = args.out.with_suffix(".silent.mp4")
    enc_proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps}",
         "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
         str(silent_out)],
        stdin=subprocess.PIPE,
    )

    frame_bytes = W * H * 3
    rec = [None] * 4
    t0 = time.time()
    i = 0
    with torch.no_grad():
        while True:
            sb = src_proc.stdout.read(frame_bytes)
            if len(sb) < frame_bytes:
                break
            bb = bg_proc.stdout.read(frame_bytes)
            src_np = np.frombuffer(sb, dtype=np.uint8).reshape(H, W, 3).copy()
            bg_np = np.frombuffer(bb, dtype=np.uint8).reshape(H, W, 3).copy()

            src_t = torch.from_numpy(src_np).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            bg_t = torch.from_numpy(bg_np).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0

            fgr, pha, *rec = model(src_t, *rec, args.downsample)
            out_t = fgr * pha + bg_t * (1 - pha)
            out_np = (out_t.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
            enc_proc.stdin.write(out_np.tobytes())
            i += 1
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  frame {i}/{nframes}  ({el:.1f}s, {i/el:.2f}fps)")

    enc_proc.stdin.close()
    enc_proc.wait()
    src_proc.wait()
    bg_proc.terminate()
    elapsed = time.time() - t0
    print(f"silent composite: {silent_out}  [{i} frames in {elapsed:.1f}s, {i/elapsed:.2f}fps]")

    print("muxing audio from source…")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", str(silent_out), "-i", str(args.src),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-map", "0:v:0", "-map", "1:a:0", "-shortest",
         str(args.out)],
        check=True,
    )
    silent_out.unlink()
    print(f"DONE: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
