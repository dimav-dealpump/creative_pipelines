"""RVM-based speaker matter. Produces a ProRes 4444 MOV with alpha.

Lifts the matte logic from scripts/build_color_combos_ffmpeg.py
(`ensure_matted_mov`). Pure function: takes input + output paths, runs RVM
on the GPU/MPS/CPU available, encodes via ffmpeg subprocess.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np


class MatteError(RuntimeError):
    """Raised on RVM/ffmpeg failures during matting."""


def _pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def matte_speaker(
    *,
    src: Path,
    out: Path,
    force: bool = False,
    fps: int = 25,
    width: int = 1080,
    height: int = 1920,
    downsample: float = 0.25,
) -> Path:
    """Generate a matted MOV with alpha. Cached at `out`; pass force=True to rebuild."""
    out = Path(out)
    if out.exists() and not force:
        return out

    src = Path(src)
    if not src.exists():
        raise MatteError(f"source video missing: {src}")

    import torch  # imported here so cache-hit path doesn't require torch

    device = _pick_device()
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        model = (
            torch.hub.load("PeterL1n/RobustVideoMatting", "mobilenetv3", trust_repo=True)
            .to(device)
            .eval()
        )
    except Exception as e:
        raise MatteError(f"failed to load RVM model: {e}") from e

    src_proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(src),
         "-r", str(fps), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=10**8,
    )
    enc_proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", str(fps),
         "-i", "-",
         "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
         "-vendor", "ap10", str(out)],
        stdin=subprocess.PIPE,
    )

    fbytes = width * height * 3
    rec = [None] * 4
    t0 = time.time()
    i = 0
    try:
        with torch.no_grad():
            while True:
                sb = src_proc.stdout.read(fbytes)
                if len(sb) < fbytes:
                    break
                arr = np.frombuffer(sb, dtype=np.uint8).reshape(height, width, 3).copy()
                src_t = (
                    torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255
                )
                fgr, pha, *rec = model(src_t, *rec, downsample)
                fgr_np = (fgr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
                pha_np = (pha.squeeze().clamp(0, 1) * 255).byte().cpu().numpy()
                rgba = np.dstack([fgr_np, pha_np])
                enc_proc.stdin.write(rgba.tobytes())
                i += 1
        enc_proc.stdin.close()
        enc_proc.wait()
        src_proc.wait()
    except Exception as e:
        enc_proc.kill()
        src_proc.kill()
        raise MatteError(f"matting failed at frame {i}: {e}") from e

    if not out.exists() or out.stat().st_size == 0:
        raise MatteError(f"matter produced empty output: {out}")

    return out
