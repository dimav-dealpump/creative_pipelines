"""RVM-based speaker matting. Produces a ProRes 4444 MOV with alpha.

Lifts the matte logic from scripts/build_color_combos_ffmpeg.py
(`ensure_matted_mov`). Pure function: takes input + output paths, runs RVM
on the GPU/MPS/CPU available, encodes via ffmpeg subprocess.
"""
from __future__ import annotations

import subprocess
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


def _matte_is_valid(p: Path) -> bool:
    """Return True if ffprobe can read the file and it has non-zero frames.

    Uses container-metadata ``nb_frames`` (no decode) so it is fast even on
    large ProRes files.  Falls back to False on any ffprobe error.

    Safe for the project's own ProRes output because moov is written last
    (no -movflags faststart); a truncated mdat would still present valid
    nb_frames metadata if moov came first, in which case this fast-path
    check would miss the corruption.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames",
             "-of", "csv=p=0", str(p)],
            capture_output=True, timeout=30, check=True, text=True,
        )
        value = out.stdout.strip()
        if not value or value == "N/A":
            return False
        return int(value) > 0
    except (subprocess.SubprocessError, ValueError, OSError):
        return False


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
        if _matte_is_valid(out):
            return out
        print(f"[matte] cached matte invalid; rebuilding: {out}")
        out.unlink()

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

    tmp_out = out.with_suffix(out.suffix + ".tmp")
    src_proc = enc_proc = None
    try:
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
             "-vendor", "ap10", str(tmp_out)],
            stdin=subprocess.PIPE,
        )

        fbytes = width * height * 3
        rec = [None] * 4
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

        if enc_proc.stdin is not None:
            enc_proc.stdin.close()
        rc = enc_proc.wait()
        src_proc.wait()
        if rc != 0:
            raise MatteError(f"ffmpeg encode exited non-zero: {rc}")
        if not _matte_is_valid(tmp_out):
            raise MatteError(f"matte produced incomplete/corrupt output")
        tmp_out.rename(out)
    except MatteError:
        raise
    except OSError as e:
        raise MatteError(f"I/O error during matting: {e}") from e
    except Exception as e:
        raise MatteError(f"unexpected error during matting: {e}") from e
    finally:
        for p in (src_proc, enc_proc):
            if p is not None and p.poll() is None:
                p.kill()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass

    return out
