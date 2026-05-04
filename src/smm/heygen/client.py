"""HeyGen v3 client: render speaker MP4 + SRT sidecar from a script.

Public API:
    render(script, avatar_id, voice_id, out_dir, *, aspect_ratio, resolution)
        → HeygenArtifacts
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from smm.heygen._http import request_with_retry
from smm.heygen.defaults import (
    POLL_INTERVAL_S,
    POLL_TIMEOUT_S,
    status_url,
)
from smm.heygen.errors import (
    HeygenError,
    HeygenPollingTimeoutError,
    HeygenRenderFailedError,
)


@dataclass(frozen=True)
class HeygenArtifacts:
    """Output of `render()`. All paths absolute; duration probed by ffprobe."""

    video_path: Path
    srt_path: Path
    duration_s: float


def _build_create_payload(
    *,
    script: str,
    avatar_id: str,
    voice_id: str,
    aspect_ratio: str,
    resolution: str,
) -> dict:
    if not script.strip():
        raise ValueError("script must be a non-empty string")
    if not avatar_id.strip():
        raise ValueError("avatar_id must be a non-empty string")
    if not voice_id.strip():
        raise ValueError("voice_id must be a non-empty string")
    return {
        "type": "avatar",
        "avatar_id": avatar_id,
        "voice_id": voice_id,
        "script": script,
        "output_format": "mp4",
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "caption": {"file_format": "srt"},
    }


def _unwrap(body: Any) -> Any:
    """v3 endpoints sometimes wrap the payload in `data`, sometimes return flat."""
    if isinstance(body, dict) and isinstance(body.get("data"), (dict, list)):
        return body["data"]
    return body


def _poll_until_ready(
    client: httpx.Client,
    video_id: str,
    *,
    interval_s: float = POLL_INTERVAL_S,
    timeout_s: float = POLL_TIMEOUT_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict:
    """Poll GET /v3/videos/{id} until status==completed.

    Returns the unwrapped payload on success.
    Raises HeygenRenderFailedError on status=failed OR completed-without-urls.
    Raises HeygenPollingTimeoutError when elapsed exceeds timeout_s.
    Per-request HTTP errors propagate as HeygenAPIError (from _http).
    """
    start = monotonic_fn()
    while True:
        elapsed = monotonic_fn() - start
        if elapsed > timeout_s:
            raise HeygenPollingTimeoutError(video_id, elapsed)

        resp = request_with_retry(client, "GET", status_url(video_id),
                                  sleep_fn=sleep_fn)
        payload = _unwrap(resp.json())
        if not isinstance(payload, dict):
            raise HeygenRenderFailedError(
                video_id, f"unexpected status payload shape: {payload!r}"
            )
        status = payload.get("status", "unknown")

        if status == "completed":
            video_url = payload.get("video_url")
            subtitle_url = payload.get("subtitle_url")
            if not video_url:
                raise HeygenRenderFailedError(
                    video_id, "completed but no video_url in payload"
                )
            if not subtitle_url:
                raise HeygenRenderFailedError(
                    video_id,
                    "completed but no subtitle_url in payload "
                    "(SRT sidecar missing — see sub-spec 02 open Q1)"
                )
            return payload

        if status == "failed":
            err = payload.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise HeygenRenderFailedError(video_id, msg or "no error message")

        # processing / pending / queued — keep polling
        sleep_fn(interval_s)


def _probe_duration_s(path: Path) -> float:
    """Return duration in seconds via ffprobe. Raises HeygenError on failure."""
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise HeygenError(f"ffprobe failed for {path}: {e}") from e
    try:
        return float(out.stdout.strip())
    except ValueError as e:
        raise HeygenError(
            f"ffprobe gave non-float duration for {path}: {out.stdout!r}"
        ) from e
