"""HeyGen v3 client: render speaker MP4 + SRT sidecar from a script.

Public API:
    render(script, avatar_id, voice_id, out_dir, *, aspect_ratio, resolution, speed)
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
    speed: float = 1.0,
) -> dict:
    if not script.strip():
        raise ValueError("script must be a non-empty string")
    if not avatar_id.strip():
        raise ValueError("avatar_id must be a non-empty string")
    if not voice_id.strip():
        raise ValueError("voice_id must be a non-empty string")
    payload = {
        "type": "avatar",
        "avatar_id": avatar_id,
        "voice_id": voice_id,
        "script": script,
        "output_format": "mp4",
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "caption": {"file_format": "srt"},
    }
    # FB2: only inject `speed` when non-default — preserves backward compat
    # with HeyGen API tiers that don't recognize the field.
    if speed != 1.0:
        payload["speed"] = float(speed)
    return payload


def _unwrap(body: Any) -> Any:
    """v3 endpoints sometimes wrap the payload in `data`, sometimes return flat."""
    if isinstance(body, dict) and isinstance(body.get("data"), (dict, list)):
        return body["data"]
    return body


def _format_failure_reason(payload: dict) -> str:
    """Extract a human-readable reason from a status=failed payload.

    HeyGen v3 has two shapes in the wild:
        {"failure_code": "X", "failure_message": "Y"}  (observed 2026-05-12)
        {"error": {"message": "Y"}}                    (legacy fixture)

    If neither matches, dump the payload verbatim so the operator sees what
    HeyGen actually returned — never report "no error message".
    """
    failure_message = payload.get("failure_message")
    failure_code = payload.get("failure_code")
    if failure_message or failure_code:
        if failure_code and failure_message:
            return f"{failure_message} (code={failure_code})"
        return failure_message or f"failure_code={failure_code}"

    err = payload.get("error")
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])
    if isinstance(err, str) and err:
        return err

    # Strip the status field; everything else is operator-useful context.
    rest = {k: v for k, v in payload.items() if k != "status"}
    return f"no recognized error field; payload={rest!r}"


def _poll_until_ready(
    client: httpx.Client,
    video_id: str,
    *,
    interval_s: float = POLL_INTERVAL_S,
    timeout_s: float = POLL_TIMEOUT_S,
    sleep_fn: Callable[[float], None] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> dict:
    """Poll GET /v3/videos/{id} until status==completed.

    Returns the unwrapped payload on success.
    Raises HeygenRenderFailedError on status=failed OR completed-without-urls.
    Raises HeygenPollingTimeoutError when elapsed exceeds timeout_s.
    Per-request HTTP errors propagate as HeygenAPIError (from _http).
    """
    if sleep_fn is None:
        sleep_fn = time.sleep
    if monotonic_fn is None:
        monotonic_fn = time.monotonic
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
                    "(SRT sidecar should be guaranteed by caption.file_format=srt)"
                )
            return payload

        if status == "failed":
            raise HeygenRenderFailedError(video_id, _format_failure_reason(payload))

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


def _download_atomic(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    sleep_fn: Callable[[float], None] | None = None,
) -> None:
    """Stream `url` → `dest`. Atomic rename via .tmp suffix.

    Retries once on any non-2xx or transport error, per spec failure-surface
    table. Raises HeygenDownloadError after the retry is exhausted.
    """
    if sleep_fn is None:
        sleep_fn = time.sleep
    from smm.heygen.defaults import DOWNLOAD_RETRIES
    from smm.heygen.errors import HeygenDownloadError

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    last_reason: str | None = None
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            with client.stream("GET", url) as resp:
                if resp.status_code >= 400:
                    last_reason = f"HTTP {resp.status_code}"
                    if attempt < DOWNLOAD_RETRIES:
                        sleep_fn(1.0)
                        continue
                    raise HeygenDownloadError(url, dest, last_reason)
                with tmp.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=64 * 1024):
                        f.write(chunk)
            tmp.replace(dest)
            return
        except httpx.HTTPError as e:
            last_reason = str(e)
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt < DOWNLOAD_RETRIES:
                sleep_fn(1.0)
                continue
            raise HeygenDownloadError(url, dest, last_reason) from e
        except OSError as e:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise HeygenDownloadError(url, dest, f"OS error: {e}") from e

    raise HeygenDownloadError(url, dest, last_reason or "unknown")


def render(
    script: str,
    avatar_id: str,
    voice_id: str,
    out_dir: Path,
    *,
    aspect_ratio: str = "9:16",
    resolution: str = "1080p",
    speed: float = 1.0,
) -> HeygenArtifacts:
    """Render a HeyGen avatar speaking the script.

    Writes <out_dir>/source.mp4 and <out_dir>/source.srt. Returns artifact
    paths + ffprobe-measured duration.

    speed: speech-rate multiplier (1.0 = default). Passed to HeyGen's v3
    payload as a top-level field; honored on TTS-driven avatars, may be
    ignored on avatar_iv engines (which play a pre-recorded loop). Use
    TrimConfig.audio_speedup as a deterministic fallback for avatar_iv.

    Raises:
        HeygenAPIError: 4xx, or 5xx after retries (from request_with_retry).
        HeygenRenderFailedError: status=failed, missing video_url/subtitle_url.
        HeygenPollingTimeoutError: render exceeds POLL_TIMEOUT_S.
        HeygenDownloadError: video/srt download fails after one retry.
        HeygenError: ffprobe / API-key / unexpected payload shape.
    """
    from smm.heygen._http import load_api_key, make_client
    from smm.heygen.defaults import create_url

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api_key = load_api_key()

    payload = _build_create_payload(
        script=script, avatar_id=avatar_id, voice_id=voice_id,
        aspect_ratio=aspect_ratio, resolution=resolution,
        speed=speed,
    )

    with make_client(api_key=api_key) as client:
        # 1. Create video
        resp = request_with_retry(client, "POST", create_url(), json=payload)
        body = _unwrap(resp.json())
        if not isinstance(body, dict):
            raise HeygenError(f"unexpected create-response shape: {body!r}")
        video_id = body.get("video_id") or body.get("id")
        if not video_id:
            raise HeygenError(f"create-response missing video_id: {body!r}")

        # 2. Poll
        completed = _poll_until_ready(client, video_id)

        # 3. Download mp4 + srt
        video_path = out_dir / "source.mp4"
        srt_path = out_dir / "source.srt"
        _download_atomic(client, completed["video_url"], video_path)
        _download_atomic(client, completed["subtitle_url"], srt_path)

    # 4. Probe duration
    duration_s = _probe_duration_s(video_path)
    return HeygenArtifacts(
        video_path=video_path, srt_path=srt_path, duration_s=duration_s,
    )
