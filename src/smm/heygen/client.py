"""HeyGen v3 client: render speaker MP4 + SRT sidecar from a script.

Public API:
    render(script, avatar_id, voice_id, out_dir, *, aspect_ratio, resolution)
        → HeygenArtifacts

The full render() body is implemented in Task 5; this skeleton holds
HeygenArtifacts + _build_create_payload (both pure).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
    """Construct the JSON body for POST /v3/videos.

    Validates non-empty script + avatar_id + voice_id. Caption block requests
    the SRT sidecar so the response carries `subtitle_url` alongside `video_url`.
    """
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
