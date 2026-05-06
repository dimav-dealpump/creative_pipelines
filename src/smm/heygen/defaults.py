"""Module-level defaults for the HeyGen client.

Override at call site (`render(..., avatar_id="...")`) rather than mutating
these. Avatar/voice defaults stay None until the team commits to a primary
look — see open question 2 in src/smm/specs/02-heygen-source.md.
"""
from __future__ import annotations

import urllib.parse

API_BASE = "https://api.heygen.com"

POLL_INTERVAL_S: float = 5.0
POLL_TIMEOUT_S: float = 300.0  # 5 minutes per spec

DEFAULT_AVATAR_ID: str | None = "65ac669f59b74039b4f8b4d3be449eb4"
DEFAULT_VOICE_ID: str | None = "cVt9hRERGtNvX8ClaADs"
DEFAULT_ASPECT_RATIO: str = "9:16"
DEFAULT_RESOLUTION: str = "1080p"

# 5xx retry policy
MAX_5XX_RETRIES: int = 3
RETRY_BASE_DELAY_S: float = 1.0  # exponential: 1s before retry 1, 2s before retry 2 (no sleep after final attempt)

# Download retry policy
DOWNLOAD_RETRIES: int = 1  # spec: "Retry once; then raise"


def create_url() -> str:
    """`POST {API_BASE}/v3/videos` — Create Video endpoint."""
    return f"{API_BASE}/v3/videos"


def status_url(video_id: str) -> str:
    """`GET {API_BASE}/v3/videos/{video_id}` — poll endpoint."""
    return f"{API_BASE}/v3/videos/{urllib.parse.quote(video_id, safe='')}"
