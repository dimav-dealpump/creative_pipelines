"""Exception hierarchy for the HeyGen client. Never raise bare assertions —
construct one of these so callers can catch the right level of granularity."""
from __future__ import annotations

from pathlib import Path


class HeygenError(RuntimeError):
    """Base for every error this module raises."""


class HeygenAPIError(HeygenError):
    """Non-2xx response from a HeyGen endpoint (after retries on 5xx)."""

    def __init__(self, status: int, body: dict | str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"HeyGen API HTTP {status}: {body!r}")


class HeygenPollingTimeoutError(HeygenError):
    """Render did not reach `completed` within the polling window."""

    def __init__(self, video_id: str, elapsed_s: float) -> None:
        self.video_id = video_id
        self.elapsed_s = elapsed_s
        super().__init__(
            f"HeyGen render {video_id!r} did not complete in {elapsed_s:.1f}s"
        )


class HeygenRenderFailedError(HeygenError):
    """API returned status=failed for the render."""

    def __init__(self, video_id: str, message: str) -> None:
        self.video_id = video_id
        self.message = message
        super().__init__(f"HeyGen render {video_id!r} failed: {message}")


class HeygenDownloadError(HeygenError):
    """video_url or subtitle_url download failed (after one retry)."""

    def __init__(self, url: str, dest: Path, reason: str) -> None:
        self.url = url
        self.dest = dest
        self.reason = reason
        super().__init__(f"download {url!r} → {dest}: {reason}")
