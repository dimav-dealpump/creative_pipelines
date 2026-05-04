"""HeyGen v3 client + SRT parsing for the SMM pipeline.

Public API:
    render(...)                  — render avatar speaking the script
    HeygenArtifacts              — output value object
    HeygenError + 4 subclasses   — error hierarchy
    parse_srt, SrtCue, ...       — SRT parser (see srt.py)
"""
from __future__ import annotations

from smm.heygen.client import HeygenArtifacts, render
from smm.heygen.errors import (
    HeygenAPIError,
    HeygenDownloadError,
    HeygenError,
    HeygenPollingTimeoutError,
    HeygenRenderFailedError,
)
from smm.heygen.srt import (
    SrtCue,
    SrtParseError,
    cue_range_to_seconds,
    parse_srt,
    parse_timestamp,
)

__all__ = [
    "HeygenAPIError",
    "HeygenArtifacts",
    "HeygenDownloadError",
    "HeygenError",
    "HeygenPollingTimeoutError",
    "HeygenRenderFailedError",
    "SrtCue",
    "SrtParseError",
    "cue_range_to_seconds",
    "parse_srt",
    "parse_timestamp",
    "render",
]
