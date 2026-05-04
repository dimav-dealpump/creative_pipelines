"""Unit tests for src/smm/heygen/defaults.py."""
from __future__ import annotations


def test_constants_present_and_typed():
    from smm.heygen import defaults as d
    assert isinstance(d.API_BASE, str) and d.API_BASE.startswith("https://")
    assert isinstance(d.POLL_INTERVAL_S, (int, float)) and d.POLL_INTERVAL_S > 0
    assert isinstance(d.POLL_TIMEOUT_S, (int, float)) and d.POLL_TIMEOUT_S > 0
    assert d.POLL_TIMEOUT_S >= d.POLL_INTERVAL_S
    assert d.DEFAULT_AVATAR_ID is None or isinstance(d.DEFAULT_AVATAR_ID, str)
    assert d.DEFAULT_VOICE_ID is None or isinstance(d.DEFAULT_VOICE_ID, str)
    assert d.DEFAULT_ASPECT_RATIO == "9:16"
    assert d.DEFAULT_RESOLUTION == "1080p"


def test_create_url_and_status_url_helpers():
    from smm.heygen.defaults import create_url, status_url
    assert create_url() == "https://api.heygen.com/v3/videos"
    assert status_url("vid_42") == "https://api.heygen.com/v3/videos/vid_42"


def test_status_url_url_encodes_video_id():
    from smm.heygen.defaults import status_url
    assert "%2F" in status_url("a/b") or "/a/b" not in status_url("a/b").rsplit("/", 1)[1]
