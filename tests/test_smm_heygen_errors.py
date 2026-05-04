"""Unit tests for src/smm/heygen/errors.py."""
from __future__ import annotations


def test_error_hierarchy():
    from smm.heygen.errors import (
        HeygenError,
        HeygenAPIError,
        HeygenPollingTimeoutError,
        HeygenRenderFailedError,
        HeygenDownloadError,
    )
    assert issubclass(HeygenError, RuntimeError)
    for sub in (
        HeygenAPIError,
        HeygenPollingTimeoutError,
        HeygenRenderFailedError,
        HeygenDownloadError,
    ):
        assert issubclass(sub, HeygenError)


def test_api_error_carries_status_and_body():
    from smm.heygen.errors import HeygenAPIError
    e = HeygenAPIError(400, {"error": "bad avatar_id"})
    assert e.status == 400
    assert e.body == {"error": "bad avatar_id"}
    s = str(e)
    assert "400" in s
    assert "bad avatar_id" in s


def test_render_failed_carries_video_id_and_message():
    from smm.heygen.errors import HeygenRenderFailedError
    e = HeygenRenderFailedError("vid_42", "audio synthesis failed")
    assert e.video_id == "vid_42"
    assert "vid_42" in str(e)
    assert "audio synthesis failed" in str(e)


def test_polling_timeout_carries_video_id_and_elapsed():
    from smm.heygen.errors import HeygenPollingTimeoutError
    e = HeygenPollingTimeoutError("vid_99", 305.0)
    assert e.video_id == "vid_99"
    assert e.elapsed_s == 305.0
    assert "vid_99" in str(e)
    assert "305" in str(e)


def test_download_error_carries_url_and_path():
    from pathlib import Path
    from smm.heygen.errors import HeygenDownloadError
    e = HeygenDownloadError("https://example.com/x.mp4", Path("/tmp/x.mp4"), "connection reset")
    assert "x.mp4" in str(e)
    assert "connection reset" in str(e)
