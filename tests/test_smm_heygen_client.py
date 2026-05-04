"""Unit tests for smm.heygen.client.

Network is mocked via httpx.MockTransport. ffprobe is mocked via monkeypatch
of `_probe_duration_s`. No real network or subprocess calls.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

FIX = Path(__file__).parent / "fixtures" / "smm" / "heygen"


def _load_fixture(name: str) -> dict:
    return json.loads((FIX / name).read_text())


def test_artifacts_is_frozen_dataclass():
    from dataclasses import FrozenInstanceError, is_dataclass
    from smm.heygen.client import HeygenArtifacts

    assert is_dataclass(HeygenArtifacts)
    a = HeygenArtifacts(
        video_path=Path("/tmp/x.mp4"),
        srt_path=Path("/tmp/x.srt"),
        duration_s=12.5,
    )
    with pytest.raises(FrozenInstanceError):
        a.duration_s = 13.0


def test_artifacts_field_types():
    from smm.heygen.client import HeygenArtifacts
    a = HeygenArtifacts(
        video_path=Path("/tmp/x.mp4"),
        srt_path=Path("/tmp/x.srt"),
        duration_s=12.5,
    )
    assert isinstance(a.video_path, Path)
    assert isinstance(a.srt_path, Path)
    assert isinstance(a.duration_s, float)


def test_build_create_payload_has_required_fields():
    from smm.heygen.client import _build_create_payload

    payload = _build_create_payload(
        script="Red and black is bold.",
        avatar_id="ava_1",
        voice_id="voi_1",
        aspect_ratio="9:16",
        resolution="1080p",
    )
    assert payload["type"] == "avatar"
    assert payload["avatar_id"] == "ava_1"
    assert payload["voice_id"] == "voi_1"
    assert payload["script"] == "Red and black is bold."
    assert payload["output_format"] == "mp4"
    assert payload["resolution"] == "1080p"
    assert payload["aspect_ratio"] == "9:16"
    assert payload["caption"] == {"file_format": "srt"}


def test_build_create_payload_rejects_empty_script():
    from smm.heygen.client import _build_create_payload
    with pytest.raises(ValueError, match="script"):
        _build_create_payload(
            script="   ", avatar_id="a", voice_id="v",
            aspect_ratio="9:16", resolution="1080p",
        )


def test_build_create_payload_rejects_empty_avatar_or_voice():
    from smm.heygen.client import _build_create_payload
    with pytest.raises(ValueError, match="avatar_id"):
        _build_create_payload(
            script="ok", avatar_id="", voice_id="v",
            aspect_ratio="9:16", resolution="1080p",
        )
    with pytest.raises(ValueError, match="voice_id"):
        _build_create_payload(
            script="ok", avatar_id="a", voice_id="",
            aspect_ratio="9:16", resolution="1080p",
        )


def test_unwrap_handles_data_envelope():
    from smm.heygen.client import _unwrap
    assert _unwrap({"data": {"x": 1}}) == {"x": 1}


def test_unwrap_passes_flat_payload():
    from smm.heygen.client import _unwrap
    assert _unwrap({"x": 1}) == {"x": 1}


def test_unwrap_does_not_unwrap_data_when_not_dict():
    from smm.heygen.client import _unwrap
    assert _unwrap({"data": [1, 2]}) == [1, 2]


def test_poll_until_ready_returns_payload_on_completed():
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready

    seq = iter([
        _load_fixture("status_processing.json"),
        _load_fixture("status_processing.json"),
        _load_fixture("status_completed.json"),
    ])

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(seq))

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        payload = _poll_until_ready(
            client, "vid_42",
            interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
        )
    assert payload["status"] == "completed"
    assert payload["video_url"].endswith(".mp4")
    assert payload["subtitle_url"].endswith(".srt")


def test_poll_until_ready_raises_on_failed():
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_load_fixture("status_failed.json"))

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError) as ei:
            _poll_until_ready(
                client, "vid_42",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )
    assert ei.value.video_id == "vid_42"
    assert "audio synthesis failed" in str(ei.value)


def test_poll_until_ready_raises_on_timeout():
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenPollingTimeoutError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_load_fixture("status_processing.json"))

    elapsed = {"t": 0.0}

    def fake_sleep(s: float) -> None:
        elapsed["t"] += s

    def fake_monotonic() -> float:
        return elapsed["t"]

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenPollingTimeoutError) as ei:
            _poll_until_ready(
                client, "vid_42",
                interval_s=1.0, timeout_s=3.0,
                sleep_fn=fake_sleep, monotonic_fn=fake_monotonic,
            )
    assert ei.value.video_id == "vid_42"
    assert ei.value.elapsed_s >= 3.0


def test_poll_until_ready_raises_on_missing_video_url():
    """`status: completed` but no `video_url` is a HeygenRenderFailedError."""
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    payload = {"id": "vid_42", "status": "completed"}

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError, match="video_url"):
            _poll_until_ready(
                client, "vid_42",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )


def test_poll_until_ready_raises_on_missing_subtitle_url():
    """`status: completed` with video_url but no subtitle_url is a HeygenRenderFailedError."""
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    payload = {
        "id": "vid_42",
        "status": "completed",
        "video_url": "https://x.example.com/vid_42.mp4",
    }

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError, match="subtitle_url"):
            _poll_until_ready(
                client, "vid_42",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )


def test_probe_duration_s_runs_ffprobe(monkeypatch, tmp_path):
    from smm.heygen import client as cmod

    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd

        class R:
            stdout = "12.345\n"

        return R()

    monkeypatch.setattr(cmod.subprocess, "run", fake_run)
    out = cmod._probe_duration_s(tmp_path / "any.mp4")
    assert out == 12.345
    assert captured["cmd"][0] == "ffprobe"
    assert "format=duration" in " ".join(captured["cmd"])
