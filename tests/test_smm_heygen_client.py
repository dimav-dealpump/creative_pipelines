"""Unit tests for smm.heygen.client.

Network is mocked via httpx.MockTransport. ffprobe is mocked via monkeypatch
of `_probe_duration_s`. No real network or subprocess calls.
"""
from __future__ import annotations

from pathlib import Path

import pytest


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
