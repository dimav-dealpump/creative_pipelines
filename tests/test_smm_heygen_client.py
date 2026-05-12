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


def test_poll_until_ready_surfaces_failure_message_field():
    """Real HeyGen v3 failure payload uses `failure_message` + `failure_code`
    at the top level (NOT nested under `error`). Observed 2026-05-12 with
    MOVIO_PAYMENT_INSUFFICIENT_CREDIT; previously surfaced as 'no error message'."""
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    payload = {
        "data": {
            "id": "vid_credit",
            "status": "failed",
            "failure_code": "MOVIO_PAYMENT_INSUFFICIENT_CREDIT",
            "failure_message": "Insufficient credit. This operation requires 'api' credits.",
        }
    }

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError) as ei:
            _poll_until_ready(
                client, "vid_credit",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )
    msg = str(ei.value)
    assert "Insufficient credit" in msg
    assert "MOVIO_PAYMENT_INSUFFICIENT_CREDIT" in msg


def test_poll_until_ready_dumps_payload_when_no_known_error_field():
    """If HeyGen returns status=failed with neither error.message nor
    failure_message, dump the payload verbatim so the operator sees what
    actually came back — never silently report 'no error message'."""
    from smm.heygen._http import make_client
    from smm.heygen.client import _poll_until_ready
    from smm.heygen.errors import HeygenRenderFailedError

    payload = {
        "data": {
            "id": "vid_weird",
            "status": "failed",
            "unexpected_field": "something happened",
        }
    }

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with make_client(api_key="test", transport=transport) as client:
        with pytest.raises(HeygenRenderFailedError) as ei:
            _poll_until_ready(
                client, "vid_weird",
                interval_s=0.0, timeout_s=10.0, sleep_fn=lambda _: None,
            )
    msg = str(ei.value)
    # Either the payload is rendered, or at minimum the unexpected field surfaces.
    assert "unexpected_field" in msg or "something happened" in msg
    assert "no error message" not in msg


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


def test_download_atomic_writes_and_renames(monkeypatch, tmp_path):
    from smm.heygen import client as cmod

    body = b"hello world" * 100

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    dest = tmp_path / "out.bin"
    with httpx.Client(transport=transport) as client:
        cmod._download_atomic(client, "https://x.example.com/file.bin", dest,
                              sleep_fn=lambda _: None)
    assert dest.read_bytes() == body
    assert not (tmp_path / "out.bin.tmp").exists()


def test_download_atomic_retries_once_then_fails(tmp_path):
    from smm.heygen import client as cmod
    from smm.heygen.errors import HeygenDownloadError

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, content=b"boom")

    transport = httpx.MockTransport(handler)
    dest = tmp_path / "out.bin"
    with httpx.Client(transport=transport) as client:
        with pytest.raises(HeygenDownloadError):
            cmod._download_atomic(client, "https://x.example.com/file.bin", dest,
                                  sleep_fn=lambda _: None)
    assert calls["n"] == 2
    assert not dest.exists()
    assert not (tmp_path / "out.bin.tmp").exists()


def test_download_atomic_succeeds_on_retry(tmp_path):
    from smm.heygen import client as cmod

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, content=b"transient")
        return httpx.Response(200, content=b"second-try-payload")

    transport = httpx.MockTransport(handler)
    dest = tmp_path / "out.bin"
    with httpx.Client(transport=transport) as client:
        cmod._download_atomic(client, "https://x.example.com/file.bin", dest,
                              sleep_fn=lambda _: None)
    assert calls["n"] == 2
    assert dest.read_bytes() == b"second-try-payload"


def test_download_atomic_cleans_tmp_on_midstream_drop(tmp_path):
    """Mid-stream HTTPError must clean up the partial .tmp file (atomic-write
    invariant). The other partial-download test fires the error BEFORE the
    stream context opens; this one fires it after a partial chunk lands."""
    from smm.heygen import client as cmod
    from smm.heygen.errors import HeygenDownloadError

    class FakeResp:
        status_code = 200
        def iter_bytes(self, chunk_size=None):
            yield b"first-half-bytes"
            raise httpx.ReadError("simulated mid-stream drop")

    class FakeStreamCM:
        def __enter__(self):
            return FakeResp()
        def __exit__(self, *exc):
            return False

    class FakeClient:
        def stream(self, method, url):
            return FakeStreamCM()

    dest = tmp_path / "out.bin"
    with pytest.raises(HeygenDownloadError):
        cmod._download_atomic(
            FakeClient(), "https://x.example.com/file.bin", dest,
            sleep_fn=lambda _: None,
        )
    assert not dest.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def _install_mock_transport(monkeypatch, transport: httpx.MockTransport) -> None:
    """Make `smm.heygen._http.make_client` build clients with the given transport.

    This patches the single seam (`_http.make_client`) so the public
    `render()` signature stays clean. We also collapse `time.sleep` so the
    polling loop never actually waits.
    """
    from smm.heygen import _http as _http_mod

    real_make_client = _http_mod.make_client

    def fake_make_client(*, api_key: str, **kw):
        kw["transport"] = transport
        return real_make_client(api_key=api_key, **kw)

    monkeypatch.setattr(_http_mod, "make_client", fake_make_client)
    from smm.heygen import client as cmod
    monkeypatch.setattr(cmod, "make_client", fake_make_client, raising=False)
    monkeypatch.setattr("time.sleep", lambda _s: None)


def test_render_happy_path(monkeypatch, tmp_path):
    """End-to-end: POST → poll → download mp4 + srt → ffprobe."""
    from smm.heygen import client as cmod
    from smm.heygen.client import HeygenArtifacts, render

    srt_text = (FIX / "sample.srt").read_bytes()
    mp4_payload = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/v3/videos":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if req.method == "GET" and "/v3/videos/" in str(req.url):
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        if str(req.url).endswith(".mp4"):
            return httpx.Response(200, content=mp4_payload)
        if str(req.url).endswith(".srt"):
            return httpx.Response(200, content=srt_text)
        return httpx.Response(404, json={"error": f"unexpected url {req.url}"})

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setattr(cmod, "_probe_duration_s", lambda p: 12.34)
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    out_dir = tmp_path / "run-2026-05-04"
    art = render(
        script="Red and black is bold.",
        avatar_id="ava_1",
        voice_id="voi_1",
        out_dir=out_dir,
    )
    assert isinstance(art, HeygenArtifacts)
    assert art.video_path == out_dir / "source.mp4"
    assert art.srt_path == out_dir / "source.srt"
    assert art.duration_s == 12.34
    assert art.video_path.read_bytes() == mp4_payload
    assert art.srt_path.read_bytes() == srt_text


def test_render_4xx_create_raises(monkeypatch, tmp_path):
    from smm.heygen.client import render
    from smm.heygen.errors import HeygenAPIError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad avatar_id"})

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    with pytest.raises(HeygenAPIError) as ei:
        render(
            script="ok", avatar_id="bad", voice_id="voi",
            out_dir=tmp_path / "run",
        )
    assert ei.value.status == 400


def test_render_5xx_create_propagates_after_retries(monkeypatch, tmp_path):
    """5xx on POST exhausts MAX_5XX_RETRIES and surfaces as HeygenAPIError."""
    from smm.heygen.client import render
    from smm.heygen.defaults import MAX_5XX_RETRIES
    from smm.heygen.errors import HeygenAPIError

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={"error": "boom"})

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    with pytest.raises(HeygenAPIError) as ei:
        render(
            script="ok", avatar_id="ava_1", voice_id="voi_1",
            out_dir=tmp_path / "run",
        )
    assert ei.value.status == 500
    assert calls["n"] == MAX_5XX_RETRIES


def test_render_failed_status_raises(monkeypatch, tmp_path):
    from smm.heygen.client import render
    from smm.heygen.errors import HeygenRenderFailedError

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        return httpx.Response(200, json=_load_fixture("status_failed.json"))

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    with pytest.raises(HeygenRenderFailedError):
        render(
            script="ok", avatar_id="ava_1", voice_id="voi_1",
            out_dir=tmp_path / "run",
        )


def test_render_partial_download_leaves_no_source_mp4(monkeypatch, tmp_path):
    """Partial mp4 download (network drop mid-stream) must not leave source.mp4
    or source.mp4.tmp behind — atomic-write guarantee from spec failure-surface."""
    from smm.heygen.client import render
    from smm.heygen.errors import HeygenDownloadError

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if "/v3/videos/" in str(req.url) and req.method == "GET":
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        raise httpx.ReadError("simulated network drop")

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    out_dir = tmp_path / "run"
    with pytest.raises(HeygenDownloadError):
        render(
            script="ok", avatar_id="ava_1", voice_id="voi_1",
            out_dir=out_dir,
        )
    assert not (out_dir / "source.mp4").exists()
    assert list(out_dir.glob("*.tmp")) == []


def test_render_writes_source_mp4_and_srt_at_expected_paths(monkeypatch, tmp_path):
    """Spec contract: output is exactly <out_dir>/source.mp4 + <out_dir>/source.srt."""
    from smm.heygen import client as cmod
    from smm.heygen.client import render

    srt_text = (FIX / "sample.srt").read_bytes()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if "/v3/videos/" in str(req.url) and req.method == "GET":
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        if str(req.url).endswith(".mp4"):
            return httpx.Response(200, content=b"mp4-bytes")
        if str(req.url).endswith(".srt"):
            return httpx.Response(200, content=srt_text)
        return httpx.Response(404)

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setattr(cmod, "_probe_duration_s", lambda p: 1.23)
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    out = tmp_path / "deep" / "nested" / "dir"
    art = render(
        script="x", avatar_id="a", voice_id="v",
        out_dir=out,
    )
    assert out.is_dir()
    assert art.video_path.name == "source.mp4"
    assert art.srt_path.name == "source.srt"
    assert list(out.glob("*.tmp")) == []


def test_build_create_payload_omits_speed_when_default():
    """FB2: speed=1.0 means no change; payload must NOT include `speed`
    so older HeyGen API versions don't see an unknown field."""
    from smm.heygen.client import _build_create_payload
    p = _build_create_payload(
        script="hello", avatar_id="a", voice_id="v",
        aspect_ratio="9:16", resolution="1080p",
    )
    assert "speed" not in p


def test_build_create_payload_includes_speed_when_non_default():
    """FB2: speed != 1.0 injects a top-level `speed` field as float."""
    from smm.heygen.client import _build_create_payload
    p = _build_create_payload(
        script="hello", avatar_id="a", voice_id="v",
        aspect_ratio="9:16", resolution="1080p",
        speed=1.15,
    )
    assert p["speed"] == 1.15
    assert isinstance(p["speed"], float)


def test_rendered_srt_is_parseable_by_existing_parser(monkeypatch, tmp_path):
    """Downstream stages call smm.heygen.srt.parse_srt on the artifact —
    confirm the bytes we write are well-formed."""
    from smm.heygen import client as cmod
    from smm.heygen.client import render
    from smm.heygen.srt import parse_srt

    srt_text = (FIX / "sample.srt").read_bytes()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json=_load_fixture("create_response.json"))
        if "/v3/videos/" in str(req.url) and req.method == "GET":
            return httpx.Response(200, json=_load_fixture("status_completed.json"))
        if str(req.url).endswith(".mp4"):
            return httpx.Response(200, content=b"any-bytes")
        if str(req.url).endswith(".srt"):
            return httpx.Response(200, content=srt_text)
        return httpx.Response(404)

    _install_mock_transport(monkeypatch, httpx.MockTransport(handler))
    monkeypatch.setattr(cmod, "_probe_duration_s", lambda p: 5.0)
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key")

    art = render(
        script="x", avatar_id="a", voice_id="v",
        out_dir=tmp_path / "run",
    )
    cues = parse_srt(art.srt_path)
    assert len(cues) == 2
    assert cues[0].index == 1
    assert cues[0].start_s == 0.0
    assert cues[0].end_s == 2.5
    assert "Red and black" in cues[0].text
