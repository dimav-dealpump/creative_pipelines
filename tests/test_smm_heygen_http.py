"""Unit tests for src/smm/heygen/_http.py.

Covers: API-key loading from env + .env, retry-on-5xx with exponential backoff,
non-retried 4xx, x-api-key header injection.
"""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest


def test_load_api_key_from_env(monkeypatch):
    from smm.heygen._http import load_api_key
    monkeypatch.setenv("HEYGEN_API_KEY", "test_key_xyz")
    assert load_api_key() == "test_key_xyz"


def test_load_api_key_from_dotenv(monkeypatch, tmp_path):
    from smm.heygen import _http
    monkeypatch.delenv("HEYGEN_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text('HEYGEN_API_KEY="dotenv_key"\n')
    monkeypatch.setattr(_http, "DOTENV_PATH", env)
    assert _http.load_api_key() == "dotenv_key"


def test_load_api_key_missing_raises(monkeypatch, tmp_path):
    from smm.heygen import _http
    from smm.heygen.errors import HeygenError
    monkeypatch.delenv("HEYGEN_API_KEY", raising=False)
    monkeypatch.setattr(_http, "DOTENV_PATH", tmp_path / "missing.env")
    with pytest.raises(HeygenError, match="HEYGEN_API_KEY"):
        _http.load_api_key()


def test_load_api_key_dotenv_whitespace_value_treated_as_missing(monkeypatch, tmp_path):
    """HEYGEN_API_KEY=   in .env should NOT silently become empty x-api-key header."""
    from smm.heygen import _http
    from smm.heygen.errors import HeygenError
    monkeypatch.delenv("HEYGEN_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("HEYGEN_API_KEY=   \n")
    monkeypatch.setattr(_http, "DOTENV_PATH", env)
    with pytest.raises(HeygenError, match="HEYGEN_API_KEY"):
        _http.load_api_key()


def test_make_client_injects_x_api_key_header():
    from smm.heygen._http import make_client
    with make_client(api_key="key_abc") as c:
        assert c.headers["x-api-key"] == "key_abc"
        assert c.headers["Accept"] == "application/json"


def test_request_with_retry_succeeds_on_first_try():
    from smm.heygen._http import request_with_retry

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        resp = request_with_retry(client, "GET", "https://x.y/z")
    assert resp.status_code == 200
    assert calls["n"] == 1


def test_request_with_retry_retries_5xx_then_succeeds():
    from smm.heygen._http import request_with_retry

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": "transient"})
        return httpx.Response(200, json={"ok": True})

    sleeps: list[float] = []
    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        resp = request_with_retry(client, "GET", "https://x.y/z", sleep_fn=sleeps.append)
    assert resp.status_code == 200
    assert calls["n"] == 3
    # exponential backoff: sleep before retry 1 (1s), then before retry 2 (2s).
    # No sleep after the (successful) third call.
    assert sleeps == [1.0, 2.0]


def test_request_with_retry_gives_up_after_max_5xx():
    from smm.heygen._http import request_with_retry
    from smm.heygen.errors import HeygenAPIError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(HeygenAPIError) as ei:
            request_with_retry(client, "GET", "https://x.y/z", sleep_fn=lambda _: None)
    assert ei.value.status == 500


def test_request_with_retry_does_not_retry_4xx():
    from smm.heygen._http import request_with_retry
    from smm.heygen.errors import HeygenAPIError

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": "bad avatar_id"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(HeygenAPIError) as ei:
            request_with_retry(client, "GET", "https://x.y/z", sleep_fn=lambda _: None)
    assert ei.value.status == 400
    assert calls["n"] == 1
