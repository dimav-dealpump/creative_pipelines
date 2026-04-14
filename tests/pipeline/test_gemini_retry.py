"""Tests for the shared Gemini retry helper."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.gemini_retry import call_with_retry, _is_retriable


class _FakeServerError(Exception):
    """Stand-in for google.genai.errors.ServerError."""
    pass


class _FakeClientError(Exception):
    def __init__(self, message: str = "", code: int = 400):
        super().__init__(message)
        self.code = code


class TestIsRetriable:
    def test_server_error_is_retriable(self, monkeypatch):
        fake_module = MagicMock()
        fake_module.ServerError = _FakeServerError
        fake_module.ClientError = _FakeClientError
        monkeypatch.setitem(
            __import__("sys").modules,
            "google.genai.errors",
            fake_module,
        )
        assert _is_retriable(_FakeServerError("503")) is True

    def test_client_error_429_is_retriable(self, monkeypatch):
        fake_module = MagicMock()
        fake_module.ServerError = _FakeServerError
        fake_module.ClientError = _FakeClientError
        monkeypatch.setitem(
            __import__("sys").modules,
            "google.genai.errors",
            fake_module,
        )
        assert _is_retriable(_FakeClientError("rate limit", code=429)) is True

    def test_client_error_401_is_not_retriable(self, monkeypatch):
        fake_module = MagicMock()
        fake_module.ServerError = _FakeServerError
        fake_module.ClientError = _FakeClientError
        monkeypatch.setitem(
            __import__("sys").modules,
            "google.genai.errors",
            fake_module,
        )
        assert _is_retriable(_FakeClientError("unauthorized", code=401)) is False

    def test_httpx_read_timeout_is_retriable(self):
        import httpx
        assert _is_retriable(httpx.ReadTimeout("timed out")) is True

    def test_value_error_is_not_retriable(self):
        assert _is_retriable(ValueError("bad json")) is False

    def test_runtime_error_is_not_retriable(self):
        assert _is_retriable(RuntimeError("nope")) is False


class TestCallWithRetry:
    def test_returns_first_success(self):
        fn = MagicMock(return_value="ok")
        assert call_with_retry(fn, label="test") == "ok"
        assert fn.call_count == 1

    def test_retries_on_retriable_then_succeeds(self):
        import httpx
        fn = MagicMock(side_effect=[httpx.ReadTimeout("1"), "ok"])
        with patch("src.pipeline.gemini_retry.time.sleep"):
            result = call_with_retry(fn, label="test")
        assert result == "ok"
        assert fn.call_count == 2

    def test_gives_up_after_max_attempts(self):
        import httpx
        fn = MagicMock(side_effect=httpx.ReadTimeout("persistent"))
        with patch("src.pipeline.gemini_retry.time.sleep"), \
             pytest.raises(httpx.ReadTimeout):
            call_with_retry(fn, label="test")
        assert fn.call_count == 5  # MAX_ATTEMPTS

    def test_does_not_retry_non_retriable(self):
        fn = MagicMock(side_effect=ValueError("bad data"))
        with pytest.raises(ValueError):
            call_with_retry(fn, label="test")
        assert fn.call_count == 1  # no retry

    def test_uses_configured_delays(self):
        import httpx
        fn = MagicMock(side_effect=[
            httpx.ReadTimeout("1"),
            httpx.ReadTimeout("2"),
            "ok",
        ])
        with patch("src.pipeline.gemini_retry.time.sleep") as mock_sleep:
            call_with_retry(fn, label="test")
        # First delay index=0 → 2s, second delay index=1 → 4s
        calls = [c.args[0] for c in mock_sleep.call_args_list]
        assert calls == [2, 4]
