"""Unit tests for GeminiClient. Real API calls gated by RUN_EXTERNAL=1."""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest


def test_gemini_client_complete_returns_text():
    """Mock the SDK and verify the client extracts text from response.text."""
    from smm.extraction.gemini_client import GeminiClient

    mock_response = MagicMock()
    mock_response.text = "RESPONSE_TEXT"
    mock_response.candidates = [MagicMock()]
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("smm.extraction.gemini_client.genai.Client",
               return_value=mock_client):
        client = GeminiClient(api_key="fake")
        out = client.complete(system="SYS", user="USR")
        assert out == "RESPONSE_TEXT"


def test_gemini_client_passes_system_user_correctly():
    """system_instruction goes in config; user prompt goes in contents."""
    from smm.extraction.gemini_client import GeminiClient

    mock_response = MagicMock()
    mock_response.text = "{}"
    mock_response.candidates = [MagicMock()]
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("smm.extraction.gemini_client.genai.Client",
               return_value=mock_client):
        client = GeminiClient(api_key="fake")
        client.complete(system="SYS", user="USR")

    _, kwargs = mock_client.models.generate_content.call_args
    assert kwargs["contents"] == "USR"
    config = kwargs["config"]
    assert config["system_instruction"] == "SYS"


def test_gemini_client_default_model_is_flash():
    """Spec: gemini-2.5-flash for cost (Flash is ~50x cheaper than Opus for this task)."""
    from smm.extraction.gemini_client import GeminiClient
    assert GeminiClient.DEFAULT_MODEL == "gemini-2.5-flash"


def test_gemini_client_passes_json_mime_and_temperature_zero():
    """Extraction requires deterministic JSON output."""
    from smm.extraction.gemini_client import GeminiClient

    mock_response = MagicMock()
    mock_response.text = "{}"
    mock_response.candidates = [MagicMock()]
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("smm.extraction.gemini_client.genai.Client",
               return_value=mock_client):
        client = GeminiClient(api_key="fake")
        client.complete(system="SYS", user="USR")

    _, kwargs = mock_client.models.generate_content.call_args
    config = kwargs["config"]
    assert config["response_mime_type"] == "application/json"
    assert config["temperature"] == 0.0
    assert kwargs["model"] == "gemini-2.5-flash"


def test_gemini_client_no_api_key_raises():
    from smm.extraction.gemini_client import GeminiClient
    client = GeminiClient(api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        client.complete(system="s", user="u")


def test_gemini_client_empty_candidates_raises():
    from smm.extraction.gemini_client import GeminiClient

    mock_response = MagicMock()
    mock_response.candidates = []  # empty (content filter)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("smm.extraction.gemini_client.genai.Client",
               return_value=mock_client):
        client = GeminiClient(api_key="fake")
        with pytest.raises(RuntimeError, match="empty|filtered"):
            client.complete(system="s", user="u")


def test_gemini_client_wraps_sdk_exception_as_runtime_error():
    """SDK APIError (subclass of Exception, not RuntimeError) must be wrapped."""
    from smm.extraction.gemini_client import GeminiClient

    class FakeAPIError(Exception):
        """Stands in for google.genai.errors.APIError (also Exception, not RuntimeError)."""

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = FakeAPIError("rate limited")

    with patch("smm.extraction.gemini_client.genai.Client",
               return_value=mock_client):
        client = GeminiClient(api_key="fake")
        with pytest.raises(RuntimeError, match="Gemini transport error.*FakeAPIError.*rate limited"):
            client.complete(system="s", user="u")


@pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1",
    reason="RUN_EXTERNAL=1 required for live Gemini call",
)
def test_gemini_client_smoke_real_api():
    """Real round-trip — costs a fraction of a cent per run."""
    from smm.extraction.gemini_client import GeminiClient
    client = GeminiClient()  # picks up settings.gemini_api_key
    out = client.complete(
        system='Reply with the JSON object {"ok": true}.',
        user="ping",
    )
    assert "ok" in out.lower()
    assert "true" in out.lower()
