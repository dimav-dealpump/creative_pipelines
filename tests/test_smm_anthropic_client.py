"""Unit tests for AnthropicClient. Real API calls gated by RUN_EXTERNAL=1."""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest


def test_anthropic_client_complete_returns_text_from_first_block():
    """Mock the SDK and verify the client extracts text from response.content[0].text."""
    from smm.extraction.anthropic_client import AnthropicClient

    mock_block = MagicMock()
    mock_block.text = "RESPONSE_TEXT"
    mock_response = MagicMock()
    mock_response.content = [mock_block]

    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        out = client.complete(system="SYS", user="USR")
        assert out == "RESPONSE_TEXT"


def test_anthropic_client_uses_prompt_caching_on_system():
    """The system block must be tagged with cache_control: ephemeral."""
    from smm.extraction.anthropic_client import AnthropicClient

    mock_block = MagicMock()
    mock_block.text = "{}"
    mock_response = MagicMock()
    mock_response.content = [mock_block]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        client.complete(system="SYS", user="USR")

    args, kwargs = mock_client.messages.create.call_args
    system_arg = kwargs["system"]
    # System must be a list of blocks (the only way to attach cache_control)
    assert isinstance(system_arg, list), "system must be a list of blocks for cache_control"
    assert system_arg[0]["type"] == "text"
    assert system_arg[0]["text"] == "SYS"
    assert system_arg[0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_client_default_model_is_claude_4_7():
    """Spec: Claude 4.7. Default model id is `claude-opus-4-7`."""
    from smm.extraction.anthropic_client import AnthropicClient
    assert AnthropicClient.DEFAULT_MODEL == "claude-opus-4-7"


def test_anthropic_client_passes_temperature_zero():
    """Extraction is deterministic; temperature must be 0 by default."""
    from smm.extraction.anthropic_client import AnthropicClient

    mock_block = MagicMock()
    mock_block.text = "{}"
    mock_response = MagicMock()
    mock_response.content = [mock_block]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        client.complete(system="SYS", user="USR")

    _, kwargs = mock_client.messages.create.call_args
    assert kwargs["temperature"] == 0.0
    assert kwargs["model"] == "claude-opus-4-7"
    assert kwargs["max_tokens"] >= 2048


def test_anthropic_client_no_api_key_raises():
    from smm.extraction.anthropic_client import AnthropicClient
    client = AnthropicClient(api_key="")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        client.complete(system="s", user="u")


def test_anthropic_client_empty_response_raises():
    from smm.extraction.anthropic_client import AnthropicClient

    mock_response = MagicMock()
    mock_response.content = []  # empty
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response

    with patch("smm.extraction.anthropic_client.anthropic.Anthropic",
               return_value=mock_client):
        client = AnthropicClient(api_key="fake")
        with pytest.raises(RuntimeError, match="empty"):
            client.complete(system="s", user="u")


@pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1",
    reason="RUN_EXTERNAL=1 required for live Anthropic call",
)
def test_anthropic_client_smoke_real_api():
    """Real round-trip — costs a few cents per run."""
    from smm.extraction.anthropic_client import AnthropicClient
    client = AnthropicClient()  # picks up settings.anthropic_api_key
    out = client.complete(
        system='Reply with the JSON object {"ok": true}.',
        user="ping",
    )
    assert "ok" in out.lower()
    assert "true" in out.lower()
