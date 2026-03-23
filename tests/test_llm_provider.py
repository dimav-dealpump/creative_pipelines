"""Tests for LLM provider abstraction."""
import json
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.llm_provider import OpenAIProvider


class TestOpenAIProvider:
    def test_default_model(self):
        provider = OpenAIProvider(api_key="test-key")
        assert provider.model == "gpt-4o-mini"

    def test_custom_model(self):
        provider = OpenAIProvider(model="gpt-4o", api_key="test-key")
        assert provider.model == "gpt-4o"

    def test_lazy_client_init(self):
        """Client is not created until first call."""
        provider = OpenAIProvider(api_key="test-key")
        assert provider._client is None

    @patch("openai.OpenAI")
    def test_call_returns_parsed_json_and_cost(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"key": "value"})
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        data, cost = provider.call("system prompt", "user prompt")

        assert data == {"key": "value"}
        expected_cost = (100 * 0.15 + 50 * 0.60) / 1_000_000
        assert abs(cost - expected_cost) < 1e-9

    @patch("openai.OpenAI")
    def test_call_passes_correct_messages(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"ok": True})
        mock_response.usage.prompt_tokens = 0
        mock_response.usage.completion_tokens = 0
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        provider.call("Be helpful", "Hello")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["messages"] == [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
        ]
        assert call_kwargs["response_format"] == {"type": "json_object"}

    @patch("openai.OpenAI")
    def test_call_empty_choices_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = []
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        with pytest.raises(ValueError, match="empty choices"):
            provider.call("sys", "user")

    @patch("openai.OpenAI")
    def test_call_api_error_wrapped(self, mock_openai_cls):
        from openai import APIError

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.side_effect = APIError(
            message="rate limit", request=MagicMock(), body=None,
        )

        provider = OpenAIProvider(api_key="test-key")
        with pytest.raises(RuntimeError, match="OpenAI API error"):
            provider.call("sys", "user")

    @patch("openai.OpenAI")
    def test_call_invalid_json_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "not valid json"
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        with pytest.raises(ValueError, match="Failed to parse OpenAI response"):
            provider.call("sys", "user")

    @patch("openai.OpenAI")
    def test_call_no_usage_returns_zero_cost(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"ok": True})
        mock_response.usage = None
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        _, cost = provider.call("sys", "user")
        assert cost == 0.0
