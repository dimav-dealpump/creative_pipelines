"""Tests for LLM provider abstraction."""
import json
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.llm_provider import GeminiProvider, OpenAIProvider, create_llm_provider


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
    def test_call_none_content_raises(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = None
        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key")
        with pytest.raises(ValueError, match="empty content"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.settings")
    def test_empty_api_key_raises(self, mock_settings):
        mock_settings.openai_api_key = ""
        provider = OpenAIProvider()
        with pytest.raises(ValueError, match="OpenAI API key not configured"):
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


class TestGeminiProvider:
    def test_default_model(self):
        provider = GeminiProvider(api_key="test-key")
        assert provider.model == "gemini-2.5-flash"

    def test_custom_model(self):
        provider = GeminiProvider(model="gemini-2.5-pro", api_key="test-key")
        assert provider.model == "gemini-2.5-pro"

    def test_lazy_client_init(self):
        provider = GeminiProvider(api_key="test-key")
        assert provider._client is None

    @patch("src.pipeline.llm_provider.genai")
    def test_call_returns_parsed_json_and_cost(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = json.dumps({"key": "value"})
        mock_response.usage_metadata.prompt_token_count = 100
        mock_response.usage_metadata.candidates_token_count = 50
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        data, cost = provider.call("system prompt", "user prompt")

        assert data == {"key": "value"}
        expected_cost = (100 * 0.30 + 50 * 2.50) / 1_000_000
        assert abs(cost - expected_cost) < 1e-9

    @patch("src.pipeline.llm_provider.genai")
    def test_call_passes_correct_config(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = json.dumps({"ok": True})
        mock_response.usage_metadata.prompt_token_count = 0
        mock_response.usage_metadata.candidates_token_count = 0
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        provider.call("Be helpful", "Hello")

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-2.5-flash"
        assert call_kwargs["contents"] == "Hello"
        assert call_kwargs["config"]["system_instruction"] == "Be helpful"
        assert call_kwargs["config"]["response_mime_type"] == "application/json"

    @patch("src.pipeline.llm_provider.genai")
    def test_call_api_error_wrapped(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.side_effect = ConnectionError("quota exceeded")

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(RuntimeError, match="Gemini API error"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.genai")
    def test_call_503_raises_overloaded_error(self, mock_genai):
        from src.pipeline.llm_provider import LLMOverloadedError

        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("503 Service Unavailable")

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMOverloadedError, match="overloaded"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.genai")
    def test_call_429_raises_overloaded_error(self, mock_genai):
        from src.pipeline.llm_provider import LLMOverloadedError

        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("429 Resource exhausted")

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(LLMOverloadedError, match="overloaded"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.genai")
    def test_call_invalid_json_raises(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = "not json"
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(ValueError, match="Failed to parse Gemini response"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.genai")
    def test_call_no_candidates_raises(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.candidates = []
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(ValueError, match="no candidates"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.settings")
    def test_empty_api_key_raises(self, mock_settings):
        mock_settings.gemini_api_key = ""
        provider = GeminiProvider()
        with pytest.raises(ValueError, match="Gemini API key not configured"):
            provider.call("sys", "user")

    @patch("src.pipeline.llm_provider.genai")
    def test_call_none_token_counts(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = json.dumps({"ok": True})
        mock_response.usage_metadata.prompt_token_count = None
        mock_response.usage_metadata.candidates_token_count = None
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        _, cost = provider.call("sys", "user")
        assert cost == 0.0

    @patch("src.pipeline.llm_provider.genai")
    def test_call_no_usage_metadata_returns_zero_cost(self, mock_genai):
        mock_client = MagicMock()
        mock_genai.Client.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = json.dumps({"ok": True})
        mock_response.usage_metadata = None
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        _, cost = provider.call("sys", "user")
        assert cost == 0.0


class TestCreateLlmProvider:
    @patch("src.pipeline.llm_provider.settings")
    def test_gemini_default(self, mock_settings):
        mock_settings.llm_provider = "gemini"
        mock_settings.llm_model = ""
        mock_settings.gemini_api_key = "test-key"
        provider = create_llm_provider()
        assert isinstance(provider, GeminiProvider)
        assert provider.model == "gemini-2.5-flash"

    @patch("src.pipeline.llm_provider.settings")
    def test_openai_provider(self, mock_settings):
        mock_settings.llm_provider = "openai"
        mock_settings.llm_model = ""
        mock_settings.openai_api_key = "test-key"
        provider = create_llm_provider()
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "gpt-4o-mini"

    @patch("src.pipeline.llm_provider.settings")
    def test_explicit_provider_override(self, mock_settings):
        mock_settings.llm_provider = "gemini"
        mock_settings.openai_api_key = "test-key"
        provider = create_llm_provider(provider="openai")
        assert isinstance(provider, OpenAIProvider)

    @patch("src.pipeline.llm_provider.settings")
    def test_model_override(self, mock_settings):
        mock_settings.llm_provider = "gemini"
        mock_settings.llm_model = ""
        mock_settings.gemini_api_key = "test-key"
        provider = create_llm_provider(model="gemini-2.5-pro")
        assert isinstance(provider, GeminiProvider)
        assert provider.model == "gemini-2.5-pro"

    @patch("src.pipeline.llm_provider.settings")
    def test_settings_model_used(self, mock_settings):
        mock_settings.llm_provider = "openai"
        mock_settings.llm_model = "gpt-4o"
        mock_settings.openai_api_key = "test-key"
        provider = create_llm_provider()
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "gpt-4o"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            create_llm_provider(provider="anthropic")
