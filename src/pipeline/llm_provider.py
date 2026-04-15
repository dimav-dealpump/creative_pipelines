"""LLM provider abstraction: protocol + implementations for Gemini and OpenAI."""
from __future__ import annotations

import json
import logging
from typing import Protocol

from src.config import settings
from src.pipeline.gemini_retry import call_with_retry

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = ("429", "503")


def _parse_json_lenient(content: str) -> dict:
    """Parse JSON from LLM output, tolerating common issues like trailing braces.

    LLMs sometimes wrap JSON in extra braces or add trailing characters.
    First tries strict parse, then falls back to finding the outermost valid
    JSON object via bracket matching.
    """
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Find the first '{' and match braces to find the end of the JSON object
    start = content.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in response:\n{content}")

    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(content[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\":
            if in_string:
                escape = True
            continue
        if ch == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = content[start:i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass  # Keep scanning

    raise ValueError(f"Failed to extract valid JSON from response:\n{content}")


class LLMOverloadedError(RuntimeError):
    """Raised when the LLM API returns a retryable overload/rate-limit error (429, 503)."""


class LLMProvider(Protocol):
    """Contract for LLM providers used by BriefProcessor."""

    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        """Send prompts to LLM, return parsed JSON dict and cost in USD."""
        ...


class OpenAIProvider:
    """OpenAI LLM provider."""

    DEFAULT_MODEL = "gpt-4o-mini"
    INPUT_COST_PER_M = 0.15
    OUTPUT_COST_PER_M = 0.60

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or self.DEFAULT_MODEL
        self._api_key = api_key or settings.openai_api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "OpenAI API key not configured. Set OPENAI_API_KEY in .env"
                )
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        from openai import APIError

        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        except APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        if not response.choices:
            raise ValueError("LLM returned empty choices list (possibly content filtered)")

        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty content (possibly refused or content filtered)")
        try:
            data = _parse_json_lenient(content)
        except ValueError as e:
            raise ValueError(
                f"Failed to parse OpenAI response as JSON: {e}\nRaw: {content}"
            )

        cost = 0.0
        if response.usage is not None:
            cost = (
                response.usage.prompt_tokens * self.INPUT_COST_PER_M
                + response.usage.completion_tokens * self.OUTPUT_COST_PER_M
            ) / 1_000_000

        return data, cost


# Module-level lazy import placeholder (must exist for @patch to work)
genai = None


def _ensure_genai():
    global genai
    if genai is None:
        from google import genai as _genai
        genai = _genai
    return genai


class GeminiProvider:
    """Google Gemini LLM provider."""

    DEFAULT_MODEL = "gemini-2.5-flash"
    # Pricing per 1M tokens (under 200k context)
    INPUT_COST_PER_M = 0.30
    OUTPUT_COST_PER_M = 2.50

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or self.DEFAULT_MODEL
        self._api_key = api_key or settings.gemini_api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "Gemini API key not configured. Set GEMINI_API_KEY in .env"
                )
            _ensure_genai()
            from google.genai.types import HttpOptions
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=HttpOptions(timeout=60_000),  # 60s client-side cap
            )
        return self._client

    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        import httpx
        client = self._get_client()

        def _do_call():
            return client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config={
                    "system_instruction": system_prompt,
                    "response_mime_type": "application/json",
                    "temperature": 0.0,
                },
            )

        try:
            response = call_with_retry(_do_call, label="gemini_provider")
        except (TypeError, AttributeError):
            raise  # Don't mask programming errors
        except httpx.ReadTimeout as e:
            raise LLMOverloadedError(f"Gemini API timed out after retries: {e}") from e
        except Exception as e:
            from google.genai.errors import ServerError as _ServerError
            if isinstance(e, _ServerError):
                raise LLMOverloadedError(f"Gemini API overloaded after retries: {e}") from e
            err_str = str(e)
            if any(code in err_str for code in _RETRYABLE_STATUS_CODES):
                raise LLMOverloadedError(f"Gemini API overloaded: {e}") from e
            raise RuntimeError(f"Gemini API error: {e}") from e

        if not response.candidates:
            raise ValueError(
                "Gemini returned no candidates (possibly content filtered)"
            )

        content = response.text
        try:
            data = _parse_json_lenient(content)
        except ValueError as e:
            raise ValueError(
                f"Failed to parse Gemini response as JSON: {e}\nRaw: {content}"
            )

        cost = 0.0
        if response.usage_metadata is not None:
            prompt_tokens = getattr(
                response.usage_metadata, "prompt_token_count", 0
            ) or 0
            output_tokens = getattr(
                response.usage_metadata, "candidates_token_count", 0
            ) or 0
            cost = (
                prompt_tokens * self.INPUT_COST_PER_M
                + output_tokens * self.OUTPUT_COST_PER_M
            ) / 1_000_000

        return data, cost


def create_llm_provider(
    provider: str | None = None,
    model: str | None = None,
) -> LLMProvider:
    """Create an LLM provider based on config or explicit overrides."""
    provider_name = provider or settings.llm_provider
    if provider_name == "gemini":
        return GeminiProvider(model=model or settings.llm_model or None)
    elif provider_name == "openai":
        return OpenAIProvider(model=model or settings.llm_model or None)
    else:
        raise ValueError(
            f"Unknown LLM provider '{provider_name}'. Valid: gemini, openai"
        )
