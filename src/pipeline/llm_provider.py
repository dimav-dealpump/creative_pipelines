"""LLM provider abstraction: protocol + implementations for Gemini and OpenAI."""
from __future__ import annotations

import json
import logging
from typing import Protocol

from src.config import settings

logger = logging.getLogger(__name__)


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
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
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
            _ensure_genai()
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def call(self, system_prompt: str, user_prompt: str) -> tuple[dict, float]:
        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config={
                    "system_instruction": system_prompt,
                    "response_mime_type": "application/json",
                },
            )
        except (TypeError, AttributeError, ValueError):
            raise  # Don't mask programming errors
        except Exception as e:
            raise RuntimeError(f"Gemini API error: {e}") from e

        content = response.text
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Failed to parse Gemini response as JSON: {e}\nRaw: {content}"
            )

        cost = 0.0
        if response.usage_metadata is not None:
            cost = (
                response.usage_metadata.prompt_token_count * self.INPUT_COST_PER_M
                + response.usage_metadata.candidates_token_count * self.OUTPUT_COST_PER_M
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
