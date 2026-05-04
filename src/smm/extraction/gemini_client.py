"""Gemini SDK adapter implementing LLMClient.

Uses `gemini-2.5-flash` with native JSON output mode (`response_mime_type:
"application/json"`) and temperature 0 for deterministic structured extraction.

The system prompt is small (~1.5K tokens), so explicit context caching is
unnecessary at the current call volume. Real API used only when explicitly
invoked. Unit tests mock `genai.Client`.
"""
from __future__ import annotations

from google import genai
from google.genai.types import HttpOptions


def _default_api_key() -> str:
    """Lazy import — keeps module import cheap and tolerant of missing .env."""
    from src.config import settings
    return settings.gemini_api_key


class GeminiClient:
    """LLMClient backed by gemini-2.5-flash with JSON-mode output."""

    DEFAULT_MODEL = "gemini-2.5-flash"
    DEFAULT_TIMEOUT_MS = 60_000  # match GeminiProvider in src/pipeline/llm_provider.py

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else _default_api_key()
        self.model = model or self.DEFAULT_MODEL
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "GEMINI_API_KEY not configured. Set gemini_api_key in .env"
                )
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS),
            )
        return self._client

    def complete(self, *, system: str, user: str) -> str:
        """Call Gemini with system_instruction + user message. Return raw JSON text."""
        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=user,
                config={
                    "system_instruction": system,
                    "response_mime_type": "application/json",
                    "temperature": 0.0,
                },
            )
        except Exception as e:
            # Wrap any SDK / transport error as RuntimeError per LLMClient contract.
            # Catches google.genai.errors.APIError (Exception subclass, NOT RuntimeError),
            # httpx.HTTPError, timeouts, and any other unexpected raise.
            raise RuntimeError(f"Gemini transport error: {type(e).__name__}: {e}") from e
        if not response.candidates:
            raise RuntimeError(
                "Gemini returned no candidates (possibly content filtered)"
            )
        text = response.text
        if not isinstance(text, str):
            raise RuntimeError(
                f"Gemini response has no .text (type={type(text).__name__})"
            )
        return text
