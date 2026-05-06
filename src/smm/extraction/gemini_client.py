"""Gemini SDK adapter implementing LLMClient.

Uses `gemini-2.5-flash` with native JSON output mode (`response_mime_type:
"application/json"`) and temperature 0 for deterministic structured extraction.

The system prompt is small (~1.5K tokens), so explicit context caching is
unnecessary at the current call volume. Real API used only when explicitly
invoked. Unit tests mock `genai.Client`.

Transport-error retry mirrors `smm.recolor.gemini`: 3 attempts with 1s/2s
exponential backoff on 429 + 5xx APIError + httpx.HTTPError. 4xx-other-than-429
raises immediately so auth / bad-prompt failures don't burn three attempts.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai.types import HttpOptions

_log = logging.getLogger("smm.extract")

MAX_RETRIES = 3
RETRY_BASE_DELAY_S = 1.0
assert MAX_RETRIES >= 1, "MAX_RETRIES must be >= 1; complete() relies on the loop running at least once"


def _is_retryable_transport_error(exc: BaseException) -> bool:
    """True for 429/5xx APIErrors and httpx network errors. False for 4xx auth/bad-request,
    content-filter responses, and any error our own code raises after the SDK returns.

    Assumes the SDK's own retry policy is off (the default with `HttpOptions(timeout=...)`
    and no `retry_options`). If `retry_options` is ever enabled with `reraise=False`,
    failures arrive as `tenacity.RetryError` — not handled here; revisit the predicate.
    """
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", 0) or 0
        return code == 429 or 500 <= code < 600
    return isinstance(exc, httpx.HTTPError)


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
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else _default_api_key()
        self.model = model or self.DEFAULT_MODEL
        self._sleep_fn = sleep_fn if sleep_fn is not None else time.sleep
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
        """Call Gemini with system_instruction + user message. Return raw JSON text.

        Retries 429/5xx transport errors up to MAX_RETRIES with exponential
        backoff (1s, 2s). Wraps any final / non-retryable SDK error as
        RuntimeError per LLMClient contract.
        """
        client = self._get_client()
        last_exc: BaseException | None = None
        for attempt in range(MAX_RETRIES):
            try:
                _log.info(
                    "gemini_call model=%s attempt=%d/%d",
                    self.model, attempt + 1, MAX_RETRIES,
                )
                response = client.models.generate_content(
                    model=self.model,
                    contents=user,
                    config={
                        "system_instruction": system,
                        "response_mime_type": "application/json",
                        "temperature": 0.0,
                    },
                )
                break
            except Exception as e:
                last_exc = e
                if not _is_retryable_transport_error(e) or attempt + 1 == MAX_RETRIES:
                    # Wrap any SDK / transport error as RuntimeError per LLMClient
                    # contract. Catches google.genai.errors.APIError (Exception
                    # subclass, NOT RuntimeError), httpx.HTTPError, timeouts, and
                    # any other unexpected raise.
                    if attempt + 1 == MAX_RETRIES:
                        _log.error(
                            "gemini retries exhausted (%d/%d): %s: %s",
                            attempt + 1, MAX_RETRIES, type(e).__name__, e,
                        )
                    else:
                        _log.warning(
                            "gemini non-retryable error: %s: %s",
                            type(e).__name__, e,
                        )
                    raise RuntimeError(
                        f"Gemini transport error: {type(e).__name__}: {e}"
                    ) from e
                delay = RETRY_BASE_DELAY_S * (2 ** attempt)
                _log.warning(
                    "gemini retryable error (attempt %d/%d): %s: %s — sleeping %.1fs",
                    attempt + 1, MAX_RETRIES, type(e).__name__, e, delay,
                )
                self._sleep_fn(delay)
        else:  # pragma: no cover — loop always breaks or raises above
            raise RuntimeError(
                f"Gemini transport error after {MAX_RETRIES} attempts: {last_exc}"
            )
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
