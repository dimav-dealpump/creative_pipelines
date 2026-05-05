"""Gemini image-edit transport for the recolor pipeline.

Two surfaces:
    GeminiImageClient  — Protocol for dependency injection (tests inject a fake)
    GeminiImageGenAIClient  — google-genai SDK adapter (real network)

The Protocol returns a PIL.Image.Image (NOT bytes) because the recolor
pipeline immediately rematts the result via PIL — keeping bytes would force
a round-trip serialise/deserialise.
"""
from __future__ import annotations

import io
import time
from typing import Callable, Protocol, runtime_checkable

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from google.genai.types import HttpOptions
from PIL import Image


MAX_RETRIES = 3
RETRY_BASE_DELAY_S = 1.0
assert MAX_RETRIES >= 1, "MAX_RETRIES must be >= 1; recolor() relies on the loop running at least once"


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


@runtime_checkable
class GeminiImageClient(Protocol):
    """Minimal contract: source PNG bytes + text prompt → PIL Image of recolored output.

    Implementations MUST raise RuntimeError (or a subclass) on any failure
    — transport, content filtering, missing image in response. The recolor
    pipeline does not retry; it surfaces the error as RecolorError.
    """

    def recolor(self, *, source_png: bytes, prompt: str) -> Image.Image:
        ...


class GeminiImageGenAIClient:
    """GeminiImageClient backed by google-genai SDK + gemini-2.5-flash-image."""

    DEFAULT_MODEL = "gemini-2.5-flash-image"
    DEFAULT_TIMEOUT_MS = 120_000  # image edit is slower than text completion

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

    def recolor(self, *, source_png: bytes, prompt: str) -> Image.Image:
        client = self._get_client()
        last_exc: BaseException | None = None
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=[
                        types.Part.from_bytes(data=source_png, mime_type="image/png"),
                        prompt,
                    ],
                )
                break
            except Exception as e:
                last_exc = e
                if not _is_retryable_transport_error(e) or attempt + 1 == MAX_RETRIES:
                    raise RuntimeError(
                        f"Gemini image-edit transport error: {type(e).__name__}: {e}"
                    ) from e
                self._sleep_fn(RETRY_BASE_DELAY_S * (2 ** attempt))
        else:  # pragma: no cover — loop always breaks or raises above
            raise RuntimeError(
                f"Gemini image-edit transport error after {MAX_RETRIES} attempts: {last_exc}"
            )
        if not response.candidates:
            raise RuntimeError(
                "Gemini image-edit returned no candidates (possibly content filtered)"
            )
        # Walk parts looking for the first inline_data with an image/* mime.
        # `parts` can be None when the SDK returns a malformed candidate; treat
        # as empty so we hit the explicit "no image part" raise below.
        for part in (response.candidates[0].content.parts or []):
            inline = getattr(part, "inline_data", None)
            if inline is None:
                continue
            mime = getattr(inline, "mime_type", "") or ""
            if not mime.startswith("image/"):
                continue
            try:
                return Image.open(io.BytesIO(inline.data))
            except Exception as e:
                raise RuntimeError(
                    f"Gemini returned malformed image bytes (mime={mime!r}): {e}"
                ) from e
        raise RuntimeError(
            "Gemini image-edit response contained no image part "
            "(possibly model emitted text-only refusal)"
        )
