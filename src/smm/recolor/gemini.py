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
from typing import Protocol, runtime_checkable

from google import genai
from google.genai import types
from google.genai.types import HttpOptions
from PIL import Image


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

    def recolor(self, *, source_png: bytes, prompt: str) -> Image.Image:
        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=source_png, mime_type="image/png"),
                    prompt,
                ],
            )
        except Exception as e:
            raise RuntimeError(
                f"Gemini image-edit transport error: {type(e).__name__}: {e}"
            ) from e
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
