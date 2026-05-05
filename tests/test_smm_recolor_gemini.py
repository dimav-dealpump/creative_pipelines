"""Unit tests for GeminiImageGenAIClient. Real API gated by RUN_EXTERNAL=1.

Mirrors the SDK-mock pattern in tests/test_smm_gemini_client.py.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm" / "recolor"


def _png_bytes(path: Path) -> bytes:
    return path.read_bytes()


def test_gemini_image_client_recolor_returns_pil_image():
    """SDK mock: response carries one inline_data part with PNG bytes."""
    from smm.recolor.gemini import GeminiImageGenAIClient

    # Build a fake SDK response shaped like google.genai's GenerateContentResponse:
    # response.candidates[0].content.parts[0].inline_data.{data,mime_type}
    canned_png = _png_bytes(FIXTURE_DIR / "recolored_tiny.png")
    inline = MagicMock()
    inline.data = canned_png
    inline.mime_type = "image/png"
    part = MagicMock()
    part.inline_data = inline
    part.text = None
    content = MagicMock()
    content.parts = [part]
    candidate = MagicMock()
    candidate.content = content
    response = MagicMock()
    response.candidates = [candidate]
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = response

    with patch("smm.recolor.gemini.genai.Client", return_value=mock_client):
        client = GeminiImageGenAIClient(api_key="fake")
        out = client.recolor(
            source_png=_png_bytes(FIXTURE_DIR / "source_cutout_tiny.png"),
            prompt="Recolor this person's outfit to red top with black accents.",
        )
    assert isinstance(out, Image.Image)
    # Round-tripped PNG → mode is RGB or RGBA depending on the source bytes
    assert out.mode in {"RGB", "RGBA"}


def test_gemini_image_client_default_model():
    from smm.recolor.gemini import GeminiImageGenAIClient
    assert GeminiImageGenAIClient.DEFAULT_MODEL == "gemini-2.5-flash-image"


def test_gemini_image_client_no_image_in_response_raises():
    from smm.recolor.gemini import GeminiImageGenAIClient

    # Response has only a text part → no usable image.
    part = MagicMock()
    part.inline_data = None
    part.text = "I cannot do that."
    content = MagicMock()
    content.parts = [part]
    candidate = MagicMock()
    candidate.content = content
    response = MagicMock()
    response.candidates = [candidate]
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = response

    with patch("smm.recolor.gemini.genai.Client", return_value=mock_client):
        client = GeminiImageGenAIClient(api_key="fake")
        with pytest.raises(RuntimeError, match="no image"):
            client.recolor(source_png=b"\x89PNG", prompt="x")


def test_gemini_image_client_sdk_exception_wrapped_as_runtime_error():
    from smm.recolor.gemini import GeminiImageGenAIClient

    class FakeAPIError(Exception):
        pass

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = FakeAPIError("rate limited")

    with patch("smm.recolor.gemini.genai.Client", return_value=mock_client):
        client = GeminiImageGenAIClient(api_key="fake")
        with pytest.raises(RuntimeError, match="Gemini image-edit transport error.*FakeAPIError"):
            client.recolor(source_png=b"\x89PNG", prompt="x")
