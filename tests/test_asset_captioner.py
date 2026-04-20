"""Unit tests for AssetCaptioner (Gemini 2.5 Flash). All Gemini calls mocked."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


def _make_image() -> Image.Image:
    return Image.new("RGB", (32, 32), color=(128, 128, 128))


def _make_client(text_response: str):
    """Build a mock genai client whose generate_content returns text_response."""
    resp = SimpleNamespace(text=text_response, usage_metadata=SimpleNamespace(
        prompt_token_count=100, candidates_token_count=20,
    ))
    models = MagicMock()
    models.generate_content.return_value = resp
    return SimpleNamespace(models=models)


def test_caption_asset_parses_valid_json(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "a young woman scrolls on her phone"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    out = captioner.caption_asset(
        keyframes=[_make_image(), _make_image(), _make_image()],
        metadata={"scene_type": "hook", "tags": ["fashion"], "duration_sec": 2.4},
    )
    assert out == "a young woman scrolls on her phone"


def test_caption_asset_raises_on_malformed_json(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client("not json")
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    with pytest.raises(json.JSONDecodeError):
        captioner.caption_asset(
            keyframes=[_make_image()], metadata={"scene_type": None, "tags": [], "duration_sec": 1.0},
        )


def test_caption_asset_rejects_whitespace_only_caption(tmp_path):
    """Whitespace-only captions must raise, not embed as empty string."""
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "   "}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    with pytest.raises(json.JSONDecodeError):
        captioner.caption_asset(
            keyframes=[_make_image()],
            metadata={"scene_type": None, "tags": [], "duration_sec": 1.0},
        )


def test_caption_asset_accumulates_cost(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "x"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    assert captioner.total_cost_usd == 0.0
    for _ in range(3):
        captioner.caption_asset(
            keyframes=[_make_image()], metadata={"scene_type": None, "tags": [], "duration_sec": 1.0},
        )
    assert captioner.total_cost_usd > 0.0


def test_caption_asset_sends_all_keyframes_as_parts(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "x"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    captioner.caption_asset(
        keyframes=[_make_image(), _make_image(), _make_image()],
        metadata={"scene_type": "hook", "tags": ["fashion"], "duration_sec": 2.4},
    )
    call_args, call_kwargs = client.models.generate_content.call_args
    contents = call_kwargs["contents"] if "contents" in call_kwargs else call_args[0]
    parts = contents[0].parts if hasattr(contents[0], "parts") else contents[0]["parts"]
    image_parts = [p for p in parts if getattr(getattr(p, "inline_data", None), "mime_type", None) == "image/jpeg"
                   or getattr(p, "mime_type", None) == "image/jpeg"]
    assert len(image_parts) >= 3


def test_caption_asset_uses_model_and_temperature_zero(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "x"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    captioner.caption_asset(
        keyframes=[_make_image()], metadata={"scene_type": None, "tags": [], "duration_sec": 1.0},
    )
    _, call_kwargs = client.models.generate_content.call_args
    assert call_kwargs["model"] == "gemini-2.5-flash"
    cfg = call_kwargs["config"]
    assert cfg.temperature == 0.0
