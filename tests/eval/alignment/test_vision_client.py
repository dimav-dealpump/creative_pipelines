"""Tests for the Gemini vision client with disk cache."""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from eval.alignment.vision_client import VisionClient


@pytest.fixture
def tmp_cache(tmp_path) -> Path:
    d = tmp_path / "cache"
    d.mkdir()
    return d


@pytest.fixture
def fake_image(tmp_path) -> Path:
    p = tmp_path / "frame.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-bytes")
    return p


def _mock_genai_client(response_json: dict) -> MagicMock:
    """Mimic google.genai.Client.models.generate_content return value."""
    client = MagicMock()
    response = MagicMock()
    response.text = json.dumps(response_json)
    response.usage_metadata = MagicMock(
        prompt_token_count=100, candidates_token_count=50,
    )
    client.models.generate_content.return_value = response
    return client


class TestVisionClient:
    def test_cache_hit_skips_network(self, tmp_cache, fake_image):
        mock = _mock_genai_client({"score": 85})
        client = VisionClient(
            genai_client=mock,
            cache_dir=tmp_cache,
            model="gemini-2.5-flash",
        )

        result1 = client.judge("sys", "user", [fake_image])
        assert result1 == {"score": 85}
        assert mock.models.generate_content.call_count == 1

        result2 = client.judge("sys", "user", [fake_image])
        assert result2 == {"score": 85}
        assert mock.models.generate_content.call_count == 1

    def test_cache_miss_on_different_prompt(self, tmp_cache, fake_image):
        mock = _mock_genai_client({"score": 85})
        client = VisionClient(
            genai_client=mock,
            cache_dir=tmp_cache,
            model="gemini-2.5-flash",
        )
        client.judge("sys-a", "user", [fake_image])
        client.judge("sys-b", "user", [fake_image])
        assert mock.models.generate_content.call_count == 2

    def test_parses_json_from_response(self, tmp_cache, fake_image):
        mock = _mock_genai_client({"nested": {"value": 42}})
        client = VisionClient(
            genai_client=mock,
            cache_dir=tmp_cache,
            model="gemini-2.5-flash",
        )
        result = client.judge("sys", "user", [fake_image])
        assert result == {"nested": {"value": 42}}

    def test_raises_on_invalid_json(self, tmp_cache, fake_image):
        mock = _mock_genai_client({})
        mock.models.generate_content.return_value.text = "not json at all"
        client = VisionClient(
            genai_client=mock,
            cache_dir=tmp_cache,
            model="gemini-2.5-flash",
        )
        with pytest.raises(ValueError, match="No JSON object"):
            client.judge("sys", "user", [fake_image])

    def test_cost_tracked(self, tmp_cache, fake_image):
        mock = _mock_genai_client({"ok": True})
        client = VisionClient(
            genai_client=mock,
            cache_dir=tmp_cache,
            model="gemini-2.5-flash",
        )
        client.judge("sys", "user", [fake_image])
        assert client.last_cost is not None
        assert client.last_cost.input_tokens == 100
        assert client.last_cost.output_tokens == 50
        assert client.last_cost.usd > 0
