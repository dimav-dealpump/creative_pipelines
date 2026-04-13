"""Tests for the vision client with disk cache."""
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


def _mock_anthropic_client(response_json: dict) -> MagicMock:
    """Build a mock that mimics anthropic.Anthropic().messages.create return value."""
    client = MagicMock()
    message = MagicMock()
    content_block = MagicMock()
    content_block.text = json.dumps(response_json)
    message.content = [content_block]
    message.usage = MagicMock(input_tokens=100, output_tokens=50)
    client.messages.create.return_value = message
    return client


class TestVisionClient:
    def test_cache_hit_skips_network(self, tmp_cache, fake_image):
        mock = _mock_anthropic_client({"score": 85})
        client = VisionClient(
            anthropic_client=mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )

        result1 = client.judge("sys", "user", [fake_image])
        assert result1 == {"score": 85}
        assert mock.messages.create.call_count == 1

        result2 = client.judge("sys", "user", [fake_image])
        assert result2 == {"score": 85}
        assert mock.messages.create.call_count == 1

    def test_cache_miss_on_different_prompt(self, tmp_cache, fake_image):
        mock = _mock_anthropic_client({"score": 85})
        client = VisionClient(
            anthropic_client=mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )
        client.judge("sys-a", "user", [fake_image])
        client.judge("sys-b", "user", [fake_image])
        assert mock.messages.create.call_count == 2

    def test_parses_json_from_response(self, tmp_cache, fake_image):
        mock = _mock_anthropic_client({"nested": {"value": 42}})
        client = VisionClient(
            anthropic_client=mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )
        result = client.judge("sys", "user", [fake_image])
        assert result == {"nested": {"value": 42}}

    def test_raises_on_invalid_json(self, tmp_cache, fake_image):
        client_mock = _mock_anthropic_client({})
        client_mock.messages.create.return_value.content[0].text = "not json at all"
        client = VisionClient(
            anthropic_client=client_mock,
            cache_dir=tmp_cache,
            model="claude-sonnet-4-6",
        )
        with pytest.raises(ValueError, match="No JSON object"):
            client.judge("sys", "user", [fake_image])
