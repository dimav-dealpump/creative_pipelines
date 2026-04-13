"""Anthropic vision client with disk-cached JSON responses.

Reuses the lenient JSON parser from src/pipeline/llm_provider.py so responses
that wrap JSON in extra text are still parsed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.pipeline.llm_provider import _parse_json_lenient

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_TOKENS = 2048


@dataclass
class VisionCost:
    input_tokens: int
    output_tokens: int
    usd: float


class VisionClient:
    """Claude vision wrapper with disk cache for reproducible eval runs."""

    # Anthropic Sonnet 4.6 pricing as of 2026-04; update if billing changes.
    INPUT_COST_PER_M = 3.0
    OUTPUT_COST_PER_M = 15.0

    def __init__(
        self,
        anthropic_client,
        cache_dir: Path,
        model: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self._client = anthropic_client
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = model
        self._max_tokens = max_tokens
        self._last_cost: VisionCost | None = None

    @property
    def last_cost(self) -> VisionCost | None:
        return self._last_cost

    def judge(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
    ) -> dict[str, Any]:
        """Send a vision request and parse JSON. Caches by full-request hash."""
        cache_key = self._hash_request(system_prompt, user_text, image_paths)
        cache_file = self._cache_dir / f"{cache_key}.json"

        if cache_file.exists():
            logger.info("vision cache hit: %s", cache_key[:12])
            cached = json.loads(cache_file.read_text())
            self._last_cost = VisionCost(0, 0, 0.0)
            return cached["parsed"]

        content_blocks: list[dict] = [{"type": "text", "text": user_text}]
        for img_path in image_paths:
            img_bytes = Path(img_path).read_bytes()
            content_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(img_bytes).decode("ascii"),
                },
            })

        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": content_blocks}],
        )

        raw_text = message.content[0].text
        parsed = _parse_json_lenient(raw_text)

        usage = getattr(message, "usage", None)
        in_toks = getattr(usage, "input_tokens", 0) if usage else 0
        out_toks = getattr(usage, "output_tokens", 0) if usage else 0
        usd = (
            in_toks / 1_000_000 * self.INPUT_COST_PER_M
            + out_toks / 1_000_000 * self.OUTPUT_COST_PER_M
        )
        self._last_cost = VisionCost(in_toks, out_toks, usd)

        cache_file.write_text(json.dumps({
            "raw": raw_text,
            "parsed": parsed,
            "cost": {"input_tokens": in_toks, "output_tokens": out_toks, "usd": usd},
        }))
        return parsed

    def _hash_request(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
    ) -> str:
        h = hashlib.sha256()
        h.update(self._model.encode())
        h.update(b"\0")
        h.update(system_prompt.encode())
        h.update(b"\0")
        h.update(user_text.encode())
        h.update(b"\0")
        for p in image_paths:
            h.update(Path(p).read_bytes())
            h.update(b"\0")
        return h.hexdigest()
