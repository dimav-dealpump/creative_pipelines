"""Gemini vision client with disk-cached JSON responses.

Reuses the lenient JSON parser from src/pipeline/llm_provider.py so responses
that wrap JSON in extra text are still parsed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.pipeline.llm_provider import _parse_json_lenient

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3-flash-preview"


@dataclass
class VisionCost:
    input_tokens: int
    output_tokens: int
    usd: float


class VisionClient:
    """Gemini vision wrapper with disk cache for reproducible eval runs.

    Constructor takes an injected `genai_client` so tests can mock it.
    In production, build with `google.genai.Client(api_key=...)`.
    """

    # Gemini 2.5 Flash pricing as of 2026-04; update if billing changes.
    INPUT_COST_PER_M = 0.30
    OUTPUT_COST_PER_M = 2.50

    def __init__(
        self,
        genai_client,
        cache_dir: Path,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self._client = genai_client
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = model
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

        # Lazy import so tests using a mocked client don't require the SDK path.
        from google.genai import types

        contents: list = []
        for img_path in image_paths:
            img_bytes = Path(img_path).read_bytes()
            contents.append(
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
            )
        contents.append(user_text)

        response = None
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config={
                        "system_instruction": system_prompt,
                        "response_mime_type": "application/json",
                    },
                )
                break
            except Exception as e:
                msg = str(e)
                if "503" in msg or "UNAVAILABLE" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    delay = 2 ** attempt
                    logger.warning("vision %s, retrying in %ds", msg[:80], delay)
                    last_err = e
                    time.sleep(delay)
                    continue
                raise
        if response is None:
            raise RuntimeError(f"vision request failed after retries: {last_err}")

        raw_text = response.text
        parsed = _parse_json_lenient(raw_text)

        usage = getattr(response, "usage_metadata", None)
        in_toks = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        out_toks = (getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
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
