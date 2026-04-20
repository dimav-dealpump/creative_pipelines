"""LLM-driven captioning of video assets for dense-caption hybrid retrieval.

Runs once per asset at ingest (or via `assets backfill-captions` for the
historical library). Produces a 1–2 sentence natural-language caption
describing subject + action + mood. The caption is then embedded with the
SigLIP 2 text tower and stored alongside the existing content_embedding.

See docs/adr/013-caption-hybrid-retrieval.md.
"""
from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from src.pipeline.gemini_retry import call_with_retry

logger = logging.getLogger(__name__)

# Gemini 2.5 Flash published pricing (USD per 1M tokens).
_INPUT_COST_PER_M = 0.30
_OUTPUT_COST_PER_M = 2.50


class AssetCaptioner:
    """Generate a 1–2 sentence caption from 3 asset keyframes via Gemini 2.5 Flash."""

    def __init__(
        self,
        genai_client: Any,
        prompt_path: str = "prompts/asset_captioner.md",
        model: str = "gemini-2.5-flash",
    ) -> None:
        self._client = genai_client
        self._system_prompt = Path(prompt_path).read_text(encoding="utf-8")
        self._model = model
        self.total_cost_usd = 0.0
        self._cost_lock = threading.Lock()

    def caption_asset(
        self,
        keyframes: list[Image.Image],
        metadata: dict[str, Any],
    ) -> str:
        """Generate and return a caption string.

        Args:
            keyframes: 1..N PIL Images; callers typically pass 3 (start/mid/end).
            metadata: dict with scene_type, tags, duration_sec (other keys ignored).

        Returns:
            Caption string.

        Raises:
            json.JSONDecodeError: response was not valid JSON or missed "caption" key.
            Any exception raised by call_with_retry after retries exhausted.
        """
        if not keyframes:
            raise ValueError("caption_asset: keyframes must not be empty")

        from google.genai import types as gtypes

        meta_text = json.dumps({
            "scene_type": metadata.get("scene_type"),
            "tags": metadata.get("tags") or [],
            "duration_sec": metadata.get("duration_sec"),
        })
        parts = [gtypes.Part.from_text(text=meta_text)]

        for img in keyframes:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            parts.append(gtypes.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

        def _do_call():
            return self._client.models.generate_content(
                model=self._model,
                contents=[gtypes.Content(role="user", parts=parts)],
                config=gtypes.GenerateContentConfig(
                    system_instruction=self._system_prompt,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )

        resp = call_with_retry(_do_call, label="asset_captioner")

        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            in_toks = getattr(usage, "prompt_token_count", 0) or 0
            out_toks = getattr(usage, "candidates_token_count", 0) or 0
            cost = (in_toks * _INPUT_COST_PER_M + out_toks * _OUTPUT_COST_PER_M) / 1_000_000
            with self._cost_lock:
                self.total_cost_usd += cost

        data = json.loads(resp.text)
        caption = data.get("caption") if isinstance(data, dict) else None
        if not isinstance(caption, str) or not caption.strip():
            raise json.JSONDecodeError(
                "response missing 'caption' string field", resp.text or "", 0,
            )
        return caption.strip()
