"""Narration rewriter — wraps an LLMProvider to rewrite a failing segment."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from src.pipeline.llm_provider import LLMOverloadedError, LLMProvider

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path("prompts/narration_rewriter.md")
_MAX_WORD_RATIO = 1.2   # reject rewrites longer than 120% of original


@dataclass
class RewriteResult:
    rewritten_text: str
    rationale: str


class NarrationRewriter:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self._llm = llm_provider
        self._system_prompt = _PROMPT_PATH.read_text(encoding="utf-8")
        self.total_cost_usd: float = 0.0

    def rewrite(
        self,
        original_text: str,
        failed_visual_queries: list[str],
        available_clips: list[dict],
        brief_goal: str,
        target_duration: float,
    ) -> RewriteResult | None:
        user_payload = json.dumps({
            "original_narration": original_text,
            "failed_queries": failed_visual_queries,
            "available_clips": available_clips,
            "brief_goal": brief_goal,
            "target_duration_sec": target_duration,
        })
        try:
            raw = self._llm.call(
                system_prompt=self._system_prompt,
                user_prompt=user_payload,
            )
        except LLMOverloadedError:
            # Let the caller decide retry policy — don't silently drop on overload.
            raise
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.warning("NarrationRewriter LLM call failed: %s", exc, exc_info=True)
            return None
        try:
            # Real LLMProvider.call returns (dict, cost_usd); tests may pass a raw
            # JSON string via MagicMock. Handle both gracefully.
            if isinstance(raw, tuple):
                data, cost = raw
                self.total_cost_usd += cost
            else:
                data = json.loads(raw)
            rewritten = data["rewritten_text"]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            logger.warning("NarrationRewriter failed: %s", exc, exc_info=True)
            return None

        orig_words = len(original_text.split())
        if orig_words > 0 and len(rewritten.split()) / orig_words > _MAX_WORD_RATIO:
            logger.warning("Rewrite rejected: word count ratio exceeded (orig=%d)", orig_words)
            return None

        return RewriteResult(rewritten_text=rewritten, rationale=data.get("rationale", ""))
