"""Anthropic SDK adapter implementing LLMClient.

Prompt caching (ephemeral) is enabled on the system block. Since the system
prompt is constant per palette, every call after the first hits the cache.

Real API is used only when explicitly invoked. Unit tests mock anthropic.Anthropic.
"""
from __future__ import annotations

import anthropic


def _default_api_key() -> str:
    """Lazy-load settings to avoid module-level import of src.config at test time."""
    from src.config import settings  # noqa: PLC0415
    return settings.anthropic_api_key


class AnthropicClient:
    """LLMClient backed by claude-opus-4-7 with prompt caching."""

    DEFAULT_MODEL = "claude-opus-4-7"
    DEFAULT_MAX_TOKENS = 4096

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else _default_api_key()
        self.model = model or self.DEFAULT_MODEL
        self.max_tokens = max_tokens or self.DEFAULT_MAX_TOKENS
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY not configured. Set anthropic_api_key in .env"
                )
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def complete(self, *, system: str, user: str) -> str:
        """Call Claude with cached system prompt + user message. Return raw text."""
        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0.0,
            system=[
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ],
            messages=[{"role": "user", "content": user}],
        )
        if not response.content:
            raise RuntimeError("Anthropic returned empty content (possibly content filtered)")
        block = response.content[0]
        # Use getattr to keep the protocol loose if SDK adds new block types
        text = getattr(block, "text", None)
        if not isinstance(text, str):
            raise RuntimeError(
                f"Anthropic response first block has no .text (type={type(block).__name__})"
            )
        return text
