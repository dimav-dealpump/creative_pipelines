"""NarrationRewriter unit tests — LLM is mocked throughout."""
from __future__ import annotations
import json
from unittest.mock import MagicMock, patch
import pytest
from src.pipeline.narration_rewriter import NarrationRewriter, RewriteResult


ORIGINAL = "Show how the serum absorbs in seconds"
AVAILABLE = [{"caption": "close-up of dropper on skin", "content_score": 0.82}]
BRIEF_GOAL = "Premium skincare. Clean, aspirational tone."


def _make_rewriter(llm_response: str) -> NarrationRewriter:
    provider = MagicMock()
    provider.call.return_value = llm_response
    with patch("src.pipeline.narration_rewriter.Path") as mock_path:
        mock_path.return_value.read_text.return_value = "SYSTEM_PROMPT"
        rw = NarrationRewriter(llm_provider=provider)
    return rw


def _make_rewriter_tuple(data: dict, cost: float = 0.0042) -> NarrationRewriter:
    """Production-shape mock: LLMProvider.call returns (dict, cost_usd)."""
    provider = MagicMock()
    provider.call.return_value = (data, cost)
    with patch("src.pipeline.narration_rewriter.Path") as mock_path:
        mock_path.return_value.read_text.return_value = "SYSTEM_PROMPT"
        rw = NarrationRewriter(llm_provider=provider)
    return rw


class TestNarrationRewriter:
    def test_tuple_return_path_production_shape(self):
        """Regression: real LLMProvider.call returns (dict, cost); rewrite parses it."""
        payload = {"rewritten_text": "Watch it sink in fast", "rationale": "shorter"}
        rw = _make_rewriter_tuple(payload, cost=0.0042)
        result = rw.rewrite(ORIGINAL, ["abstract glow"], AVAILABLE, BRIEF_GOAL, 3.0)
        assert isinstance(result, RewriteResult)
        assert result.rewritten_text == "Watch it sink in fast"
        assert rw.total_cost_usd == pytest.approx(0.0042)

    def test_well_formed_response_parsed(self):
        payload = {"rewritten_text": "Watch the serum sink into skin", "rationale": "x"}
        rw = _make_rewriter(json.dumps(payload))
        result = rw.rewrite(ORIGINAL, ["abstract glow"], AVAILABLE, BRIEF_GOAL, 3.0)
        assert isinstance(result, RewriteResult)
        assert result.rewritten_text == "Watch the serum sink into skin"

    def test_malformed_json_returns_none(self):
        rw = _make_rewriter("not json at all")
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None

    def test_missing_key_returns_none(self):
        rw = _make_rewriter(json.dumps({"rationale": "only this"}))
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None

    def test_word_count_too_long_returns_none(self):
        long_text = "A " * 12  # 12 words > 7 * 1.2
        payload = {"rewritten_text": long_text.strip(), "rationale": "y"}
        rw = _make_rewriter(json.dumps(payload))
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None

    def test_overloaded_error_propagates(self):
        """LLMOverloadedError must propagate so the caller can retry."""
        from src.pipeline.llm_provider import LLMOverloadedError
        provider = MagicMock()
        provider.call.side_effect = LLMOverloadedError("503 overloaded")
        with patch("src.pipeline.narration_rewriter.Path") as mock_path:
            mock_path.return_value.read_text.return_value = "SYSTEM_PROMPT"
            rw = NarrationRewriter(llm_provider=provider)
        with pytest.raises(LLMOverloadedError):
            rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)

    def test_llm_exception_returns_none(self):
        provider = MagicMock()
        provider.call.side_effect = RuntimeError("API down")
        with patch("src.pipeline.narration_rewriter.Path") as mock_path:
            mock_path.return_value.read_text.return_value = "SYSTEM_PROMPT"
            rw = NarrationRewriter(llm_provider=provider)
        result = rw.rewrite(ORIGINAL, [], AVAILABLE, BRIEF_GOAL, 3.0)
        assert result is None
