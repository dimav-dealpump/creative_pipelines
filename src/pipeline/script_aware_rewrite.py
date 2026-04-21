"""Pre-TTS script-aware assembly (Option D).

Coordinator that detects script segments whose best library match scores
below a threshold, rewrites those segments via LLM seeded with the top-K
captions of the near-miss candidates, and re-runs retrieval on the
rewritten text.

See docs/superpowers/specs/2026-04-21-script-aware-assembly-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RewriteDecision:
    """Telemetry for one segment that went through the coverage check."""
    segment_id: str
    original_text: str
    rewritten_text: str | None        # None = no rewrite (met threshold)
    original_max_score: float
    final_max_score: float
    top_k_captions: list[str]          # what the rewriter saw
    judge_verdict: str | None = None   # Phase B: "strong" | "weak" | None
    needs_review: bool = False         # post-rewrite still below threshold


@dataclass
class ScriptAwareRewriteResult:
    """Aggregate telemetry for the pre-TTS rewrite loop."""
    decisions: list[RewriteDecision]
    total_rewrites: int
    total_cost_usd: float
    flagged_segment_ids: set[str] = field(default_factory=set)


def _segment_max_score(sa) -> float:
    """Best content-score among picked clips; 0.0 if none."""
    scores = getattr(sa, "per_asset_content_scores", None) or []
    return max(scores) if scores else 0.0


def evaluate_coverage(segment_assets, threshold: float):
    """Return the subset of segment_assets whose best clip scores below threshold.

    Output is sorted worst-first so downstream rewriters address the
    biggest coverage gaps first. Pure function — no side effects.
    Phase B will add an optional ``judge`` parameter; Phase A ignores it.
    """
    weak = [sa for sa in segment_assets if _segment_max_score(sa) < threshold]
    weak.sort(key=_segment_max_score)
    return weak


import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class RewriterOutput:
    new_text: str
    new_queries: list[str]
    cost_usd: float


_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)


class ScriptAwareRewriter:
    """Wraps an LLM provider with the script-aware rewrite prompt.

    The provider must expose ``.complete(prompt: str) -> Response`` where
    Response has ``.text: str`` and ``.cost_usd: float``. GeminiProvider
    already matches this shape (see src/pipeline/llm_provider.py).
    """

    def __init__(self, llm_provider, prompt_path: str):
        self._llm = llm_provider
        self._prompt_template = Path(prompt_path).read_text()

    def rewrite(
        self,
        *,
        original_segment: str,
        segment_type: str,
        top_k_captions: list[str],
        style_guidance: str,
        character_hint: str,
    ) -> RewriterOutput | None:
        """Call the LLM; return None on parse/shape failure."""
        prompt = self._prompt_template.format(
            original_segment=original_segment,
            segment_type=segment_type,
            top_k_captions="\n".join(f"- {c}" for c in top_k_captions) or "- (none)",
            style_guidance=style_guidance or "(no guidance)",
            character_hint=character_hint or "(no character)",
        )
        try:
            resp = self._llm.complete(prompt)
        except Exception:
            logger.warning("script-aware rewriter LLM call failed", exc_info=True)
            return None

        raw = (resp.text or "").strip()
        raw = _FENCE_RE.sub("", raw).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("script-aware rewriter returned non-JSON: %r", raw[:200])
            return None
        if not isinstance(parsed, dict):
            return None
        new_text = parsed.get("segment_text")
        new_queries = parsed.get("visual_search_queries")
        if not isinstance(new_text, str) or not isinstance(new_queries, list):
            return None
        if not new_text.strip() or not new_queries:
            return None
        return RewriterOutput(
            new_text=new_text.strip(),
            new_queries=[str(q) for q in new_queries],
            cost_usd=float(getattr(resp, "cost_usd", 0.0) or 0.0),
        )
