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
