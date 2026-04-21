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


def evaluate_coverage(
    segment_assets,
    threshold: float,
    *,
    judge: "CoverageJudge | None" = None,
    judge_band: float = 0.0,
    text_fn=None,
    captions_fn=None,
):
    """Phase A: threshold filter; Phase B: judge-band consultation.

    When ``judge`` is given, segment scores in ``[threshold - judge_band,
    threshold + judge_band]`` consult the judge. Scores strictly below
    ``threshold - judge_band`` bypass the judge (clearly weak). Scores
    above ``threshold + judge_band`` are always strong.

    ``text_fn(sa) -> str`` and ``captions_fn(sa) -> list[str]`` are required
    when ``judge`` is given.
    """
    weak: list = []
    for sa in segment_assets:
        score = _segment_max_score(sa)
        if judge is None:
            if score < threshold:
                weak.append(sa)
            continue
        low = threshold - judge_band
        high = threshold + judge_band
        if score < low:
            weak.append(sa)
        elif score > high:
            continue
        else:
            verdict = judge.judge(
                segment_text=text_fn(sa),
                captions=captions_fn(sa),
            )
            if verdict == "weak":
                weak.append(sa)
    weak.sort(key=_segment_max_score)
    return weak


import logging
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class RewriterOutput:
    new_text: str
    new_queries: list[str]
    cost_usd: float


# System prompt is embedded directly in the prompt-template file (as a
# prose instruction block). We pass an empty string for system_prompt and
# put the fully-rendered template in user_prompt, matching the pattern used
# by other prompt-file-based rewriters in this codebase (e.g. NarrationRewriter).
_SYSTEM_PROMPT = (
    "Respond with ONE JSON object and nothing else. "
    "Do not wrap it in markdown fences. Do not add commentary."
)


class ScriptAwareRewriter:
    """Wraps an LLM provider with the script-aware rewrite prompt.

    The provider must expose ``.call(system_prompt, user_prompt) -> (dict, cost)``.
    GeminiProvider matches this shape (see src/pipeline/llm_provider.py).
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
        user_prompt = self._prompt_template.format(
            original_segment=original_segment,
            segment_type=segment_type,
            top_k_captions="\n".join(f"- {c}" for c in top_k_captions) or "- (none)",
            style_guidance=style_guidance or "(no guidance)",
            character_hint=character_hint or "(no character)",
        )
        try:
            parsed, cost_usd = self._llm.call(_SYSTEM_PROMPT, user_prompt)
        except Exception:
            logger.warning("script-aware rewriter LLM call failed", exc_info=True)
            return None

        if not isinstance(parsed, dict):
            logger.warning("script-aware rewriter returned non-dict: %r", parsed)
            return None
        new_text = parsed.get("segment_text")
        new_queries = parsed.get("visual_search_queries")
        if not isinstance(new_text, str) or not isinstance(new_queries, list):
            logger.warning(
                "script-aware rewriter returned wrong shape: segment_text=%r queries=%r",
                type(new_text).__name__, type(new_queries).__name__,
            )
            return None
        if not new_text.strip() or not new_queries:
            return None
        return RewriterOutput(
            new_text=new_text.strip(),
            new_queries=[str(q) for q in new_queries],
            cost_usd=float(cost_usd or 0.0),
        )


def _top_k_captions(sa, k: int = 5) -> list[str]:
    captions: list[str] = []
    for asset in (getattr(sa, "assets", None) or [])[:k]:
        cap = getattr(asset, "caption_text", None)
        if cap:
            captions.append(str(cap))
    return captions


def _segment_type_str(segment) -> str:
    st = getattr(segment, "segment_type", None)
    return st.value if hasattr(st, "value") else str(st)


def run_script_aware_loop(
    *,
    processed,
    pre_tts_selection,
    rewriter: "ScriptAwareRewriter | None",
    selector,
    threshold: float,
    max_rewrites: int,
    rewrite_enabled: bool,
    rescore_kwargs: dict,
    judge: "CoverageJudge | None" = None,
    judge_band: float = 0.0,
) -> ScriptAwareRewriteResult:
    """Pre-TTS coverage check + bounded rewrite loop.

    Mutates ``processed.segments[i].segment_text`` and ``.visual_search_queries``
    in place for segments that are rewritten. The ``pre_tts_selection`` is used
    ONLY for coverage decisions and is then discarded — callers must re-run
    ``AssetSelector.select()`` post-TTS for final clip picks.
    ``flagged_segment_ids`` on the result is the caller's signal to set
    ``SegmentAssets.needs_review=True`` on the post-TTS selection.

    ``selector`` must expose ``_select_for_segment(segment, **rescore_kwargs)``.
    """
    if not rewrite_enabled or rewriter is None:
        return ScriptAwareRewriteResult(
            decisions=[], total_rewrites=0, total_cost_usd=0.0,
        )

    if judge is not None:
        weak = evaluate_coverage(
            pre_tts_selection.segment_assets, threshold,
            judge=judge, judge_band=judge_band,
            text_fn=lambda sa: sa.segment.segment_text,
            captions_fn=_top_k_captions,
        )
    else:
        weak = evaluate_coverage(pre_tts_selection.segment_assets, threshold)
    decisions: list[RewriteDecision] = []
    total_rewrites = 0
    total_cost = 0.0
    flagged: set[str] = set()

    segments_by_id = {s.segment_id: s for s in processed.segments}

    for rank, sa in enumerate(weak):
        segment = sa.segment
        seg_id = segment.segment_id
        original_text = segment.segment_text
        original_queries = list(getattr(segment, "visual_search_queries", []) or [])
        original_max = _segment_max_score(sa)
        captions = _top_k_captions(sa)

        if rank >= max_rewrites:
            # Budget exhausted — record as flagged, no rewrite attempted.
            decisions.append(RewriteDecision(
                segment_id=seg_id,
                original_text=original_text,
                rewritten_text=None,
                original_max_score=original_max,
                final_max_score=original_max,
                top_k_captions=captions,
                needs_review=True,
            ))
            flagged.add(seg_id)
            continue

        character_hint = getattr(segment, "character_hint", "") or ""
        style_guidance = rescore_kwargs.get("style_guidance", "") or ""
        out = rewriter.rewrite(
            original_segment=original_text,
            segment_type=_segment_type_str(segment),
            top_k_captions=captions,
            style_guidance=style_guidance,
            character_hint=character_hint,
        )
        if out is None:
            decisions.append(RewriteDecision(
                segment_id=seg_id,
                original_text=original_text,
                rewritten_text=None,
                original_max_score=original_max,
                final_max_score=original_max,
                top_k_captions=captions,
                needs_review=True,
            ))
            flagged.add(seg_id)
            continue

        total_cost += out.cost_usd

        # Drift guard — if the new queries match the old, skip re-retrieval.
        if out.new_queries == original_queries:
            decisions.append(RewriteDecision(
                segment_id=seg_id,
                original_text=original_text,
                rewritten_text=None,
                original_max_score=original_max,
                final_max_score=original_max,
                top_k_captions=captions,
            ))
            continue

        # Apply rewrite and re-retrieve this segment only.
        segments_by_id[seg_id].segment_text = out.new_text
        segments_by_id[seg_id].visual_search_queries = out.new_queries

        try:
            new_sa = selector._select_for_segment(
                segments_by_id[seg_id], **rescore_kwargs,
            )
        except Exception:
            logger.warning(
                "script-aware re-retrieval failed for segment %s; reverting rewrite",
                seg_id,
                exc_info=True,
            )
            # Revert the in-place mutation so downstream sees the original.
            segments_by_id[seg_id].segment_text = original_text
            segments_by_id[seg_id].visual_search_queries = original_queries
            decisions.append(RewriteDecision(
                segment_id=seg_id,
                original_text=original_text,
                rewritten_text=None,
                original_max_score=original_max,
                final_max_score=original_max,
                top_k_captions=captions,
                needs_review=True,
            ))
            flagged.add(seg_id)
            continue

        final_max = _segment_max_score(new_sa)
        total_rewrites += 1

        needs_review = final_max < threshold
        if needs_review:
            flagged.add(seg_id)

        decisions.append(RewriteDecision(
            segment_id=seg_id,
            original_text=original_text,
            rewritten_text=out.new_text,
            original_max_score=original_max,
            final_max_score=final_max,
            top_k_captions=captions,
            needs_review=needs_review,
        ))

    return ScriptAwareRewriteResult(
        decisions=decisions,
        total_rewrites=total_rewrites,
        total_cost_usd=total_cost,
        flagged_segment_ids=flagged,
    )


class CoverageJudge:
    """Calls Gemini Flash to decide strong/weak on a borderline segment.

    Conservative default: any answer that isn't exactly 'strong'
    (after lowercase + strip) is treated as 'weak'.
    """

    def __init__(self, llm_provider, prompt_path: str):
        self._llm = llm_provider
        self._prompt = Path(prompt_path).read_text()

    def judge(self, *, segment_text: str, captions: list[str]) -> str:
        user_prompt = self._prompt.format(
            segment_text=segment_text,
            captions="\n".join(f"- {c}" for c in captions) or "- (none)",
        )
        try:
            parsed, _cost = self._llm.call(
                "Output ONE JSON object with key 'verdict'. No commentary.",
                user_prompt,
            )
        except Exception:
            logger.warning("script-aware judge LLM call failed", exc_info=True)
            return "weak"
        if not isinstance(parsed, dict):
            return "weak"
        verdict = str(parsed.get("verdict", "")).strip().lower()
        return "strong" if verdict == "strong" else "weak"
