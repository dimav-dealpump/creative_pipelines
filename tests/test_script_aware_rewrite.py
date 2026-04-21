import pytest
from src.pipeline.script_aware_rewrite import RewriteDecision, ScriptAwareRewriteResult


def test_rewrite_decision_defaults():
    d = RewriteDecision(
        segment_id="seg-1",
        original_text="original",
        rewritten_text=None,
        original_max_score=0.40,
        final_max_score=0.40,
        top_k_captions=["a"],
    )
    assert d.judge_verdict is None
    assert d.needs_review is False


def test_rewrite_decision_with_rewrite():
    d = RewriteDecision(
        segment_id="seg-2",
        original_text="orig",
        rewritten_text="new",
        original_max_score=0.40,
        final_max_score=0.70,
        top_k_captions=["caption"],
        judge_verdict="weak",
        needs_review=False,
    )
    assert d.judge_verdict == "weak"


def test_script_aware_result_aggregates():
    r = ScriptAwareRewriteResult(
        decisions=[],
        total_rewrites=0,
        total_cost_usd=0.0,
        flagged_segment_ids=set(),
    )
    assert r.total_rewrites == 0
    assert r.flagged_segment_ids == set()
