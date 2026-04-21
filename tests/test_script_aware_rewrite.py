import pytest
from dataclasses import dataclass

from src.pipeline.script_aware_rewrite import RewriteDecision, ScriptAwareRewriteResult, evaluate_coverage


@dataclass
class _FakeSegment:
    segment_id: str


@dataclass
class _FakeSA:
    """Minimal stand-in for SegmentAssets used only in evaluate_coverage tests."""
    segment: _FakeSegment
    per_asset_content_scores: list[float]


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


def test_evaluate_coverage_flags_below_threshold():
    sa_weak = _FakeSA(_FakeSegment("weak-id"), [0.40, 0.35, 0.30])
    sa_strong = _FakeSA(_FakeSegment("strong-id"), [0.80, 0.70])
    result = evaluate_coverage([sa_weak, sa_strong], threshold=0.55)
    assert [w.segment.segment_id for w in result] == ["weak-id"]


def test_evaluate_coverage_strong_segments_pass():
    sa = _FakeSA(_FakeSegment("strong-id"), [0.90, 0.80])
    assert evaluate_coverage([sa], threshold=0.55) == []


def test_evaluate_coverage_empty_scores_treated_as_zero():
    sa = _FakeSA(_FakeSegment("empty-id"), [])
    result = evaluate_coverage([sa], threshold=0.55)
    assert len(result) == 1
    assert result[0].segment.segment_id == "empty-id"


def test_evaluate_coverage_sorts_weakest_first():
    sa_a = _FakeSA(_FakeSegment("a"), [0.40])
    sa_b = _FakeSA(_FakeSegment("b"), [0.30])
    sa_c = _FakeSA(_FakeSegment("c"), [0.50])
    result = evaluate_coverage([sa_a, sa_b, sa_c], threshold=0.55)
    assert [w.segment.segment_id for w in result] == ["b", "a", "c"]


def test_evaluate_coverage_at_threshold_passes():
    sa = _FakeSA(_FakeSegment("edge"), [0.55])
    assert evaluate_coverage([sa], threshold=0.55) == []


from pathlib import Path


def test_script_aware_prompt_file_exists():
    assert Path("prompts/script_aware_rewrite.md").is_file()


def test_script_aware_prompt_has_required_placeholders():
    content = Path("prompts/script_aware_rewrite.md").read_text()
    for placeholder in (
        "{original_segment}",
        "{segment_type}",
        "{top_k_captions}",
        "{style_guidance}",
        "{character_hint}",
    ):
        assert placeholder in content, f"missing placeholder {placeholder}"


def test_script_aware_prompt_demands_query_drift():
    content = Path("prompts/script_aware_rewrite.md").read_text().lower()
    assert "visual_search_queries" in content
    assert "must differ" in content or "cannot be identical" in content or "new queries" in content
