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


from unittest.mock import MagicMock

from src.pipeline.script_aware_rewrite import ScriptAwareRewriter


def _make_llm(parsed_response, cost: float = 0.001, raise_exc=None):
    """Stub GeminiProvider. call(system, user) → (parsed_dict, cost)."""
    llm = MagicMock()
    if raise_exc is not None:
        llm.call.side_effect = raise_exc
    else:
        llm.call.return_value = (parsed_response, cost)
    return llm


def test_rewriter_returns_parsed_json():
    llm = _make_llm({"segment_text": "new text", "visual_search_queries": ["a", "b"]})
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig",
        segment_type="body",
        top_k_captions=["cap1", "cap2"],
        style_guidance="hype",
        character_hint="",
    )
    assert out.new_text == "new text"
    assert out.new_queries == ["a", "b"]
    assert out.cost_usd > 0


def test_rewriter_returns_none_on_llm_exception():
    llm = _make_llm(None, raise_exc=RuntimeError("LLM down"))
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig", segment_type="body",
        top_k_captions=[], style_guidance="", character_hint="",
    )
    assert out is None


def test_rewriter_rejects_non_dict():
    llm = _make_llm("not a dict")  # GeminiProvider would never return this, but defensively
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig", segment_type="body",
        top_k_captions=[], style_guidance="", character_hint="",
    )
    assert out is None


def test_rewriter_rejects_missing_keys():
    llm = _make_llm({"segment_text": "only text"})
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig", segment_type="body",
        top_k_captions=[], style_guidance="", character_hint="",
    )
    assert out is None


def test_rewriter_rejects_empty_queries():
    llm = _make_llm({"segment_text": "t", "visual_search_queries": []})
    rw = ScriptAwareRewriter(llm_provider=llm, prompt_path="prompts/script_aware_rewrite.md")
    out = rw.rewrite(
        original_segment="orig", segment_type="body",
        top_k_captions=[], style_guidance="", character_hint="",
    )
    assert out is None


from unittest.mock import MagicMock

from src.pipeline.script_aware_rewrite import run_script_aware_loop


def _make_sa(segment_id: str, text: str, scores: list[float], captions: list[str]):
    """Fake SegmentAssets for the coordinator tests."""
    sa = MagicMock()
    sa.segment = MagicMock()
    sa.segment.segment_id = segment_id
    sa.segment.segment_text = text
    sa.segment.segment_type = MagicMock(value="body")
    sa.segment.visual_search_queries = ["orig-q-1", "orig-q-2"]
    sa.per_asset_content_scores = list(scores)
    sa.assets = [MagicMock(caption_text=c) for c in captions]
    return sa


def _make_rewriter(responses):
    """Stub whose .rewrite returns items from ``responses`` in order."""
    rw = MagicMock()
    rw.rewrite.side_effect = responses
    return rw


def _make_selector(reselect_fn):
    """Stub selector whose _select_for_segment delegates to reselect_fn(segment)."""
    sel = MagicMock()
    sel._select_for_segment.side_effect = lambda segment, **kw: reselect_fn(segment)
    return sel


def test_loop_disabled_is_noop():
    sa = _make_sa("s1", "orig", [0.30], ["cap"])
    selection = MagicMock(segment_assets=[sa])
    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment]),
        pre_tts_selection=selection,
        rewriter=MagicMock(),
        selector=MagicMock(),
        threshold=0.55,
        max_rewrites=5,
        rewrite_enabled=False,
        rescore_kwargs={},
    )
    assert result.total_rewrites == 0
    assert result.decisions == []


def test_loop_happy_path_rewrites_weak_segment():
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa = _make_sa("s1", "orig text", [0.30], ["beach scene", "desk shot"])
    processed = MagicMock(segments=[sa.segment])
    selection = MagicMock(segment_assets=[sa])

    rw = _make_rewriter([
        RewriterOutput(new_text="new text", new_queries=["new-q-1"], cost_usd=0.001)
    ])

    def _reselect(segment):
        new_sa = _make_sa(segment.segment_id, segment.segment_text, [0.72], [])
        return new_sa
    selector = _make_selector(_reselect)

    result = run_script_aware_loop(
        processed=processed,
        pre_tts_selection=selection,
        rewriter=rw,
        selector=selector,
        threshold=0.55,
        max_rewrites=5,
        rewrite_enabled=True,
        rescore_kwargs={},
    )
    assert result.total_rewrites == 1
    assert sa.segment.segment_text == "new text"
    assert sa.segment.visual_search_queries == ["new-q-1"]
    assert result.flagged_segment_ids == set()
    assert result.decisions[0].original_max_score == 0.30
    assert result.decisions[0].final_max_score == 0.72


def test_loop_flags_segment_when_rewrite_did_not_help():
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa = _make_sa("s1", "orig", [0.30], ["cap"])
    processed = MagicMock(segments=[sa.segment])
    selection = MagicMock(segment_assets=[sa])
    rw = _make_rewriter([
        RewriterOutput(new_text="new", new_queries=["new-q"], cost_usd=0.001)
    ])
    def _reselect(segment):
        return _make_sa(segment.segment_id, segment.segment_text, [0.35], [])
    selector = _make_selector(_reselect)

    result = run_script_aware_loop(
        processed=processed, pre_tts_selection=selection,
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
    )
    assert result.flagged_segment_ids == {"s1"}
    assert result.decisions[0].needs_review is True


def test_loop_skips_rewriter_drift():
    """If rewriter returns identical queries, treat as no-op."""
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa = _make_sa("s1", "orig", [0.30], ["cap"])
    # Identical to sa.segment.visual_search_queries
    rw = _make_rewriter([
        RewriterOutput(new_text="n", new_queries=["orig-q-1", "orig-q-2"], cost_usd=0.001)
    ])
    selector = _make_selector(lambda s: _make_sa(s.segment_id, s.segment_text, [0.30], []))

    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment]),
        pre_tts_selection=MagicMock(segment_assets=[sa]),
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
    )
    assert result.total_rewrites == 0
    # No re-retrieval happened
    selector._select_for_segment.assert_not_called()
    assert result.decisions[0].rewritten_text is None


def test_loop_respects_budget():
    """6 weak segments, budget 5: exactly 5 rewrites, 1 untouched."""
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sas = [_make_sa(f"s{i}", f"o{i}", [0.30], ["c"]) for i in range(6)]
    rw = _make_rewriter([
        RewriterOutput(new_text=f"new-{i}", new_queries=[f"q-{i}"], cost_usd=0.001)
        for i in range(5)
    ])
    selector = _make_selector(
        lambda s: _make_sa(s.segment_id, s.segment_text, [0.70], [])
    )

    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment for sa in sas]),
        pre_tts_selection=MagicMock(segment_assets=sas),
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
    )
    assert result.total_rewrites == 5
    # The 6th weak segment was above budget: not rewritten but flagged
    untouched = [d for d in result.decisions if d.rewritten_text is None]
    assert len(untouched) == 1
    assert untouched[0].needs_review is True


def test_loop_handles_selector_exception_gracefully():
    """If _select_for_segment raises, revert text/queries, flag needs_review, continue loop."""
    from src.pipeline.script_aware_rewrite import RewriterOutput
    sa1 = _make_sa("s1", "orig1", [0.30], ["cap1"])
    sa2 = _make_sa("s2", "orig2", [0.30], ["cap2"])
    processed = MagicMock(segments=[sa1.segment, sa2.segment])
    selection = MagicMock(segment_assets=[sa1, sa2])

    rw = _make_rewriter([
        RewriterOutput(new_text="new1", new_queries=["new-q-1"], cost_usd=0.001),
        RewriterOutput(new_text="new2", new_queries=["new-q-2"], cost_usd=0.001),
    ])

    # First segment's reselect raises; second succeeds.
    call_count = {"n": 0}
    def _reselect(segment):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("database unreachable")
        return _make_sa(segment.segment_id, segment.segment_text, [0.80], [])
    selector = _make_selector(_reselect)

    result = run_script_aware_loop(
        processed=processed, pre_tts_selection=selection,
        rewriter=rw, selector=selector,
        threshold=0.55, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
    )

    # Loop survived the exception; second segment was rewritten.
    assert result.total_rewrites == 1
    # First segment reverted to originals.
    assert sa1.segment.segment_text == "orig1"
    assert sa1.segment.visual_search_queries == ["orig-q-1", "orig-q-2"]
    # First segment flagged.
    assert "s1" in result.flagged_segment_ids
    # Both decisions present; first has rewritten_text=None.
    by_id = {d.segment_id: d for d in result.decisions}
    assert by_id["s1"].rewritten_text is None
    assert by_id["s1"].needs_review is True
    assert by_id["s2"].rewritten_text == "new2"
    # Cost still accounted for BOTH LLM calls.
    assert result.total_cost_usd == pytest.approx(0.002)


from src.pipeline.script_aware_rewrite import CoverageJudge


def test_coverage_judge_parses_strong():
    llm = _make_llm({"verdict": "strong"})
    judge = CoverageJudge(llm_provider=llm, prompt_path="prompts/script_aware_judge.md")
    assert judge.judge(segment_text="run on beach", captions=["beach runner"]) == "strong"


def test_coverage_judge_parses_weak():
    llm = _make_llm({"verdict": "weak"})
    judge = CoverageJudge(llm_provider=llm, prompt_path="prompts/script_aware_judge.md")
    assert judge.judge(segment_text="x", captions=[]) == "weak"


def test_coverage_judge_unexpected_output_defaults_weak():
    """Conservative default — if the judge answers anything odd, assume weak
    so we bias toward rewriting rather than silently skipping."""
    llm = _make_llm({"verdict": "maybe"})
    judge = CoverageJudge(llm_provider=llm, prompt_path="prompts/script_aware_judge.md")
    assert judge.judge(segment_text="x", captions=[]) == "weak"


def test_coverage_judge_llm_exception_defaults_weak():
    llm = _make_llm(None, raise_exc=RuntimeError("boom"))
    judge = CoverageJudge(llm_provider=llm, prompt_path="prompts/script_aware_judge.md")
    assert judge.judge(segment_text="x", captions=["c"]) == "weak"


def test_evaluate_coverage_with_judge_borderline_consults_judge():
    # Threshold 0.18, band 0.04 → borderline window [0.14, 0.22]
    sa = _FakeSA(_FakeSegment("edge"), [0.16])  # inside borderline
    judge = MagicMock()
    judge.judge = MagicMock(return_value="weak")
    result = evaluate_coverage(
        [sa], threshold=0.18, judge=judge, judge_band=0.04,
        text_fn=lambda sa_: "text", captions_fn=lambda sa_: ["cap-a"],
    )
    assert [w.segment.segment_id for w in result] == ["edge"]
    judge.judge.assert_called_once()


def test_evaluate_coverage_with_judge_strong_borderline_skipped():
    sa = _FakeSA(_FakeSegment("edge"), [0.16])  # inside borderline
    judge = MagicMock()
    judge.judge = MagicMock(return_value="strong")
    result = evaluate_coverage(
        [sa], threshold=0.18, judge=judge, judge_band=0.04,
        text_fn=lambda sa_: "text", captions_fn=lambda sa_: ["c"],
    )
    assert result == []


def test_evaluate_coverage_with_judge_strong_weak_bypasses_judge():
    """Scores well below threshold-band don't consult the judge."""
    sa = _FakeSA(_FakeSegment("clearly-weak"), [0.10])  # below 0.18-0.04=0.14
    judge = MagicMock()
    result = evaluate_coverage(
        [sa], threshold=0.18, judge=judge, judge_band=0.04,
        text_fn=lambda sa_: "text", captions_fn=lambda sa_: ["c"],
    )
    assert len(result) == 1
    judge.judge.assert_not_called()


def test_loop_passes_judge_when_enabled():
    """When judge is provided, evaluate_coverage uses judge-band for borderline segments."""
    from src.pipeline.script_aware_rewrite import RewriterOutput
    # Score 0.20 is inside [threshold=0.18 - band=0.04, 0.18 + 0.04] = [0.14, 0.22]
    sa = _make_sa("s1", "orig", [0.20], ["cap"])
    judge = MagicMock()
    judge.judge = MagicMock(return_value="weak")
    rw = _make_rewriter([
        RewriterOutput(new_text="new", new_queries=["new-q"], cost_usd=0.001),
    ])
    selector = _make_selector(
        lambda s: _make_sa(s.segment_id, s.segment_text, [0.80], [])
    )

    result = run_script_aware_loop(
        processed=MagicMock(segments=[sa.segment]),
        pre_tts_selection=MagicMock(segment_assets=[sa]),
        rewriter=rw, selector=selector,
        threshold=0.18, max_rewrites=5,
        rewrite_enabled=True, rescore_kwargs={},
        judge=judge, judge_band=0.04,
    )
    judge.judge.assert_called_once()
    assert result.total_rewrites == 1
