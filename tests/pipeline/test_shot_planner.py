import pytest
from unittest.mock import MagicMock

from src.pipeline.shot_planner import Shot, ShotPlan, ShotPlanner
from src.voiceover.elevenlabs_tts import WordTimestamp


def _ts(word, start, end):
    return WordTimestamp(word=word, start_ms=int(start * 1000), end_ms=int(end * 1000))


def test_shot_dataclass_round_trip():
    s = Shot(
        index=0,
        start_sec=0.0,
        end_sec=1.5,
        narration_excerpt="i used to love shopping",
        visual_queries=["woman frustrated at messy closet", "pile of mismatched clothes"],
    )
    assert s.duration == 1.5


def test_shot_plan_groups_shots_by_segment():
    s0 = Shot(index=0, start_sec=0.0, end_sec=1.0, narration_excerpt="a", visual_queries=["q"])
    s1 = Shot(index=1, start_sec=1.0, end_sec=2.0, narration_excerpt="b", visual_queries=["q"])
    plan = ShotPlan(shots_by_segment={"seg-a": [s0, s1]})
    assert plan.total_shots() == 2
    assert plan.shots_for_segment("seg-a") == [s0, s1]
    assert plan.shots_for_segment("missing") == []


def test_shot_planner_calls_llm_and_parses_shots():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "hello world",
             "visual_queries": ["q1", "q2", "q3"]},
            {"start_sec": 1.0, "end_sec": 2.0, "narration_excerpt": "great app",
             "visual_queries": ["q4", "q5", "q6"]},
        ]},
        0.001,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    words = [_ts("hello", 0.0, 0.4), _ts("world", 0.4, 1.0),
             _ts("great", 1.0, 1.4), _ts("app", 1.4, 2.0)]
    shots = planner.plan_segment(
        segment_text="hello world great app",
        word_timestamps=words,
        target_cut_seconds=1.0,
        segment_duration=2.0,
    )
    assert len(shots) == 2
    assert shots[0].start_sec == 0.0
    assert shots[0].end_sec == 1.0
    assert shots[1].narration_excerpt == "great app"
    assert all(len(s.visual_queries) >= 3 for s in shots)


def test_shot_planner_validates_coverage():
    fake_llm = MagicMock()
    # Returns shots that don't cover [0, segment_duration]
    fake_llm.call.return_value = (
        {"shots": [{"start_sec": 0.0, "end_sec": 0.5, "narration_excerpt": "hi",
                    "visual_queries": ["q"]}]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="coverage"):
        planner.plan_segment(
            segment_text="hi", word_timestamps=[_ts("hi", 0, 2)],
            target_cut_seconds=1.0, segment_duration=2.0,
        )


def test_plan_brief_aggregates_multiple_segments():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "a",
             "visual_queries": ["q1", "q2", "q3"]},
            {"start_sec": 1.0, "end_sec": 2.0, "narration_excerpt": "b",
             "visual_queries": ["q4", "q5", "q6"]},
        ]},
        0.001,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")

    class FakeSeg:
        def __init__(self, text, seg_id):
            self.segment_text = text
            self.segment_id = seg_id

    words = [_ts("a", 0.0, 1.0), _ts("b", 1.0, 2.0)]
    segments_with_timing = [
        (FakeSeg("a b", "seg-0"), words, 2.0),
        (FakeSeg("a b", "seg-1"), words, 2.0),
    ]
    shot_plan = planner.plan_brief(segments_with_timing, target_cut_seconds=1.0)
    assert shot_plan.total_shots() == 4
    assert set(shot_plan.shots_by_segment.keys()) == {"seg-0", "seg-1"}
    assert len(shot_plan.shots_for_segment("seg-0")) == 2


def test_plan_brief_keys_by_segment_id_not_position():
    """plan_brief must key the plan by segment.segment_id, not list position."""
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "hi",
             "visual_queries": ["a", "b", "c"]},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")

    class FakeSeg:
        def __init__(self, seg_id):
            self.segment_text = "hi"
            self.segment_id = seg_id

    words = [_ts("hi", 0.0, 1.0)]
    segments_with_timing = [
        (FakeSeg("uuid-abc-123"), words, 1.0),
    ]
    plan = planner.plan_brief(segments_with_timing, target_cut_seconds=1.0)
    assert "uuid-abc-123" in plan.shots_by_segment
    assert 0 not in plan.shots_by_segment


def test_rejects_zero_segment_duration():
    fake_llm = MagicMock()
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="segment_duration"):
        planner.plan_segment(
            segment_text="hi", word_timestamps=[_ts("hi", 0, 1)],
            target_cut_seconds=1.0, segment_duration=0.0,
        )
    fake_llm.call.assert_not_called()


def test_rejects_non_monotonic_shot_starts():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 1.0, "end_sec": 2.0, "narration_excerpt": "b",
             "visual_queries": ["q"]},
            {"start_sec": 0.0, "end_sec": 1.0, "narration_excerpt": "a",
             "visual_queries": ["q"]},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="monotonic"):
        planner.plan_segment(
            segment_text="a b", word_timestamps=[_ts("a", 0, 1), _ts("b", 1, 2)],
            target_cut_seconds=1.0, segment_duration=2.0,
        )


def test_rejects_negative_shot_duration():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 1.0, "end_sec": 0.5, "narration_excerpt": "x",
             "visual_queries": ["q"]},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="duration"):
        planner.plan_segment(
            segment_text="x", word_timestamps=[_ts("x", 0, 2)],
            target_cut_seconds=1.0, segment_duration=2.0,
        )


def test_rejects_empty_visual_queries():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 2.0, "narration_excerpt": "x",
             "visual_queries": []},
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="visual_queries"):
        planner.plan_segment(
            segment_text="x", word_timestamps=[_ts("x", 0, 2)],
            target_cut_seconds=1.0, segment_duration=2.0,
        )


def test_rejects_missing_json_keys():
    fake_llm = MagicMock()
    fake_llm.call.return_value = (
        {"shots": [
            {"start_sec": 0.0, "end_sec": 2.0, "visual_queries": ["q"]},  # missing narration_excerpt
        ]},
        0.0,
    )
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")
    with pytest.raises(ValueError, match="narration_excerpt"):
        planner.plan_segment(
            segment_text="x", word_timestamps=[_ts("x", 0, 2)],
            target_cut_seconds=1.0, segment_duration=2.0,
        )


def test_plan_brief_parallel_same_result_as_sequential(monkeypatch):
    from src.pipeline.brief_processor import ScriptSegment

    fake_llm = MagicMock()
    planner = ShotPlanner(llm_provider=fake_llm, prompt_path="prompts/shot_planner.md")

    seg1 = ScriptSegment(
        segment_text="hook text", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    seg2 = ScriptSegment(
        segment_text="body text", segment_type="body", target_duration=3.0,
        visual_search_queries=["q"], visual_style_hint="",
    )

    fake_shot_1 = Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="hook", visual_queries=["q1"])
    fake_shot_2 = Shot(index=0, start_sec=0.0, end_sec=3.0, narration_excerpt="body", visual_queries=["q2"])

    monkeypatch.setattr(planner, "plan_segment", lambda **kw: (
        [fake_shot_1] if kw["segment_duration"] == 2.0 else [fake_shot_2]
    ))

    pairs = [(seg1, [], 2.0), (seg2, [], 3.0)]
    result = planner.plan_brief_parallel(pairs, target_cut_seconds=1.5)

    assert isinstance(result, ShotPlan)
    assert seg1.segment_id in result.shots_by_segment
    assert seg2.segment_id in result.shots_by_segment
    assert result.shots_by_segment[seg1.segment_id] == [fake_shot_1]
    assert result.shots_by_segment[seg2.segment_id] == [fake_shot_2]
