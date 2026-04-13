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
    plan = ShotPlan(shots_by_segment={0: [s0, s1]})
    assert plan.total_shots() == 2
    assert plan.shots_for_segment(0) == [s0, s1]
    assert plan.shots_for_segment(99) == []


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

    # Build two fake segments as simple objects with segment_text attribute
    class FakeSeg:
        def __init__(self, text):
            self.segment_text = text

    words = [_ts("a", 0.0, 1.0), _ts("b", 1.0, 2.0)]
    segments_with_timing = [
        (FakeSeg("a b"), words, 2.0),
        (FakeSeg("a b"), words, 2.0),
    ]
    shot_plan = planner.plan_brief(segments_with_timing, target_cut_seconds=1.0)
    assert shot_plan.total_shots() == 4
