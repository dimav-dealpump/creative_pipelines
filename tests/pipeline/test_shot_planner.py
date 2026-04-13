from src.pipeline.shot_planner import Shot, ShotPlan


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
