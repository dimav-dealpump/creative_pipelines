from src.pipeline.brief_processor import ScriptSegment


def test_segment_id_unique_across_segments():
    s1 = ScriptSegment(
        segment_text="hello",
        segment_type="hook",
        target_duration=2.0,
        visual_search_queries=["q1"],
        visual_style_hint="bright",
    )
    s2 = ScriptSegment(
        segment_text="hello",
        segment_type="hook",
        target_duration=2.0,
        visual_search_queries=["q1"],
        visual_style_hint="bright",
    )
    assert s1.segment_id != s2.segment_id
    assert isinstance(s1.segment_id, str)
    assert len(s1.segment_id) == 36  # UUID4 canonical form


def test_segment_id_preserved_when_passed_explicitly():
    s = ScriptSegment(
        segment_text="hi",
        segment_type="hook",
        target_duration=1.0,
        visual_search_queries=["q"],
        visual_style_hint="",
        segment_id="fixed-id-123",
    )
    assert s.segment_id == "fixed-id-123"
