"""Tests for VisionJudge — mocked Gemini client, no real network calls."""
from unittest.mock import MagicMock
from pathlib import Path

import pytest

from src.pipeline.vision_judge import VisionJudge, JudgeCandidate, JudgeVerdict


def _mk_response(text):
    resp = MagicMock()
    resp.text = text
    resp.usage_metadata = MagicMock(prompt_token_count=100, candidates_token_count=20)
    return resp


def test_vision_judge_ranks_candidates(tmp_path):
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")  # minimal valid JPEG header
    fake = MagicMock()
    fake.models.generate_content.return_value = _mk_response(
        '{"verdicts": [{"asset_id": "a", "score": 87, "reason": "matches"}, '
        '{"asset_id": "b", "score": 42, "reason": "off-topic"}]}'
    )
    judge = VisionJudge(genai_client=fake, model="gemini-3-flash-preview")
    cands = [
        JudgeCandidate(asset_id="a", keyframe_paths=[img]),
        JudgeCandidate(asset_id="b", keyframe_paths=[img]),
    ]
    verdicts = judge.rank(
        narration_excerpt="woman scrolling phone",
        visual_queries=["woman holding phone", "hand scrolling app"],
        candidates=cands,
    )
    assert len(verdicts) == 2
    assert verdicts[0].asset_id == "a"
    assert verdicts[0].score == 87
    assert verdicts[1].asset_id == "b"
    assert verdicts[1].score == 42


def test_vision_judge_raises_on_bad_json():
    fake = MagicMock()
    fake.models.generate_content.return_value = _mk_response("not json")
    judge = VisionJudge(genai_client=fake)
    with pytest.raises(Exception):
        judge.rank("x", ["q"], [JudgeCandidate(asset_id="a", keyframe_paths=[])])


def test_vision_judge_empty_candidates_returns_empty():
    fake = MagicMock()
    judge = VisionJudge(genai_client=fake)
    result = judge.rank("narration", ["query"], candidates=[])
    assert result == []
    # No API call should be made for empty candidate list
    fake.models.generate_content.assert_not_called()


def test_vision_judge_tracks_cost(tmp_path):
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")
    fake = MagicMock()
    fake.models.generate_content.return_value = _mk_response(
        '{"verdicts": [{"asset_id": "x", "score": 75, "reason": "good"}]}'
    )
    judge = VisionJudge(genai_client=fake)
    judge.rank(
        narration_excerpt="test",
        visual_queries=["test"],
        candidates=[JudgeCandidate(asset_id="x", keyframe_paths=[img])],
    )
    # 100 input tokens at $0.30/M + 20 output tokens at $2.50/M
    expected_usd = (100 * 0.30 + 20 * 2.50) / 1_000_000
    assert abs(judge.total_cost_usd - expected_usd) < 1e-9


def test_vision_judge_sorts_highest_first(tmp_path):
    """Verdicts returned in arbitrary order from API must be sorted descending."""
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")
    fake = MagicMock()
    # API returns b before a, but a has higher score
    fake.models.generate_content.return_value = _mk_response(
        '{"verdicts": [{"asset_id": "b", "score": 30, "reason": "low"}, '
        '{"asset_id": "a", "score": 90, "reason": "high"}]}'
    )
    judge = VisionJudge(genai_client=fake)
    cands = [
        JudgeCandidate(asset_id="a", keyframe_paths=[img]),
        JudgeCandidate(asset_id="b", keyframe_paths=[img]),
    ]
    verdicts = judge.rank("narration", ["q"], cands)
    assert verdicts[0].score == 90
    assert verdicts[0].asset_id == "a"
    assert verdicts[1].score == 30
