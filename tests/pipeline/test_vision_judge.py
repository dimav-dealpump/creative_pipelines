"""Tests for VisionJudge — mocked Gemini client, no real network calls."""
from unittest.mock import MagicMock, patch
from pathlib import Path

import pytest
from google.genai.errors import ServerError

import src.pipeline.vision_judge as _vj_module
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


def test_vision_judge_retries_on_503(tmp_path):
    """Transient 503 errors are retried; success on the 3rd attempt is returned."""
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")

    transient_err = ServerError(
        503,
        {"error": {"code": 503, "message": "Service Unavailable", "status": "UNAVAILABLE"}},
    )
    success_response = _mk_response(
        '{"verdicts": [{"asset_id": "x", "score": 80, "reason": "retry worked"}]}'
    )

    fake = MagicMock()
    # First 2 calls raise 503, 3rd succeeds.
    fake.models.generate_content.side_effect = [
        transient_err,
        transient_err,
        success_response,
    ]

    judge = VisionJudge(genai_client=fake, model="gemini-3-flash-preview")
    cands = [JudgeCandidate(asset_id="x", keyframe_paths=[img])]

    with patch("src.pipeline.gemini_retry.time.sleep"):
        verdicts = judge.rank(
            narration_excerpt="retry test",
            visual_queries=["something"],
            candidates=cands,
        )

    assert len(verdicts) == 1
    assert verdicts[0].asset_id == "x"
    assert verdicts[0].score == 80
    assert fake.models.generate_content.call_count == 3


def test_vision_judge_raises_after_max_retries(tmp_path):
    """After 5 failed attempts on transient errors the last exception is re-raised."""
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")

    transient_err = ServerError(
        503,
        {"error": {"code": 503, "message": "Service Unavailable", "status": "UNAVAILABLE"}},
    )

    fake = MagicMock()
    fake.models.generate_content.side_effect = transient_err

    judge = VisionJudge(genai_client=fake)
    cands = [JudgeCandidate(asset_id="y", keyframe_paths=[img])]

    with patch("src.pipeline.gemini_retry.time.sleep"):
        with pytest.raises(ServerError):
            judge.rank("test", ["q"], cands)

    assert fake.models.generate_content.call_count == 5


def test_vision_judge_does_not_retry_auth_errors(tmp_path):
    """Non-transient ClientError (403) propagates immediately without retry."""
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")

    from google.genai.errors import ClientError
    auth_err = ClientError(
        403,
        {"error": {"code": 403, "message": "Forbidden", "status": "PERMISSION_DENIED"}},
    )

    fake = MagicMock()
    fake.models.generate_content.side_effect = auth_err

    judge = VisionJudge(genai_client=fake)
    cands = [JudgeCandidate(asset_id="z", keyframe_paths=[img])]

    with patch("src.pipeline.gemini_retry.time.sleep"):
        with pytest.raises(ClientError):
            judge.rank("test", ["q"], cands)

    # Should NOT retry — raises immediately after the first call.
    assert fake.models.generate_content.call_count == 1


# ---------------------------------------------------------------------------
# Settings-driven model selection (tech-debt N6)
# ---------------------------------------------------------------------------

def test_vision_judge_default_model_reads_from_settings():
    """Default construction picks up the model name from settings."""
    fake = MagicMock()
    with patch.object(_vj_module.settings, "vision_judge_model", "gemini-test-model"):
        judge = VisionJudge(genai_client=fake)
    assert judge._model == "gemini-test-model"


def test_vision_judge_explicit_model_overrides_settings():
    """An explicit model kwarg wins over the settings value."""
    fake = MagicMock()
    with patch.object(_vj_module.settings, "vision_judge_model", "gemini-test-model"):
        judge = VisionJudge(genai_client=fake, model="gemini-explicit-override")
    assert judge._model == "gemini-explicit-override"


def test_vision_judge_model_changes_with_settings():
    """Constructing a new VisionJudge after changing settings picks up the new value."""
    fake = MagicMock()
    with patch.object(_vj_module.settings, "vision_judge_model", "gemini-model-v1"):
        judge_v1 = VisionJudge(genai_client=fake)
    with patch.object(_vj_module.settings, "vision_judge_model", "gemini-model-v2"):
        judge_v2 = VisionJudge(genai_client=fake)
    assert judge_v1._model == "gemini-model-v1"
    assert judge_v2._model == "gemini-model-v2"
