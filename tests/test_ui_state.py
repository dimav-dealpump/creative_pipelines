"""Tests for src/ui/state.py session state helpers."""
from src.ui.state import init_state, reset_to_step


class TestInitState:
    def test_sets_defaults(self):
        state = {}
        init_state(state)
        assert state["wizard_step"] == 1
        assert state["creative_brief"] is None
        assert state["processed_brief"] is None
        assert state["edited_segments"] is None
        assert state["selection_result"] is None
        assert state["render_result"] is None
        assert state["running"] is False
        assert state["lib_clips_page"] == 1
        assert state["lib_search_query"] == ""
        assert state["lib_search_tags"] == ""

    def test_preserves_existing(self):
        state = {"wizard_step": 3, "running": True}
        init_state(state)
        assert state["wizard_step"] == 3
        assert state["running"] is True
        # But new keys are added
        assert state["creative_brief"] is None


class TestResetToStep:
    def test_reset_to_step1_clears_all_downstream(self):
        state = {}
        init_state(state)
        state["creative_brief"] = "brief"
        state["processed_brief"] = "processed"
        state["edited_segments"] = [{"text": "hello"}]
        state["selection_result"] = "selection"
        state["render_result"] = "render"
        reset_to_step(state, 1)
        assert state["wizard_step"] == 1
        assert state["creative_brief"] is None
        assert state["processed_brief"] is None
        assert state["edited_segments"] is None
        assert state["selection_result"] is None
        assert state["render_result"] is None
        assert state["running"] is False

    def test_reset_to_step2_keeps_brief(self):
        state = {}
        init_state(state)
        state["processed_brief"] = "keep"
        state["selection_result"] = "clear"
        state["render_result"] = "clear"
        reset_to_step(state, 2)
        assert state["wizard_step"] == 2
        assert state["processed_brief"] == "keep"
        assert state["selection_result"] is None
        assert state["render_result"] is None

    def test_reset_to_step3_keeps_selection(self):
        state = {}
        init_state(state)
        state["selection_result"] = "keep"
        state["render_result"] = "clear"
        reset_to_step(state, 3)
        assert state["wizard_step"] == 3
        assert state["selection_result"] == "keep"
        assert state["render_result"] is None

    def test_reset_sets_running_false(self):
        state = {"running": True, "wizard_step": 3}
        init_state(state)
        reset_to_step(state, 2)
        assert state["running"] is False

    def test_reset_clears_download_video_bytes(self):
        state = {}
        init_state(state)
        state["download_video_bytes"] = b"video data"
        reset_to_step(state, 1)
        assert state["download_video_bytes"] is None

    def test_reset_to_step3_clears_download_bytes(self):
        state = {}
        init_state(state)
        state["download_video_bytes"] = b"video data"
        reset_to_step(state, 3)
        assert state["download_video_bytes"] is None

    def test_generated_video_id_default(self):
        state = {}
        init_state(state)
        assert state["generated_video_id"] is None

    def test_reset_clears_generated_video_id(self):
        state = {}
        init_state(state)
        state["generated_video_id"] = "some-uuid"
        reset_to_step(state, 1)
        assert state["generated_video_id"] is None
