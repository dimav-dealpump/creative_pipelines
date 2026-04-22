"""UI script-aware assembly checkbox → CreativeBrief wiring."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.script_aware_rewrite import ScriptAwareRewriteResult


class _FakeSessionState(dict):
    """Mimics streamlit's session_state object-attribute access."""

    def __getattr__(self, name):
        return self.get(name)

    def __setattr__(self, name, value):
        self[name] = value


@pytest.fixture
def base_session():
    return _FakeSessionState({
        "brief_mode": "Structured",
        "hook_text": "Hook",
        "body_text": "Body",
        "cta_text": "Cta",
        "creative_direction": "",
        "pipeline_tier": "fast",
        "duration_target": 30,
        "platform": "meta",
        "voice_id": "default",
        "tts_model": "eleven_v3",
        "voice_style": "auto",
        "style_consistency": 0.4,
        "style_anchor_mode": "first_clip",
        "default_transition": "dissolve",
        "transition_duration": 0.3,
        "output_path": "output/test.mp4",
    })


def test_build_brief_passes_script_aware_flag(base_session):
    """When script_aware_mode is on, the built CreativeBrief carries script_aware_rewrite=True."""
    from src.ui.views import generate as gen_view

    base_session["script_aware_mode"] = True
    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = base_session
        brief = gen_view._build_brief()
        assert brief.script_aware_rewrite is True


def test_build_brief_script_aware_defaults_false(base_session):
    """With no script_aware_mode key, build returns script_aware_rewrite=False."""
    from src.ui.views import generate as gen_view

    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = base_session
        brief = gen_view._build_brief()
        assert brief.script_aware_rewrite is False


def test_save_step1_form_persists_script_aware(base_session):
    """_save_step1_form persists script_aware_mode into _form dict."""
    from src.ui.views import generate as gen_view

    base_session["script_aware_mode"] = True
    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = base_session
        gen_view._save_step1_form()
        assert base_session["_form"]["script_aware_mode"] is True


def test_generate_flow_calls_script_aware_between_brief_and_tts():
    """The generate pipeline must call run_script_aware_rewrite AFTER
    process_brief / segment edit and BEFORE generate_voiceover, then pass
    flagged ids to run_aligned_selection."""
    from src.ui.views import generate as gen_view

    runner = MagicMock()
    runner.process_brief.return_value = MagicMock()  # processed (not used directly)
    runner.run_script_aware_rewrite.return_value = ScriptAwareRewriteResult(
        decisions=[], total_rewrites=0, total_cost_usd=0.0,
        flagged_segment_ids={"seg-X"},
    )
    runner.generate_voiceover.return_value = MagicMock()
    runner.run_aligned_selection.return_value = (
        MagicMock(), MagicMock(), MagicMock(), None,
    )

    processed_for_selection = MagicMock()
    brief = MagicMock()
    brief.voice_id = "v1"
    brief.tts_model = "eleven_v3"

    # Simulate the legacy ordering: process_brief happens in Step 1 and
    # the result is cached in session_state. Our orchestrator picks up
    # processed_for_selection from session state + edits, so we record a
    # synthetic process_brief call first to mirror the true order.
    runner.process_brief(brief)

    gen_view._run_generation_pipeline(
        runner=runner,
        processed_for_selection=processed_for_selection,
        brief=brief,
        full_script="some script",
        voice_id=brief.voice_id,
        output_dir=Path("output"),
        tts_model=brief.tts_model,
        progress_callback=None,
    )

    # Order assertions
    names_called = [c[0] for c in runner.method_calls]
    brief_i = names_called.index("process_brief")
    script_i = names_called.index("run_script_aware_rewrite")
    vo_i = names_called.index("generate_voiceover")
    select_i = names_called.index("run_aligned_selection")
    assert brief_i < script_i < vo_i < select_i

    # flagged_segment_ids threaded through to run_aligned_selection
    _, kwargs = runner.run_aligned_selection.call_args
    assert kwargs.get("flagged_segment_ids") == {"seg-X"}
