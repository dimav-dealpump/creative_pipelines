"""UI script-aware assembly checkbox → CreativeBrief wiring."""
from __future__ import annotations

from unittest.mock import patch

import pytest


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
