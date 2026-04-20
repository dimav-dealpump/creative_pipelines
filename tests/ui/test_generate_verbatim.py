"""UI verbatim checkbox → CreativeBrief wiring."""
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


def test_build_brief_defaults_verbatim_false(base_session):
    """With no verbatim_mode key, build returns verbatim=False."""
    from src.ui.views import generate as gen_view

    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = base_session
        brief = gen_view._build_brief()
        assert brief.verbatim is False


def test_build_brief_with_verbatim_on(base_session):
    """With verbatim_mode=True, build returns verbatim=True."""
    from src.ui.views import generate as gen_view

    base_session["verbatim_mode"] = True
    base_session["hook_text"] = "Exact hook"
    base_session["body_text"] = "Exact body"
    base_session["cta_text"] = "Exact cta"
    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = base_session
        brief = gen_view._build_brief()
        assert brief.verbatim is True
        assert brief.hook_text == "Exact hook"


def test_build_brief_verbatim_false_allows_legacy_freeform(base_session):
    """Regression: verbatim=False leaves freeform path untouched."""
    from src.ui.views import generate as gen_view

    base_session["brief_mode"] = "Free-form"
    base_session["brief_freeform"] = "Some long brief text"
    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = base_session
        brief = gen_view._build_brief()
        assert brief.verbatim is False
        assert brief.brief_text == "Some long brief text"
