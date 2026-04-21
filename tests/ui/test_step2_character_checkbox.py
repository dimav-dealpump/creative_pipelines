"""Step 2 character-footage checkbox: display/persistence match runtime gate.

Runtime only honors requires_character when the user has picked a character in
Step 1. These tests pin the corresponding UI invariants:

1. _save_step2_form skips persisting `requires_character` when character mode
   is off, so the LLM's pre-fill on seg.requires_character re-applies next
   time the user enables character consistency.
2. _save_step2_form persists `requires_character` when character mode is on.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch


class _FakeSessionState(dict):
    def __getattr__(self, name):
        return self.get(name)

    def __setattr__(self, name, value):
        self[name] = value


def _make_segments(*flags: bool) -> SimpleNamespace:
    return SimpleNamespace(
        segments=[
            SimpleNamespace(
                segment_text="",
                visual_search_queries=[],
                target_duration=3.0,
                visual_style_hint="",
                requires_character=flag,
                segment_type="body",
            )
            for flag in flags
        ]
    )


def test_save_step2_form_omits_requires_character_when_char_mode_off():
    from src.ui.views import generate as gen_view

    state = _FakeSessionState({
        "processed_brief": _make_segments(True, False),
        "character_consistency": False,
        "selected_character_id": None,
        "seg_text_0": "hook",
        "seg_queries_0": "q1",
        "seg_duration_0": 3.0,
        "seg_style_0": "",
        "seg_requires_char_0": True,
        "seg_text_1": "body",
        "seg_queries_1": "q2",
        "seg_duration_1": 4.0,
        "seg_style_1": "",
        "seg_requires_char_1": False,
    })

    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = state
        gen_view._save_step2_form()

    saved = state["_form_segments"]
    assert len(saved) == 2
    assert "requires_character" not in saved[0]
    assert "requires_character" not in saved[1]


def test_save_step2_form_persists_requires_character_when_char_mode_on():
    from src.ui.views import generate as gen_view

    state = _FakeSessionState({
        "processed_brief": _make_segments(True, False),
        "character_consistency": True,
        "selected_character_id": "abc-123",
        "seg_text_0": "hook",
        "seg_queries_0": "q1",
        "seg_duration_0": 3.0,
        "seg_style_0": "",
        "seg_requires_char_0": True,
        "seg_text_1": "body",
        "seg_queries_1": "q2",
        "seg_duration_1": 4.0,
        "seg_style_1": "",
        "seg_requires_char_1": False,
    })

    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = state
        gen_view._save_step2_form()

    saved = state["_form_segments"]
    assert saved[0]["requires_character"] is True
    assert saved[1]["requires_character"] is False


def test_save_step2_form_needs_both_consistency_and_selected_id():
    """Toggled on but no character picked → still treated as 'off'."""
    from src.ui.views import generate as gen_view

    state = _FakeSessionState({
        "processed_brief": _make_segments(True),
        "character_consistency": True,
        "selected_character_id": None,
        "seg_text_0": "hook",
        "seg_queries_0": "q1",
        "seg_duration_0": 3.0,
        "seg_style_0": "",
        "seg_requires_char_0": True,
    })

    with patch.object(gen_view, "st") as mock_st:
        mock_st.session_state = state
        gen_view._save_step2_form()

    assert "requires_character" not in state["_form_segments"][0]
