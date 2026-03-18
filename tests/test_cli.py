"""Tests for src/cli.py helper functions."""
from __future__ import annotations

import pytest

from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.transitions import TransitionType


# ---------------------------------------------------------------------------
# parse_resolution
# ---------------------------------------------------------------------------


def test_parse_resolution():
    from src.cli import parse_resolution

    assert parse_resolution("1080x1920") == (1080, 1920)
    assert parse_resolution("1920x1080") == (1920, 1080)


def test_parse_resolution_invalid():
    from src.cli import parse_resolution

    with pytest.raises(ValueError):
        parse_resolution("invalid")
    with pytest.raises(ValueError):
        parse_resolution("1080")
    with pytest.raises(ValueError):
        parse_resolution("axb")


# ---------------------------------------------------------------------------
# resolve_style
# ---------------------------------------------------------------------------


def test_resolve_style():
    from src.cli import resolve_style

    assert resolve_style("bold_white") is CaptionStyle.BOLD_WHITE
    assert resolve_style("yellow_highlight") is CaptionStyle.YELLOW_HIGHLIGHT
    assert resolve_style("minimal_clean") is CaptionStyle.MINIMAL_CLEAN
    assert resolve_style("word_highlight") is CaptionStyle.WORD_HIGHLIGHT


def test_resolve_style_invalid():
    from src.cli import resolve_style

    with pytest.raises(ValueError, match="unknown style"):
        resolve_style("nope")


# ---------------------------------------------------------------------------
# resolve_transition
# ---------------------------------------------------------------------------


def test_resolve_transition():
    from src.cli import resolve_transition

    assert resolve_transition("fade") is TransitionType.FADE
    assert resolve_transition("wipeleft") is TransitionType.WIPELEFT
    assert resolve_transition("dissolve") is TransitionType.DISSOLVE


def test_resolve_transition_invalid():
    from src.cli import resolve_transition

    with pytest.raises(ValueError, match="unknown transition"):
        resolve_transition("nonexistent")
