# tests/test_transitions.py
import pytest
from src.ffmpeg.transitions import TransitionType, TransitionEffect, get_available_transitions


class TestTransitionType:
    def test_has_none(self):
        assert TransitionType.NONE.value == "none"

    def test_has_dissolve(self):
        assert TransitionType.DISSOLVE.value == "dissolve"

    def test_has_fade(self):
        assert TransitionType.FADE.value == "fade"

    def test_total_count(self):
        """52 xfade transitions + NONE = 53 enum members."""
        assert len(TransitionType) == 53

    def test_all_values_are_lowercase_strings(self):
        for member in TransitionType:
            assert member.value == member.value.lower()
            assert isinstance(member.value, str)


class TestTransitionEffect:
    def test_defaults(self):
        effect = TransitionEffect()
        assert effect.name == TransitionType.DISSOLVE
        assert effect.duration == 0.5

    def test_custom_values(self):
        effect = TransitionEffect(name=TransitionType.FADE, duration=1.0)
        assert effect.name == TransitionType.FADE
        assert effect.duration == 1.0

    def test_duration_too_low(self):
        with pytest.raises(ValueError, match="0.1.*2.0"):
            TransitionEffect(duration=0.05)

    def test_duration_too_high(self):
        with pytest.raises(ValueError, match="0.1.*2.0"):
            TransitionEffect(duration=3.0)

    def test_name_from_string(self):
        effect = TransitionEffect(name="dissolve")
        assert effect.name == TransitionType.DISSOLVE

    def test_invalid_name_string(self):
        with pytest.raises(ValueError):
            TransitionEffect(name="not_a_transition")


class TestGetAvailableTransitions:
    def test_returns_list_of_strings(self):
        result = get_available_transitions()
        assert isinstance(result, list)
        assert all(isinstance(t, str) for t in result)

    def test_excludes_none(self):
        result = get_available_transitions()
        assert "none" not in result

    def test_count(self):
        """52 real xfade transitions (no NONE)."""
        assert len(get_available_transitions()) == 52

    def test_contains_known_transitions(self):
        result = get_available_transitions()
        for name in ["dissolve", "fade", "wipeleft", "circleopen", "radial"]:
            assert name in result
