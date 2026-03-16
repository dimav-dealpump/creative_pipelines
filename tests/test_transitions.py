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


from pathlib import Path
from src.ffmpeg.composer import VideoComposer
from tests.conftest import requires_ffmpeg, make_clip, ffprobe_info

composer = VideoComposer()


@pytest.fixture
def three_clips(tmp_path) -> list[Path]:
    """3 clips, 2s each, different colors."""
    colors = ["red", "green", "blue"]
    return [make_clip(tmp_path / f"clip_{c}.mp4", c) for c in colors]


class TestTransitionValidation:
    @requires_ffmpeg
    def test_wrong_transition_count(self, three_clips, tmp_path):
        output = tmp_path / "out.mp4"
        # 3 clips need 2 transitions, providing 1
        with pytest.raises(ValueError, match="Expected 2 transitions, got 1"):
            composer.compose(
                three_clips, output,
                transitions=[TransitionEffect()],
            )

    @requires_ffmpeg
    def test_transition_duration_too_long(self, tmp_path):
        """Use 1s clips so a 1.5s transition clearly exceeds clip duration."""
        clips = [
            make_clip(tmp_path / f"clip_{c}.mp4", c, duration=1)
            for c in ["red", "green", "blue"]
        ]
        output = tmp_path / "out.mp4"
        with pytest.raises(ValueError, match="duration.*>=.*clip"):
            composer.compose(
                clips, output,
                transitions=[
                    TransitionEffect(duration=1.5),
                    TransitionEffect(duration=0.5),
                ],
            )

    @requires_ffmpeg
    def test_single_clip_ignores_transitions(self, tmp_path):
        """Single clip: transitions parameter is ignored, no error."""
        clip = make_clip(tmp_path / "clip.mp4", "red")
        output = tmp_path / "out.mp4"
        result = composer.compose(
            [clip], output,
            transitions=TransitionEffect(),
        )
        assert result.exists()


class TestTransitionIntegration:
    @requires_ffmpeg
    def test_uniform_dissolve(self, three_clips, tmp_path):
        """3 clips x 2s, dissolve 0.5s between each → ~5.0s output."""
        output = tmp_path / "out.mp4"
        result = composer.compose(
            three_clips, output,
            transitions=TransitionEffect(
                name=TransitionType.DISSOLVE, duration=0.5,
            ),
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 - 2*0.5 = 5.0s, allow ±0.5s tolerance
        assert 4.5 <= duration <= 5.5, f"Expected ~5.0s, got {duration}s"
