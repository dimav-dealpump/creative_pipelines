# tests/test_transitions.py
import pytest
from src.ffmpeg.transitions import TransitionType, TransitionEffect, get_available_transitions, CURATED_TRANSITIONS, TRANSITION_CATEGORIES


class TestTransitionType:
    def test_has_none(self):
        assert TransitionType.NONE.value == "none"

    def test_has_dissolve(self):
        assert TransitionType.DISSOLVE.value == "dissolve"

    def test_has_fade(self):
        assert TransitionType.FADE.value == "fade"

    def test_total_count(self):
        """58 xfade transitions + NONE = 59 enum members."""
        assert len(TransitionType) == 59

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
        """58 real xfade transitions (no NONE)."""
        assert len(get_available_transitions()) == 58

    def test_contains_known_transitions(self):
        result = get_available_transitions()
        for name in ["dissolve", "fade", "wipeleft", "circleopen", "radial"]:
            assert name in result


class TestCuratedTransitions:
    def test_is_list_of_strings(self):
        assert isinstance(CURATED_TRANSITIONS, list)
        assert all(isinstance(t, str) for t in CURATED_TRANSITIONS)

    def test_all_are_valid_transition_types(self):
        for name in CURATED_TRANSITIONS:
            assert TransitionType(name), f"{name} is not a valid TransitionType"

    def test_excludes_none(self):
        assert "none" not in CURATED_TRANSITIONS

    def test_has_reasonable_count(self):
        assert 10 <= len(CURATED_TRANSITIONS) <= 20


class TestTransitionCategories:
    def test_is_dict(self):
        assert isinstance(TRANSITION_CATEGORIES, dict)

    def test_all_values_are_valid(self):
        all_names = []
        for category, names in TRANSITION_CATEGORIES.items():
            assert isinstance(category, str)
            assert isinstance(names, list)
            for name in names:
                assert TransitionType(name), f"{name} in {category} is invalid"
                all_names.append(name)
        # Every non-NONE transition should appear in exactly one category
        available = set(get_available_transitions())
        assert set(all_names) == available

    def test_no_duplicates_across_categories(self):
        seen = set()
        for names in TRANSITION_CATEGORIES.values():
            for name in names:
                assert name not in seen, f"{name} appears in multiple categories"
                seen.add(name)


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
    def test_transition_duration_too_long_demotes_to_hard_cut(self, tmp_path, caplog):
        """Transition longer than shortest adjacent clip: demote to NONE
        rather than raising so cut-rhythm renders with short clips still
        succeed. Regression for the 'Stage1 failed at step compose' bug."""
        import logging
        clips = [
            make_clip(tmp_path / f"clip_{c}.mp4", c, duration=1)
            for c in ["red", "green", "blue"]
        ]
        output = tmp_path / "out.mp4"
        with caplog.at_level(logging.WARNING, logger="src.ffmpeg.composer"):
            composer.compose(
                clips, output,
                transitions=[
                    TransitionEffect(duration=1.5),  # too long vs 1s clip → demote
                    TransitionEffect(duration=0.5),  # fits → keep
                ],
            )
        assert output.exists()
        assert any(
            "downgrading to hard cut" in rec.getMessage()
            for rec in caplog.records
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

    @requires_ffmpeg
    def test_per_pair_transitions(self, three_clips, tmp_path):
        """Different transitions per pair."""
        output = tmp_path / "out.mp4"
        result = composer.compose(
            three_clips, output,
            transitions=[
                TransitionEffect(name=TransitionType.WIPELEFT, duration=0.5),
                TransitionEffect(name=TransitionType.FADEBLACK, duration=0.3),
            ],
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 - 0.5 - 0.3 = 5.2s, allow ±0.5s tolerance
        assert 4.7 <= duration <= 5.7, f"Expected ~5.2s, got {duration}s"

    @requires_ffmpeg
    def test_none_mixed_with_real(self, tmp_path):
        """[dissolve, NONE] for 3 clips → ~5.5s (only one transition eats time)."""
        clips = [
            make_clip(tmp_path / f"clip_{c}.mp4", c)
            for c in ["red", "green", "blue"]
        ]
        output = tmp_path / "out.mp4"
        result = composer.compose(
            clips, output,
            transitions=[
                TransitionEffect(name=TransitionType.DISSOLVE, duration=0.5),
                TransitionEffect(name=TransitionType.NONE, duration=0.5),
            ],
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 - 0.5 = 5.5s (NONE doesn't eat time), allow ±0.5s
        assert 5.0 <= duration <= 6.0, f"Expected ~5.5s, got {duration}s"

    @requires_ffmpeg
    def test_backward_compat_no_transitions(self, three_clips, tmp_path):
        """transitions=None uses concat demuxer (hard cuts) — backward compat."""
        output = tmp_path / "out.mp4"
        result = composer.compose(three_clips, output, transitions=None)
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 3*2 = 6.0s, allow ±0.5s
        assert 5.5 <= duration <= 6.5, f"Expected ~6.0s, got {duration}s"
        # Should have audio (concat preserves audio)
        stream_types = {s["codec_type"] for s in info["streams"]}
        assert "audio" in stream_types

    @requires_ffmpeg
    def test_transition_output_has_no_audio(self, three_clips, tmp_path):
        """Transition path strips audio (pipeline overlays TTS)."""
        output = tmp_path / "out.mp4"
        composer.compose(
            three_clips, output,
            transitions=TransitionEffect(duration=0.5),
        )
        info = ffprobe_info(output)
        stream_types = {s["codec_type"] for s in info["streams"]}
        assert "audio" not in stream_types


class TestPerTransitionIntegration:
    @requires_ffmpeg
    def test_three_different_transitions(self, tmp_path):
        """4 clips with 3 different transitions between them."""
        clips = [
            make_clip(tmp_path / f"clip_{c}.mp4", c)
            for c in ["red", "green", "blue", "yellow"]
        ]
        output = tmp_path / "out.mp4"
        result = composer.compose(
            clips, output,
            transitions=[
                TransitionEffect(name=TransitionType.DISSOLVE, duration=0.3),
                TransitionEffect(name=TransitionType.WIPELEFT, duration=0.5),
                TransitionEffect(name=TransitionType.NONE, duration=0.3),
            ],
        )
        assert result.exists()
        info = ffprobe_info(result)
        duration = float(info["format"]["duration"])
        # 4*2 - 0.3 - 0.5 - 0 (NONE) = 7.2s, allow +/- 0.5s
        assert 6.7 <= duration <= 7.7, f"Expected ~7.2s, got {duration}s"
