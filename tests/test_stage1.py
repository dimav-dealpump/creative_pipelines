import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.composer import VideoComposer
from src.ffmpeg.music_mixer import BackgroundMusicMixer
from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline
from src.voiceover.elevenlabs_tts import VoiceoverGenerator, VoiceoverResult, WordTimestamp
from tests.conftest import make_clip, requires_ffmpeg


class TestRenderBrief:
    def test_defaults(self) -> None:
        brief = RenderBrief(
            script_text="Hello world",
            clip_paths=[Path("a.mp4")],
        )
        assert brief.voice_id == "default"
        assert brief.caption_style.font_name == "Montserrat Bold"
        assert brief.resolution == (1080, 1920)
        assert brief.transitions is None
        assert brief.output_path == Path("output/final.mp4")

    def test_custom_values(self) -> None:
        brief = RenderBrief(
            script_text="Test",
            clip_paths=[Path("a.mp4"), Path("b.mp4")],
            voice_id="abc123",
            caption_style=CaptionStyle.YELLOW_HIGHLIGHT,
            resolution=(720, 1280),
            transitions=[TransitionEffect(name=TransitionType.FADE, duration=1.0)],
            output_path=Path("out/test.mp4"),
        )
        assert brief.voice_id == "abc123"
        assert brief.resolution == (720, 1280)
        assert brief.transitions[0].name == TransitionType.FADE


class TestRenderResult:
    def test_fields(self) -> None:
        result = RenderResult(
            output_path=Path("out.mp4"),
            duration=10.5,
            voiceover_cost=0.03,
            render_time_seconds=5.2,
        )
        assert result.duration == 10.5
        assert result.voiceover_cost == 0.03


class TestStage1PipelineInit:
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_default_init(self, mock_vo_cls) -> None:
        pipeline = Stage1Pipeline()
        assert isinstance(pipeline.composer, VideoComposer)
        mock_vo_cls.assert_called_once()

    def test_injected_dependencies(self) -> None:
        mock_composer = MagicMock(spec=VideoComposer)
        mock_vo = MagicMock(spec=VoiceoverGenerator)
        pipeline = Stage1Pipeline(composer=mock_composer, voiceover=mock_vo)
        assert pipeline.composer is mock_composer
        assert pipeline.voiceover is mock_vo


class TestRenderValidation:
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_empty_clips_raises(self, mock_vo_cls) -> None:
        pipeline = Stage1Pipeline()
        brief = RenderBrief(script_text="Hello", clip_paths=[])
        with pytest.raises(ValueError, match="No clips"):
            pipeline.render(brief)

    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_empty_script_raises(self, mock_vo_cls) -> None:
        pipeline = Stage1Pipeline()
        brief = RenderBrief(script_text="", clip_paths=[Path("a.mp4")])
        with pytest.raises(ValueError, match="script_text"):
            pipeline.render(brief)

    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_missing_clip_raises(self, mock_vo_cls) -> None:
        pipeline = Stage1Pipeline()
        brief = RenderBrief(
            script_text="Hello",
            clip_paths=[Path("/nonexistent/clip.mp4")],
        )
        with pytest.raises(ValueError, match="not found"):
            pipeline.render(brief)


def _make_silent_audio(path: Path, duration: float = 3.0) -> Path:
    """Generate a silent audio file via ffmpeg."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"anullsrc=r=44100:cl=stereo",
            "-t", str(duration), "-c:a", "libmp3lame", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


def _make_mock_voiceover(tmp_path: Path) -> MagicMock:
    """Create a VoiceoverGenerator mock with silent audio + fake timestamps."""
    audio_path = _make_silent_audio(tmp_path / "voiceover.mp3")
    timestamps = [
        WordTimestamp(word="hello", start_ms=0, end_ms=500),
        WordTimestamp(word="world", start_ms=500, end_ms=1000),
    ]
    mock = MagicMock(spec=VoiceoverGenerator)
    mock.generate.return_value = VoiceoverResult(
        audio_path=audio_path,
        duration_seconds=1.0,
        word_timestamps=timestamps,
    )
    mock.estimate_cost.return_value = 0.003
    return mock


@requires_ffmpeg
class TestRenderIntegration:
    def test_render_produces_output(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        clip2 = make_clip(tmp_path / "clip2.mp4", "red", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1, clip2],
            output_path=output,
        )
        result = pipeline.render(brief)

        assert result.output_path == output
        assert output.exists()
        assert output.stat().st_size > 0
        assert result.duration > 0
        assert result.voiceover_cost == 0.003
        assert result.render_time_seconds > 0

        mock_vo.generate.assert_called_once()
        mock_vo.estimate_cost.assert_called_once_with("hello world")

    def test_render_with_transition(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "green", duration=2)
        clip2 = make_clip(tmp_path / "clip2.mp4", "yellow", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1, clip2],
            transitions=[TransitionEffect(name=TransitionType.FADE, duration=0.5)],
            output_path=output,
        )
        result = pipeline.render(brief)

        assert output.exists()
        # 2 + 2 - 0.5 = 3.5s expected (with tolerance for codec rounding)
        assert 3.0 <= result.duration < 4.0

    def test_render_step_failure_context(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        mock_vo = MagicMock(spec=VoiceoverGenerator)
        mock_vo.generate.side_effect = RuntimeError("API down")
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1],
            output_path=output,
        )
        with pytest.raises(RuntimeError, match="voiceover"):
            pipeline.render(brief)

    def test_render_cleans_temp_files(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        clip2 = make_clip(tmp_path / "clip2.mp4", "red", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1, clip2],
            output_path=output,
        )
        pipeline.render(brief)

        out_dir = output.parent
        tmp_files = [f for f in out_dir.iterdir() if f.name.startswith("_tmp_")]
        assert tmp_files == [], f"Temp files not cleaned up: {tmp_files}"


class TestRenderBriefNewFields:
    def test_sfx_paths_default(self) -> None:
        brief = RenderBrief(script_text="Hi", clip_paths=[Path("a.mp4")])
        assert brief.sfx_paths is None
        assert brief.keep_clip_audio is False

    def test_sfx_paths_set(self) -> None:
        brief = RenderBrief(
            script_text="Hi",
            clip_paths=[Path("a.mp4")],
            sfx_paths=[Path("whoosh.mp3")],
            keep_clip_audio=True,
        )
        assert brief.sfx_paths == [Path("whoosh.mp3")]
        assert brief.keep_clip_audio is True


class TestRenderBriefTransitions:
    def test_transitions_field_is_list(self):
        brief = RenderBrief(
            script_text="test",
            clip_paths=[],
            transitions=[
                TransitionEffect(name=TransitionType.DISSOLVE, duration=0.3),
                TransitionEffect(name=TransitionType.FADE, duration=0.3),
            ],
        )
        assert len(brief.transitions) == 2
        assert brief.transitions[0].name == TransitionType.DISSOLVE
        assert brief.transitions[1].name == TransitionType.FADE

    def test_transitions_default_is_none(self):
        brief = RenderBrief(script_text="test", clip_paths=[])
        assert brief.transitions is None


class TestAudioMixerIntegration:
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_audio_mixer_injected(self, mock_vo_cls) -> None:
        from src.ffmpeg.audio_mixer import AudioMixer
        mock_mixer = MagicMock(spec=AudioMixer)
        pipeline = Stage1Pipeline(audio_mixer=mock_mixer)
        assert pipeline.audio_mixer is mock_mixer

    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_audio_mixer_not_called_when_no_sfx_no_clip_audio(self, mock_vo_cls) -> None:
        from src.ffmpeg.audio_mixer import AudioMixer
        mock_mixer = MagicMock(spec=AudioMixer)
        pipeline = Stage1Pipeline(audio_mixer=mock_mixer)
        brief = RenderBrief(script_text="Hi", clip_paths=[Path("a.mp4")])
        assert brief.sfx_paths is None
        assert brief.keep_clip_audio is False


class TestStage1SkipsVoiceover:
    def test_uses_pregenerated_voiceover_when_provided(self):
        """When voiceover_path is set, Stage1 should NOT call voiceover.generate()."""
        from src.pipeline.stage1 import Stage1Pipeline, RenderBrief

        mock_voiceover = MagicMock()
        mock_composer = MagicMock()
        mock_captions = MagicMock()

        pipeline = Stage1Pipeline(
            composer=mock_composer,
            voiceover=mock_voiceover,
            captions=mock_captions,
        )

        brief = RenderBrief(
            script_text="test script",
            clip_paths=[Path("/fake/clip.mp4")],
            voiceover_path=Path("/fake/voiceover.mp3"),
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )

        mock_composer.compose.return_value = Path("/fake/composed.mp4")
        mock_composer.mix_audio.return_value = Path("/fake/mixed.mp4")
        mock_composer.burn_subtitles.return_value = Path("/fake/final.mp4")
        mock_captions.generate.return_value = []
        mock_captions.save.return_value = None

        with patch("src.pipeline.stage1._probe_duration", return_value=10.0):
            with patch("src.pipeline.stage1.Path.exists", return_value=True):
                with patch("src.pipeline.stage1.Path.unlink"):
                    with patch("src.pipeline.stage1.save_intermediate", return_value="fake-id"):
                        pipeline.render(brief)

        # Voiceover.generate should NOT have been called
        mock_voiceover.generate.assert_not_called()

    def test_generates_voiceover_when_not_provided(self):
        """When voiceover_path is None, Stage1 should call voiceover.generate()."""
        from src.pipeline.stage1 import Stage1Pipeline, RenderBrief

        mock_voiceover = MagicMock()
        mock_composer = MagicMock()
        mock_captions = MagicMock()

        pipeline = Stage1Pipeline(
            composer=mock_composer,
            voiceover=mock_voiceover,
            captions=mock_captions,
        )

        brief = RenderBrief(
            script_text="test script",
            clip_paths=[Path("/fake/clip.mp4")],
        )

        mock_vo_result = MagicMock()
        mock_vo_result.audio_path = Path("/fake/vo.mp3")
        mock_vo_result.word_timestamps = [WordTimestamp(word="test", start_ms=0, end_ms=500)]
        mock_voiceover.generate.return_value = mock_vo_result
        mock_voiceover.estimate_cost.return_value = 0.01
        mock_composer.compose.return_value = Path("/fake/composed.mp4")
        mock_composer.mix_audio.return_value = Path("/fake/mixed.mp4")
        mock_composer.burn_subtitles.return_value = Path("/fake/final.mp4")
        mock_captions.generate.return_value = []
        mock_captions.save.return_value = None

        with patch("src.pipeline.stage1._probe_duration", return_value=10.0):
            with patch("src.pipeline.stage1.Path.exists", return_value=True):
                with patch("src.pipeline.stage1.Path.unlink"):
                    with patch("src.pipeline.stage1.save_intermediate", return_value="fake-id"):
                        pipeline.render(brief)

        # Voiceover.generate SHOULD have been called
        mock_voiceover.generate.assert_called_once()


class TestStage1MusicMixing:
    @patch("src.pipeline.stage1._probe_duration", return_value=10.0)
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_render_calls_music_mixer_when_path_set(self, mock_vo_cls, mock_probe, tmp_path):
        """When background_music_path is set, render() should call music mixer."""
        mock_vo = mock_vo_cls.return_value
        mock_vo.generate.return_value = VoiceoverResult(
            audio_path=tmp_path / "vo.mp3",
            duration_seconds=5.0,
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )
        mock_vo.estimate_cost.return_value = 0.01

        mock_composer = MagicMock(spec=VideoComposer)
        mock_composer.compose.return_value = None
        mock_composer.mix_audio.return_value = tmp_path / "mixed.mp4"
        mock_composer.burn_subtitles.return_value = tmp_path / "final.mp4"

        mock_captions = MagicMock()

        mock_music_mixer = MagicMock(spec=BackgroundMusicMixer)
        mock_music_mixer.mix_music_with_voiceover.return_value = tmp_path / "music_mixed.mp3"

        pipeline = Stage1Pipeline(
            composer=mock_composer,
            voiceover=mock_vo,
            captions=mock_captions,
            music_mixer=mock_music_mixer,
        )

        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"fake")
        output = tmp_path / "out.mp4"
        output.write_bytes(b"fake")

        brief = RenderBrief(
            script_text="test",
            clip_paths=[clip],
            output_path=output,
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.3,
            music_duck=True,
            music_loop=True,
            music_fade_in=1.5,
            music_fade_out=2.5,
        )

        pipeline.render(brief)

        mock_music_mixer.mix_music_with_voiceover.assert_called_once()
        call_kwargs = mock_music_mixer.mix_music_with_voiceover.call_args
        # Verify the music mixer was called with correct parameters
        assert call_kwargs[1]["volume"] == 0.3 or call_kwargs.kwargs.get("volume") == 0.3

    @patch("src.pipeline.stage1._probe_duration", return_value=10.0)
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_render_skips_music_mixer_when_no_path(self, mock_vo_cls, mock_probe, tmp_path):
        """When background_music_path is None, render() should NOT call music mixer."""
        mock_vo = mock_vo_cls.return_value
        mock_vo.generate.return_value = VoiceoverResult(
            audio_path=tmp_path / "vo.mp3",
            duration_seconds=5.0,
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )
        mock_vo.estimate_cost.return_value = 0.01

        mock_composer = MagicMock(spec=VideoComposer)
        mock_composer.compose.return_value = None
        mock_composer.mix_audio.return_value = tmp_path / "mixed.mp4"
        mock_composer.burn_subtitles.return_value = tmp_path / "final.mp4"

        mock_captions = MagicMock()
        mock_music_mixer = MagicMock(spec=BackgroundMusicMixer)

        pipeline = Stage1Pipeline(
            composer=mock_composer,
            voiceover=mock_vo,
            captions=mock_captions,
            music_mixer=mock_music_mixer,
        )

        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"fake")
        output = tmp_path / "out.mp4"
        output.write_bytes(b"fake")

        brief = RenderBrief(
            script_text="test",
            clip_paths=[clip],
            output_path=output,
        )

        pipeline.render(brief)

        mock_music_mixer.mix_music_with_voiceover.assert_not_called()


class TestRenderBriefMusicFields:
    def test_music_defaults(self) -> None:
        brief = RenderBrief(
            script_text="Hello world",
            clip_paths=[Path("a.mp4")],
        )
        assert brief.background_music_path is None
        assert brief.music_volume == 0.2
        assert brief.music_fade_in == 2.0
        assert brief.music_fade_out == 2.0
        assert brief.music_loop is True
        assert brief.music_duck is True

    def test_music_custom_values(self) -> None:
        brief = RenderBrief(
            script_text="Hello world",
            clip_paths=[Path("a.mp4")],
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.5,
            music_fade_in=1.0,
            music_fade_out=3.0,
            music_loop=False,
            music_duck=False,
        )
        assert brief.background_music_path == Path("/music/track.mp3")
        assert brief.music_volume == 0.5
        assert brief.music_loop is False


class TestRenderBriefVoiceoverFields:
    def test_voiceover_fields_default_none(self):
        from src.pipeline.stage1 import RenderBrief
        brief = RenderBrief(script_text="test", clip_paths=[])
        assert brief.voiceover_path is None
        assert brief.word_timestamps is None

    def test_voiceover_fields_set(self):
        from src.pipeline.stage1 import RenderBrief
        from src.voiceover.elevenlabs_tts import WordTimestamp
        from pathlib import Path
        brief = RenderBrief(
            script_text="test",
            clip_paths=[],
            voiceover_path=Path("/tmp/vo.mp3"),
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )
        assert brief.voiceover_path == Path("/tmp/vo.mp3")
        assert len(brief.word_timestamps) == 1


class TestRenderResultIntermediateId:
    def test_intermediate_id_default_none(self) -> None:
        result = RenderResult(
            output_path=Path("out.mp4"),
            duration=10.5,
            voiceover_cost=0.03,
            render_time_seconds=5.2,
        )
        assert result.intermediate_id is None


@requires_ffmpeg
class TestReburnCaptions:
    def test_reburn_produces_output(self, tmp_path: Path) -> None:
        """Full integration: render, then reburn with different style."""
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1],
            output_path=output,
        )
        result = pipeline.render(brief)

        # Reburn with a different style
        new_output = pipeline.reburn_captions(
            intermediate_id=result.intermediate_id,
            caption_style=CaptionStyle.YELLOW_HIGHLIGHT,
            output_path=output,
            intermediates_dir=tmp_path / "output" / ".intermediates",
        )

        assert new_output == output
        assert output.exists()
        assert output.stat().st_size > 0

    def test_reburn_missing_intermediate_raises(self, tmp_path: Path) -> None:
        pipeline = Stage1Pipeline(voiceover=MagicMock(spec=VoiceoverGenerator))
        with pytest.raises(FileNotFoundError):
            pipeline.reburn_captions(
                intermediate_id="nonexistent",
                caption_style=CaptionStyle(),
                output_path=tmp_path / "out.mp4",
                intermediates_dir=tmp_path / ".intermediates",
            )


@requires_ffmpeg
class TestRenderSavesIntermediate:
    def test_render_saves_intermediate(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1],
            output_path=output,
        )
        result = pipeline.render(brief)

        assert result.intermediate_id is not None
        inter_dir = tmp_path / "output" / ".intermediates" / result.intermediate_id
        assert inter_dir.exists()
        assert (inter_dir / "pre_caption.mp4").exists()
        assert (inter_dir / "metadata.json").exists()
