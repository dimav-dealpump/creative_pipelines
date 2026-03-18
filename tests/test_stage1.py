from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.composer import VideoComposer
from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline
from src.voiceover.elevenlabs_tts import VoiceoverGenerator


class TestRenderBrief:
    def test_defaults(self) -> None:
        brief = RenderBrief(
            script_text="Hello world",
            clip_paths=[Path("a.mp4")],
        )
        assert brief.voice_id == "default"
        assert brief.caption_style.font_name == "Montserrat Bold"
        assert brief.resolution == (1080, 1920)
        assert brief.transition is None
        assert brief.output_path == Path("output/final.mp4")

    def test_custom_values(self) -> None:
        brief = RenderBrief(
            script_text="Test",
            clip_paths=[Path("a.mp4"), Path("b.mp4")],
            voice_id="abc123",
            caption_style=CaptionStyle.YELLOW_HIGHLIGHT,
            resolution=(720, 1280),
            transition=TransitionEffect(name=TransitionType.FADE, duration=1.0),
            output_path=Path("out/test.mp4"),
        )
        assert brief.voice_id == "abc123"
        assert brief.resolution == (720, 1280)
        assert brief.transition.name == TransitionType.FADE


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
