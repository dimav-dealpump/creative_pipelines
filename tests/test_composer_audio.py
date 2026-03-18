import subprocess
from pathlib import Path

from tests.conftest import ffprobe_info, make_clip, requires_ffmpeg

from src.ffmpeg.composer import VideoComposer


def _make_silent_audio(path: Path, duration: float = 2.0) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"anullsrc=r=44100:cl=stereo",
            "-t", str(duration), "-c:a", "libmp3lame", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


@requires_ffmpeg
class TestMixAudio:
    def test_mix_audio_produces_output(self, tmp_path: Path) -> None:
        video = make_clip(tmp_path / "video.mp4", "blue", duration=2, audio=False)
        audio = _make_silent_audio(tmp_path / "audio.mp3")
        output = tmp_path / "mixed.mp4"

        composer = VideoComposer()
        result = composer.mix_audio(video, audio, output)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0
        info = ffprobe_info(output)
        streams = info["streams"]
        has_audio = any(s["codec_type"] == "audio" for s in streams)
        assert has_audio

    def test_mix_audio_creates_parent_dirs(self, tmp_path: Path) -> None:
        video = make_clip(tmp_path / "video.mp4", "blue", duration=2, audio=False)
        audio = _make_silent_audio(tmp_path / "audio.mp3")
        output = tmp_path / "sub" / "dir" / "mixed.mp4"

        composer = VideoComposer()
        result = composer.mix_audio(video, audio, output)
        assert result == output
        assert output.exists()


@requires_ffmpeg
class TestBurnSubtitles:
    def test_burn_subtitles_produces_output(self, tmp_path: Path) -> None:
        video = make_clip(tmp_path / "video.mp4", "red", duration=2)
        ass_file = tmp_path / "test.ass"
        ass_file.write_text(
            "[Script Info]\nTitle: Test\nScriptType: v4.00+\n"
            "PlayResX: 1080\nPlayResY: 1920\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, "
            "SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Default,Arial,24,&H00FFFFFF,&H00FFFFFF,&H00000000,"
            "&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,0,0,40,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, "
            "MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,Hello world\n",
            encoding="utf-8",
        )
        output = tmp_path / "burned.mp4"

        composer = VideoComposer()
        result = composer.burn_subtitles(video, ass_file, output)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0
