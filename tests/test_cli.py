"""Tests for src/cli.py helper functions."""
from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock

from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.transitions import TransitionType
from src.cli import build_parser, cmd_render, cmd_test_ffmpeg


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


# ---------------------------------------------------------------------------
# cmd_render validation
# ---------------------------------------------------------------------------


def test_render_clip_not_found(capsys):
    parser = build_parser()
    args = parser.parse_args(["render", "--script", "test text", "--clips", "/no/such/file.mp4"])
    with pytest.raises(SystemExit) as exc_info:
        cmd_render(args)
    assert exc_info.value.code == 1
    assert "not found" in capsys.readouterr().err


def test_render_invalid_style(capsys):
    parser = build_parser()
    args = parser.parse_args(["render", "--script", "test", "--clips", __file__, "--style", "nope"])
    with pytest.raises(SystemExit) as exc_info:
        cmd_render(args)
    assert exc_info.value.code == 1
    assert "unknown style" in capsys.readouterr().err


def test_render_invalid_transition(capsys):
    parser = build_parser()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__, "--transition", "nope",
    ])
    with pytest.raises(SystemExit) as exc_info:
        cmd_render(args)
    assert exc_info.value.code == 1
    assert "unknown transition" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# cmd_test_ffmpeg
# ---------------------------------------------------------------------------


def test_test_ffmpeg_all_pass(capsys, tmp_path):
    """Mock all subprocess calls to simulate passing checks."""
    ffmpeg_version = MagicMock(returncode=0, stdout="ffmpeg version 7.1.0 Copyright (c) the FFmpeg developers")
    ffprobe_version = MagicMock(returncode=0, stdout="ffprobe version 7.1.0 Copyright (c) the FFmpeg developers")
    success = MagicMock(returncode=0, stdout="", stderr="")

    with patch("src.cli.subprocess.run", side_effect=[ffmpeg_version, ffprobe_version, success, success]):
        with patch("src.cli.tempfile.TemporaryDirectory") as mock_tmp:
            mock_tmp.return_value.__enter__ = lambda s: str(tmp_path)
            mock_tmp.return_value.__exit__ = MagicMock(return_value=False)
            cmd_test_ffmpeg()

    output = capsys.readouterr().out
    assert "ffmpeg: OK" in output
    assert "ffprobe: OK" in output
    assert "libass: OK" in output
    assert "All checks passed" in output


# ---------------------------------------------------------------------------
# --keep-clip-audio flag
# ---------------------------------------------------------------------------


def test_keep_clip_audio_flag():
    """--keep-clip-audio flag is parsed as True."""
    parser = build_parser()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__,
        "--transition", "fade", "--keep-clip-audio",
    ])
    assert args.keep_clip_audio is True


def test_keep_clip_audio_default():
    """--keep-clip-audio defaults to False."""
    parser = build_parser()
    args = parser.parse_args(["render", "--script", "test", "--clips", __file__])
    assert args.keep_clip_audio is False


# ---------------------------------------------------------------------------
# Multi-file --transition-audio
# ---------------------------------------------------------------------------


def test_transition_audio_multi_files(tmp_path):
    """Multiple --transition-audio files are accepted."""
    sfx1 = tmp_path / "sfx1.mp3"
    sfx2 = tmp_path / "sfx2.mp3"
    sfx1.touch()
    sfx2.touch()
    parser = build_parser()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__, __file__, __file__,
        "--transition", "fade",
        "--transition-audio", str(sfx1), str(sfx2),
    ])
    assert len(args.transition_audio) == 2


def test_transition_audio_count_mismatch(capsys, tmp_path):
    """Wrong number of SFX files → error, exit 1."""
    sfx1 = tmp_path / "sfx1.mp3"
    sfx2 = tmp_path / "sfx2.mp3"
    sfx3 = tmp_path / "sfx3.mp3"
    sfx1.touch()
    sfx2.touch()
    sfx3.touch()
    parser = build_parser()
    # 3 clips = 2 transitions, but 3 SFX files → mismatch
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__, __file__, __file__,
        "--transition", "fade",
        "--transition-audio", str(sfx1), str(sfx2), str(sfx3),
    ])
    with pytest.raises(SystemExit) as exc_info:
        cmd_render(args)
    assert exc_info.value.code == 1
    assert "transition audio count" in capsys.readouterr().err


def test_keep_clip_audio_without_transition(capsys):
    """--keep-clip-audio without --transition → flag parsed but validation handles it."""
    parser = build_parser()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__,
        "--keep-clip-audio",
    ])
    assert args.keep_clip_audio is True
    assert args.transition is None


# ---------------------------------------------------------------------------
# TestIngestParser
# ---------------------------------------------------------------------------


class TestIngestParser:
    def test_ingest_file_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "file", "video.mp4"])
        assert args.command == "assets"
        assert args.assets_command == "ingest"
        assert args.ingest_command == "file"
        assert args.path == "video.mp4"
        assert args.scene_type is None
        assert args.tags is None
        assert args.threshold == 27.0
        assert args.source is None
        assert args.verbose is False

    def test_ingest_file_all_options(self):
        parser = build_parser()
        args = parser.parse_args([
            "assets", "ingest", "file", "video.mp4",
            "--scene-type", "product",
            "--tags", "beauty", "skincare",
            "--threshold", "20.0",
            "--source", "stock_footage",
            "--verbose",
        ])
        assert args.scene_type == "product"
        assert args.tags == ["beauty", "skincare"]
        assert args.threshold == 20.0
        assert args.source == "stock_footage"
        assert args.verbose is True

    def test_ingest_directory_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "directory", "./videos"])
        assert args.ingest_command == "directory"
        assert args.path == "./videos"
        assert args.recursive is False

    def test_ingest_directory_recursive(self):
        parser = build_parser()
        args = parser.parse_args([
            "assets", "ingest", "directory", "./videos", "--recursive",
        ])
        assert args.recursive is True

    def test_ingest_precut_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "precut", "./clips"])
        assert args.ingest_command == "precut"
        assert args.path == "./clips"
        assert args.tags is None
        assert args.source is None

    def test_ingest_reingest(self):
        parser = build_parser()
        args = parser.parse_args([
            "assets", "ingest", "reingest",
            "550e8400-e29b-41d4-a716-446655440000",
            "--threshold", "15.0",
        ])
        assert args.ingest_command == "reingest"
        assert args.source_video_id == "550e8400-e29b-41d4-a716-446655440000"
        assert args.threshold == 15.0
