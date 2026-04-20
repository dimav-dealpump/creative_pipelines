"""Tests for src/cli.py helper functions."""
from __future__ import annotations

import uuid

import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path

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


# ---------------------------------------------------------------------------
# TestCmdIngestFile
# ---------------------------------------------------------------------------


class TestCmdIngestFile:
    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_ingest_file_happy_path(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, tmp_path, capsys):
        video = tmp_path / "test.mp4"
        video.touch()

        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor

        result = MagicMock()
        result.source_video_id = uuid.UUID("550e8400-e29b-41d4-a716-446655440000")
        result.scene_count = 3
        result.asset_ids = [uuid.uuid4(), uuid.uuid4(), uuid.uuid4()]
        result.skipped = False
        mock_ingestor.ingest_file.return_value = result

        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "file", str(video)])

        from src.cli import cmd_ingest_file
        cmd_ingest_file(args)

        mock_db.migrate.assert_called_once()
        mock_ingestor.ingest_file.assert_called_once_with(
            Path(str(video)),
            scene_type=None,
            tags=None,
            source=None,
            scene_threshold=27.0,
            max_scene_duration=5.0, min_scene_duration=1.0,
        )
        mock_db.close.assert_called_once()

        output = capsys.readouterr().out
        assert "Ingested:" in output
        assert "Scenes detected: 3" in output

    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_ingest_file_skipped(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, tmp_path, capsys):
        video = tmp_path / "test.mp4"
        video.touch()

        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor

        result = MagicMock()
        result.skipped = True
        result.source_video_id = uuid.UUID("550e8400-e29b-41d4-a716-446655440000")
        mock_ingestor.ingest_file.return_value = result

        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "file", str(video)])

        from src.cli import cmd_ingest_file
        cmd_ingest_file(args)

        output = capsys.readouterr().out
        assert "Skipped" in output

    def test_ingest_file_missing_path(self, capsys):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "file", "/nonexistent/video.mp4"])

        from src.cli import cmd_ingest_file
        with pytest.raises(SystemExit):
            cmd_ingest_file(args)

        err = capsys.readouterr().err
        assert "not found" in err

    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_ingest_file_with_options(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, tmp_path):
        video = tmp_path / "test.mp4"
        video.touch()

        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor

        result = MagicMock()
        result.skipped = False
        result.source_video_id = uuid.uuid4()
        result.scene_count = 1
        result.asset_ids = [uuid.uuid4()]
        mock_ingestor.ingest_file.return_value = result

        parser = build_parser()
        args = parser.parse_args([
            "assets", "ingest", "file", str(video),
            "--scene-type", "product",
            "--tags", "beauty",
            "--threshold", "20.0",
            "--source", "stock",
        ])

        from src.cli import cmd_ingest_file
        cmd_ingest_file(args)

        mock_ingestor.ingest_file.assert_called_once_with(
            Path(str(video)),
            scene_type="product",
            tags=["beauty"],
            source="stock",
            scene_threshold=20.0,
            max_scene_duration=5.0, min_scene_duration=1.0,
        )


# ---------------------------------------------------------------------------
# TestCmdIngestDirectory
# ---------------------------------------------------------------------------


class TestCmdIngestDirectory:
    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_ingest_directory_happy_path(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, tmp_path, capsys):
        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor

        r1 = MagicMock(scene_count=3, skipped=False)
        r2 = MagicMock(scene_count=2, skipped=True)
        mock_ingestor.ingest_directory.return_value = [r1, r2]

        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "directory", str(tmp_path), "--recursive"])

        from src.cli import cmd_ingest_directory
        cmd_ingest_directory(args)

        mock_db.migrate.assert_called_once()
        mock_ingestor.ingest_directory.assert_called_once_with(
            Path(str(tmp_path)),
            recursive=True,
            scene_type=None,
            tags=None,
            source=None,
            scene_threshold=27.0,
            max_scene_duration=5.0, min_scene_duration=1.0,
        )
        mock_db.close.assert_called_once()

        output = capsys.readouterr().out
        assert "Ingested 1 files" in output
        assert "5 scenes" in output
        assert "1 skipped" in output

    def test_ingest_directory_missing_path(self, capsys):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "directory", "/nonexistent/dir"])

        from src.cli import cmd_ingest_directory
        with pytest.raises(SystemExit):
            cmd_ingest_directory(args)


# ---------------------------------------------------------------------------
# TestCmdIngestPrecut
# ---------------------------------------------------------------------------


class TestCmdIngestPrecut:
    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_ingest_precut_happy_path(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, tmp_path, capsys):
        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor

        mock_ingestor.ingest_precut_clips.return_value = [uuid.uuid4() for _ in range(5)]

        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "precut", str(tmp_path), "--tags", "stock"])

        from src.cli import cmd_ingest_precut
        cmd_ingest_precut(args)

        mock_db.migrate.assert_called_once()
        mock_ingestor.ingest_precut_clips.assert_called_once_with(
            Path(str(tmp_path)),
            source=None,
            tags=["stock"],
            max_scene_duration=5.0, min_scene_duration=1.0,
        )
        mock_db.close.assert_called_once()

        output = capsys.readouterr().out
        assert "5 pre-cut clips" in output


# ---------------------------------------------------------------------------
# TestCmdIngestReingest
# ---------------------------------------------------------------------------


class TestCmdIngestReingest:
    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_reingest_happy_path(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, capsys):
        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor

        result = MagicMock()
        result.source_video_id = uuid.UUID("550e8400-e29b-41d4-a716-446655440000")
        result.scene_count = 8
        result.skipped = False
        result.asset_ids = [uuid.uuid4() for _ in range(8)]
        mock_ingestor.reingest_source.return_value = result

        vid = "550e8400-e29b-41d4-a716-446655440000"
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "reingest", vid, "--threshold", "15.0"])

        from src.cli import cmd_ingest_reingest
        cmd_ingest_reingest(args)

        mock_db.migrate.assert_called_once()
        mock_ingestor.reingest_source.assert_called_once_with(
            uuid.UUID(vid),
            scene_threshold=15.0,
        )
        mock_db.close.assert_called_once()

        output = capsys.readouterr().out
        assert "Scenes detected: 8" in output

    def test_reingest_invalid_uuid(self, capsys):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "reingest", "not-a-uuid"])

        from src.cli import cmd_ingest_reingest
        with pytest.raises(SystemExit):
            cmd_ingest_reingest(args)

        err = capsys.readouterr().err
        assert "Invalid" in err or "invalid" in err


# ---------------------------------------------------------------------------
# TestIngestErrorPaths
# ---------------------------------------------------------------------------


class TestIngestErrorPaths:
    def test_ingest_file_directory_path_rejected(self, tmp_path, capsys):
        """Passing a directory to 'ingest file' should fail."""
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "file", str(tmp_path)])

        from src.cli import cmd_ingest_file
        with pytest.raises(SystemExit):
            cmd_ingest_file(args)

        err = capsys.readouterr().err
        assert "not found" in err

    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_ingest_file_exception_closes_db(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, tmp_path, capsys):
        """DB is closed even when ingestor raises."""
        video = tmp_path / "test.mp4"
        video.touch()

        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor
        mock_ingestor.ingest_file.side_effect = RuntimeError("ffprobe failed")

        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "file", str(video)])

        from src.cli import cmd_ingest_file
        with pytest.raises(SystemExit):
            cmd_ingest_file(args)

        mock_db.close.assert_called_once()
        err = capsys.readouterr().err
        assert "ffprobe failed" in err

    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_reingest_exception_closes_db(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, capsys):
        """DB is closed even when reingest raises."""
        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_ingestor = MagicMock()
        mock_ingestor_cls.return_value = mock_ingestor
        mock_ingestor.reingest_source.side_effect = ValueError("Source video not found")

        vid = "550e8400-e29b-41d4-a716-446655440000"
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "reingest", vid])

        from src.cli import cmd_ingest_reingest
        with pytest.raises(SystemExit):
            cmd_ingest_reingest(args)

        mock_db.close.assert_called_once()
        err = capsys.readouterr().err
        assert "Source video not found" in err


class TestTagsParsing:
    def test_tags_parsed_from_comma_separated(self):
        parser = build_parser()
        args = parser.parse_args(["generate", "--brief", "test brief", "--tags", "fashion,beauty,lifestyle_outdoor"])
        assert args.tags == "fashion,beauty,lifestyle_outdoor"

    def test_tags_default_none(self):
        parser = build_parser()
        args = parser.parse_args(["generate", "--brief", "test brief"])
        assert args.tags is None


class TestMainDispatch:
    """main() must route top-level subcommands to their handler."""

    @patch("src.cli.cmd_backfill_faces")
    def test_main_dispatches_backfill_faces(self, mock_cmd):
        from src.cli import main
        with patch("sys.argv", ["src.cli", "backfill-faces"]):
            main()
        mock_cmd.assert_called_once()

    @patch("src.cli.cmd_backfill_keyframes")
    def test_main_dispatches_backfill_keyframes(self, mock_cmd):
        from src.cli import main
        with patch("sys.argv", ["src.cli", "backfill-keyframes"]):
            main()
        mock_cmd.assert_called_once()

    @patch("src.cli.cmd_prune_orphaned")
    def test_main_dispatches_prune_orphaned(self, mock_cmd):
        from src.cli import main
        with patch("sys.argv", ["src.cli", "prune-orphaned"]):
            main()
        mock_cmd.assert_called_once()


class TestPruneOrphanedDryRun:
    """prune-orphaned must report orphans and, by default, not mutate."""

    @patch("src.assets.database.AssetDatabase")
    def test_dry_run_reports_orphans_and_does_not_delete(
        self, mock_db_cls, tmp_path, capsys,
    ):
        import uuid as _uuid
        # Assets dir with ONE real scene file; DB will claim two assets.
        assets_dir = tmp_path / "assets"
        (assets_dir / "scenes").mkdir(parents=True)
        real_scene = assets_dir / "scenes" / "real_scene_000.mp4"
        real_scene.write_bytes(b"x")

        real_id = _uuid.uuid4()
        ghost_id = _uuid.uuid4()
        sv_ghost_id = _uuid.uuid4()

        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_db.list_all_asset_refs.return_value = [
            (real_id, "assets/scenes/real_scene_000.mp4", "real_scene_000.mp4"),
            (ghost_id, "assets/scenes/ghost_scene_000.mp4", "ghost_scene_000.mp4"),
        ]
        mock_db.list_all_source_video_refs.return_value = [
            (sv_ghost_id, "assets/originals/gone.mp4", "gone.mp4"),
        ]

        from src.cli import cmd_prune_orphaned
        from src.config import settings
        parser = build_parser()
        args = parser.parse_args(["prune-orphaned"])

        with patch.object(settings, "assets_dir", str(assets_dir)):
            cmd_prune_orphaned(args)

        out = capsys.readouterr().out
        assert "1" in out and "ghost_scene_000.mp4" in out
        assert "gone.mp4" in out
        assert "DRY RUN" in out
        mock_db.delete_assets_bulk.assert_not_called()
        mock_db.delete_source_videos_bulk.assert_not_called()

    @patch("src.assets.database.AssetDatabase")
    def test_execute_deletes_orphan_ids(self, mock_db_cls, tmp_path, capsys):
        import uuid as _uuid
        assets_dir = tmp_path / "assets"
        (assets_dir / "scenes").mkdir(parents=True)

        ghost_id = _uuid.uuid4()
        sv_ghost_id = _uuid.uuid4()

        mock_db = MagicMock()
        mock_db_cls.return_value = mock_db
        mock_db.list_all_asset_refs.return_value = [
            (ghost_id, "assets/scenes/ghost.mp4", "ghost.mp4"),
        ]
        mock_db.list_all_source_video_refs.return_value = [
            (sv_ghost_id, "assets/originals/gone.mp4", "gone.mp4"),
        ]
        mock_db.delete_assets_bulk.return_value = 1
        mock_db.delete_source_videos_bulk.return_value = 1

        from src.cli import cmd_prune_orphaned
        from src.config import settings
        parser = build_parser()
        args = parser.parse_args(["prune-orphaned", "--execute"])

        with patch.object(settings, "assets_dir", str(assets_dir)):
            cmd_prune_orphaned(args)

        mock_db.delete_assets_bulk.assert_called_once_with([ghost_id])
        mock_db.delete_source_videos_bulk.assert_called_once_with([sv_ghost_id])
