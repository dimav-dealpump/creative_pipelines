# Ingest CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose AssetIngestor methods via `assets ingest` CLI subcommands (file, directory, precut, reingest).

**Architecture:** Add parser args and 4 command handlers to `src/cli.py`. Each handler creates DB+EmbeddingService+Ingestor, calls `database.migrate()`, runs the operation, prints summary, closes DB in `finally`. Follows the existing `cmd_assets_stats` pattern.

**Tech Stack:** argparse, existing AssetIngestor/AssetDatabase/EmbeddingService

**Spec:** `docs/superpowers/specs/2026-03-24-ingest-cli-design.md`

---

### Task 1: Parser — Add `assets ingest` Subcommands

**Files:**
- Modify: `src/cli.py:243-248` (assets parser section)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing parser tests**

Add to `tests/test_cli.py`:

```python
from src.cli import build_parser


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py::TestIngestParser -v`
Expected: FAIL

- [ ] **Step 3: Implement parser changes**

In `src/cli.py`, replace the `assets` parser section (around line 243-248) with:

```python
    # -- assets subcommand ---------------------------------------------------
    assets_parser = subparsers.add_parser("assets", help="Asset library management.")
    assets_sub = assets_parser.add_subparsers(dest="assets_command", metavar="SUBCOMMAND")
    assets_sub.required = True
    assets_sub.add_parser("stats", help="Show asset library statistics.")

    # -- assets ingest subcommand --------------------------------------------
    ingest_parser = assets_sub.add_parser("ingest", help="Ingest video assets.")
    ingest_sub = ingest_parser.add_subparsers(dest="ingest_command", metavar="SUBCOMMAND")
    ingest_sub.required = True

    # assets ingest file
    ingest_file_parser = ingest_sub.add_parser("file", help="Ingest a single video file.")
    ingest_file_parser.add_argument("path", help="Path to video file.")
    ingest_file_parser.add_argument("--scene-type", default=None, help="Scene type label.")
    ingest_file_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    ingest_file_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    ingest_file_parser.add_argument("--source", default=None, help="Source attribution.")
    ingest_file_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # assets ingest directory
    ingest_dir_parser = ingest_sub.add_parser("directory", help="Ingest all videos in a directory.")
    ingest_dir_parser.add_argument("path", help="Path to directory.")
    ingest_dir_parser.add_argument("--recursive", action="store_true", default=False, help="Recurse into subdirectories.")
    ingest_dir_parser.add_argument("--scene-type", default=None, help="Scene type label.")
    ingest_dir_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    ingest_dir_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    ingest_dir_parser.add_argument("--source", default=None, help="Source attribution.")
    ingest_dir_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # assets ingest precut
    ingest_precut_parser = ingest_sub.add_parser("precut", help="Ingest pre-cut clips (no scene detection).")
    ingest_precut_parser.add_argument("path", help="Path to directory of clips.")
    ingest_precut_parser.add_argument("--tags", nargs="+", default=None, help="Tags for clips.")
    ingest_precut_parser.add_argument("--source", default=None, help="Source attribution.")
    ingest_precut_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # assets ingest reingest
    ingest_reingest_parser = ingest_sub.add_parser("reingest", help="Re-ingest a source video with new threshold.")
    ingest_reingest_parser.add_argument("source_video_id", help="UUID of the source video.")
    ingest_reingest_parser.add_argument("--threshold", type=float, default=27.0, help="New scene detection threshold (default: %(default)s).")
    ingest_reingest_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py::TestIngestParser -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/cli.py tests/test_cli.py
git commit -m "feat(cli): add assets ingest parser with file/directory/precut/reingest subcommands"
```

---

### Task 2: Command Handler — `cmd_ingest_file`

**Files:**
- Modify: `src/cli.py` (add handler + dispatch)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_cli.py`:

```python
import uuid
from unittest.mock import MagicMock, patch


class TestCmdIngestFile:
    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_ingest_file_happy_path(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, tmp_path, capsys):
        # Create a fake video file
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
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py::TestCmdIngestFile -v`
Expected: FAIL (cmd_ingest_file not defined)

- [ ] **Step 3: Implement `cmd_ingest_file`**

Add to `src/cli.py` (before `main()`):

```python
def cmd_ingest_file(args: argparse.Namespace) -> None:
    """Ingest a single video file."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    path = Path(args.path)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)

        result = ingestor.ingest_file(
            path,
            scene_type=args.scene_type,
            tags=args.tags,
            source=args.source,
            scene_threshold=args.threshold,
        )

        if result.skipped:
            print(f"Skipped (already ingested): {path.name}")
            print(f"  Source video ID: {result.source_video_id}")
        else:
            print(f"Ingested: {path.name}")
            print(f"  Source video ID: {result.source_video_id}")
            print(f"  Scenes detected: {result.scene_count}")
            if result.asset_ids:
                ids_str = ", ".join(str(a) for a in result.asset_ids)
                print(f"  Asset IDs: {ids_str}")
    finally:
        try:
            database.close()
        except Exception:
            pass
```

Also add `import logging` at the top of `cli.py` (if not already present).

Update the dispatch in `main()` (around line 554):

```python
    elif args.command == "assets":
        if args.assets_command == "stats":
            cmd_assets_stats()
        elif args.assets_command == "ingest":
            if args.ingest_command == "file":
                cmd_ingest_file(args)
```

**NOTE:** Tests use `@patch("src.assets.database.AssetDatabase")` etc. — patching at the source module, since imports are local (inside the function body).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py::TestCmdIngestFile -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/cli.py tests/test_cli.py
git commit -m "feat(cli): add cmd_ingest_file handler"
```

---

### Task 3: Command Handlers — `cmd_ingest_directory`, `cmd_ingest_precut`, `cmd_ingest_reingest`

**Files:**
- Modify: `src/cli.py` (add 3 handlers + dispatch)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_cli.py`:

```python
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
        )
        mock_db.close.assert_called_once()

        output = capsys.readouterr().out
        assert "1" in output  # 1 ingested (not skipped)
        assert "5" in output  # 5 total scenes

    def test_ingest_directory_missing_path(self, capsys):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "directory", "/nonexistent/dir"])

        from src.cli import cmd_ingest_directory
        with pytest.raises(SystemExit):
            cmd_ingest_directory(args)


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
        )
        mock_db.close.assert_called_once()

        output = capsys.readouterr().out
        assert "5" in output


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
        assert "8" in output

    def test_reingest_invalid_uuid(self, capsys):
        parser = build_parser()
        args = parser.parse_args(["assets", "ingest", "reingest", "not-a-uuid"])

        from src.cli import cmd_ingest_reingest
        with pytest.raises(SystemExit):
            cmd_ingest_reingest(args)

        err = capsys.readouterr().err
        assert "Invalid" in err or "invalid" in err
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py::TestCmdIngestDirectory tests/test_cli.py::TestCmdIngestPrecut tests/test_cli.py::TestCmdIngestReingest -v`
Expected: FAIL

- [ ] **Step 3: Implement the three handlers**

Add to `src/cli.py` (after `cmd_ingest_file`, before `main()`):

```python
def cmd_ingest_directory(args: argparse.Namespace) -> None:
    """Ingest all video files in a directory."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    path = Path(args.path)
    if not path.is_dir():
        print(f"Error: directory not found: {path}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)

        results = ingestor.ingest_directory(
            path,
            recursive=args.recursive,
            scene_type=args.scene_type,
            tags=args.tags,
            source=args.source,
            scene_threshold=args.threshold,
        )

        total_scenes = sum(r.scene_count for r in results)
        skipped = sum(1 for r in results if r.skipped)
        ingested = len(results) - skipped
        print(f"Ingested {ingested}/{len(results)} files ({total_scenes} scenes, {skipped} skipped)")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_ingest_precut(args: argparse.Namespace) -> None:
    """Ingest pre-cut clips (no scene detection)."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    path = Path(args.path)
    if not path.is_dir():
        print(f"Error: directory not found: {path}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)

        asset_ids = ingestor.ingest_precut_clips(
            path,
            source=args.source,
            tags=args.tags,
        )

        print(f"Ingested {len(asset_ids)} pre-cut clips from {path}")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_ingest_reingest(args: argparse.Namespace) -> None:
    """Re-ingest a source video with a new scene detection threshold."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    import uuid as uuid_mod
    try:
        source_id = uuid_mod.UUID(args.source_video_id)
    except ValueError:
        print(f"Error: Invalid UUID: {args.source_video_id}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)

        result = ingestor.reingest_source(
            source_id,
            scene_threshold=args.threshold,
        )

        print(f"Re-ingested: source {result.source_video_id}")
        print(f"  Scenes detected: {result.scene_count}")
        if result.asset_ids:
            ids_str = ", ".join(str(a) for a in result.asset_ids)
            print(f"  Asset IDs: {ids_str}")
    finally:
        try:
            database.close()
        except Exception:
            pass
```

Update dispatch in `main()`:

```python
    elif args.command == "assets":
        if args.assets_command == "stats":
            cmd_assets_stats()
        elif args.assets_command == "ingest":
            if args.ingest_command == "file":
                cmd_ingest_file(args)
            elif args.ingest_command == "directory":
                cmd_ingest_directory(args)
            elif args.ingest_command == "precut":
                cmd_ingest_precut(args)
            elif args.ingest_command == "reingest":
                cmd_ingest_reingest(args)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: All PASS (existing + new)

- [ ] **Step 5: Commit**

```bash
git add src/cli.py tests/test_cli.py
git commit -m "feat(cli): add directory/precut/reingest ingest handlers"
```

---

### Task 4: Full Test Suite Verification

**Files:** None (verification only)

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -v`
Expected: All tests PASS (~290+ tests)

- [ ] **Step 2: Verify CLI help output**

Run: `python -m src.cli assets ingest --help`
Expected: Shows file, directory, precut, reingest subcommands

Run: `python -m src.cli assets ingest file --help`
Expected: Shows --scene-type, --tags, --threshold, --source, --verbose options

- [ ] **Step 3: Commit (if any fixes needed)**

Only if fixes were needed.
