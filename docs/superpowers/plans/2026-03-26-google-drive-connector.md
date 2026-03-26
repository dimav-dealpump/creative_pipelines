# Google Drive Connector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Google Drive as the primary asset source — download videos to temp, scene-detect + embed, store only scene clips locally.

**Architecture:** New `DriveConnector` class wraps Drive v3 API (auth, list, download). `AssetIngestor` gets three new methods that use it. Database schema extended additively (6 nullable Drive columns on `source_videos`). CLI gets `drive` subcommand group. No Streamlit UI changes beyond a status note.

**Tech Stack:** google-api-python-client, google-auth-httplib2, google-auth-oauthlib, PostgreSQL (pgvector), PySceneDetect, SigLIP embeddings

**Spec:** `docs/superpowers/specs/2026-03-26-google-drive-connector-design.md`

---

## File Structure

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `src/assets/drive.py` | DriveConnector class, dataclasses, exceptions |
| Modify | `src/assets/database.py` | Add 6 Drive columns, migrate logic, new query methods |
| Modify | `src/assets/ingest.py` | Add ingest_from_drive, ingest_drive_folder, reingest_from_drive |
| Modify | `src/config.py` | Add 5 Google Drive settings fields |
| Modify | `src/cli.py` | Add `drive` subcommand group (auth, ls, folders, ingest, ingest-folder, reingest) |
| Modify | `pyproject.toml` | Add 3 Google Drive dependencies |
| Modify | `.env.example` | Add Drive config vars |
| Modify | `Makefile` | Add drive-auth, drive-ls, drive-ingest targets |
| Modify | `docs/ARCHITECTURE.md` | Add Drive integration section |
| Create | `tests/test_drive.py` | DriveConnector unit tests (mocked API) |
| Modify | `tests/test_ingest.py` | Drive ingestion tests |
| Modify | `tests/test_database.py` | Drive-specific DB method tests |

---

### Task 1: Dependencies and Config

**Files:**
- Modify: `pyproject.toml:9-27`
- Modify: `src/config.py:1-17`
- Modify: `.env.example:1-14`
- Modify: `Makefile:1-36`

- [ ] **Step 1: Add Google Drive dependencies to pyproject.toml**

In `pyproject.toml`, add after the `streamlit` line (line 27):

```toml
google-api-python-client = ">=2.0"
google-auth-httplib2 = ">=0.1"
google-auth-oauthlib = ">=1.0"
```

- [ ] **Step 2: Add config fields to Settings class**

In `src/config.py`, add after `assets_dir` (line 14):

```python
    google_drive_credentials_path: str = "credentials.json"
    google_drive_token_path: str = "token.json"
    google_drive_folder_id: str = ""
    google_drive_temp_dir: str = "/tmp/creative-pipeline"
    google_drive_max_file_size_gb: float = 10.0
```

- [ ] **Step 3: Update .env.example**

Append to `.env.example`:

```
# Google Drive
GOOGLE_DRIVE_CREDENTIALS_PATH=credentials.json
GOOGLE_DRIVE_TOKEN_PATH=token.json
GOOGLE_DRIVE_FOLDER_ID=
GOOGLE_DRIVE_TEMP_DIR=/tmp/creative-pipeline
GOOGLE_DRIVE_MAX_FILE_SIZE_GB=10.0
```

- [ ] **Step 4: Add Makefile targets**

Add after `docker-down` target in `Makefile`:

```makefile
# Google Drive
drive-auth:
	poetry run python -m src drive auth

drive-ls:
	poetry run python -m src drive ls --recursive

drive-ingest:
	poetry run python -m src drive ingest-folder --recursive
```

- [ ] **Step 5: Install dependencies**

Run: `poetry lock --no-update && poetry install`
Expected: resolves without conflict

- [ ] **Step 6: Verify config loads**

Run: `poetry run python -c "from src.config import settings; print(settings.google_drive_credentials_path)"`
Expected: prints `credentials.json`

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml poetry.lock src/config.py .env.example Makefile
git commit -m "feat(drive): add Google Drive dependencies and config fields"
```

---

### Task 2: Database Schema — Drive Columns

**Files:**
- Modify: `src/assets/database.py:34-49` (SourceVideoRecord dataclass)
- Modify: `src/assets/database.py:87-90` (_SOURCE_VIDEO_COLS)
- Modify: `src/assets/database.py:125-195` (migrate)
- Modify: `src/assets/database.py:201-216` (_row_to_source_video)
- Modify: `src/assets/database.py:248-274` (insert_source_video)
- Test: `tests/test_database.py`

- [ ] **Step 1: Write failing tests for new DB methods**

Add to `tests/test_database.py`:

Uses the existing `db` fixture (defined in `tests/test_database.py` lines 67-81) which handles setup, migration, cleanup, and close automatically.

```python
@requires_db
class TestDriveColumns:
    """Tests for Google Drive columns on source_videos."""

    def test_insert_source_video_with_drive_fields(self, db):
        record = SourceVideoRecord(
            file_path="drive://abc123",
            filename="test_video.mp4",
            drive_file_id="abc123",
            drive_folder_id="folder456",
            drive_folder_path="Assets/Raw",
            drive_filename="test_video.mp4",
            drive_size_bytes=1_000_000,
        )
        vid = db.insert_source_video(record)
        fetched = db.get_source_video(vid)
        assert fetched is not None
        assert fetched.drive_file_id == "abc123"
        assert fetched.drive_folder_id == "folder456"
        assert fetched.drive_folder_path == "Assets/Raw"
        assert fetched.drive_filename == "test_video.mp4"
        assert fetched.drive_size_bytes == 1_000_000

    def test_get_source_by_drive_id(self, db):
        record = SourceVideoRecord(
            file_path="drive://def789",
            filename="drive_video.mp4",
            drive_file_id="def789",
        )
        vid = db.insert_source_video(record)
        found = db.get_source_by_drive_id("def789")
        assert found is not None
        assert found.id == vid
        # Not found case
        assert db.get_source_by_drive_id("nonexistent") is None

    def test_list_source_videos_by_folder(self, db):
        r1 = SourceVideoRecord(
            file_path="drive://f1", filename="v1.mp4",
            drive_file_id="f1", drive_folder_id="folderA",
        )
        r2 = SourceVideoRecord(
            file_path="drive://f2", filename="v2.mp4",
            drive_file_id="f2", drive_folder_id="folderA",
        )
        r3 = SourceVideoRecord(
            file_path="drive://f3", filename="v3.mp4",
            drive_file_id="f3", drive_folder_id="folderB",
        )
        db.insert_source_video(r1)
        db.insert_source_video(r2)
        db.insert_source_video(r3)
        folder_a = db.list_source_videos_by_folder("folderA")
        assert len(folder_a) == 2
        assert {v.drive_file_id for v in folder_a} == {"f1", "f2"}
        folder_b = db.list_source_videos_by_folder("folderB")
        assert len(folder_b) == 1

    def test_local_source_has_null_drive_fields(self, db):
        record = SourceVideoRecord(
            file_path="/tmp/local_video.mp4",
            filename="local_video.mp4",
        )
        vid = db.insert_source_video(record)
        fetched = db.get_source_video(vid)
        assert fetched.drive_file_id is None
        assert fetched.drive_folder_id is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `DATABASE_URL=postgresql://localhost:5432/creative_pipeline poetry run pytest tests/test_database.py::TestDriveColumns -v`
Expected: FAIL (SourceVideoRecord does not accept drive_file_id)

- [ ] **Step 3: Update SourceVideoRecord dataclass**

In `src/assets/database.py`, add after `metadata` field (line 49):

```python
    # Drive fields (NULL for local ingestion)
    drive_file_id: str | None = None
    drive_folder_id: str | None = None
    drive_folder_path: str | None = None
    drive_filename: str | None = None
    drive_modified_at: datetime | None = None
    drive_size_bytes: int | None = None
```

- [ ] **Step 4: Update _SOURCE_VIDEO_COLS**

Replace `_SOURCE_VIDEO_COLS` (line 87-90) with:

```python
    _SOURCE_VIDEO_COLS = (
        "id, file_path, filename, duration_seconds, resolution_w, resolution_h, "
        "fps, file_size_bytes, scene_count, scene_threshold, ingested_at, metadata, "
        "drive_file_id, drive_folder_id, drive_folder_path, drive_filename, "
        "drive_modified_at, drive_size_bytes"
    )
```

- [ ] **Step 5: Update migrate() with additive ALTER TABLE logic**

In `migrate()`, add after the `idx_file_hash` index creation (after line 194, before the logger.info):

```python
            # Additive migration: add Drive columns if they don't exist
            _drive_columns = [
                ("drive_file_id", "TEXT UNIQUE"),
                ("drive_folder_id", "TEXT"),
                ("drive_folder_path", "TEXT"),
                ("drive_filename", "TEXT"),
                ("drive_modified_at", "TIMESTAMPTZ"),
                ("drive_size_bytes", "BIGINT"),
            ]
            for col_name, col_type in _drive_columns:
                cur.execute(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_name = 'source_videos' AND column_name = %s;",
                    (col_name,),
                )
                if not cur.fetchone():
                    cur.execute(
                        f"ALTER TABLE source_videos ADD COLUMN {col_name} {col_type};"
                    )
                    logger.info("Added column source_videos.%s", col_name)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_drive_file_id
                ON source_videos (drive_file_id);
            """)
```

Also update the `CREATE TABLE IF NOT EXISTS source_videos` to include the new columns for fresh databases. Add before the closing `);` of the source_videos CREATE TABLE:

```sql
                    drive_file_id TEXT UNIQUE,
                    drive_folder_id TEXT,
                    drive_folder_path TEXT,
                    drive_filename TEXT,
                    drive_modified_at TIMESTAMPTZ,
                    drive_size_bytes BIGINT
```

- [ ] **Step 6: Update _row_to_source_video()**

Replace the method (lines 201-216) to handle 18 columns instead of 12:

```python
    @staticmethod
    def _row_to_source_video(row: tuple) -> SourceVideoRecord:
        return SourceVideoRecord(
            id=uuid.UUID(row[0]) if row[0] and not isinstance(row[0], uuid.UUID) else row[0],
            file_path=row[1],
            filename=row[2],
            duration_seconds=row[3],
            resolution_w=row[4],
            resolution_h=row[5],
            fps=row[6],
            file_size_bytes=row[7],
            scene_count=row[8],
            scene_threshold=row[9],
            ingested_at=row[10],
            metadata=row[11] or {},
            drive_file_id=row[12],
            drive_folder_id=row[13],
            drive_folder_path=row[14],
            drive_filename=row[15],
            drive_modified_at=row[16],
            drive_size_bytes=row[17],
        )
```

- [ ] **Step 7: Update insert_source_video()**

Replace the INSERT statement (lines 252-274) to include Drive columns:

```python
    def insert_source_video(self, record: SourceVideoRecord) -> uuid.UUID:
        """Insert a source video record. Returns the generated UUID."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO source_videos
                    (file_path, filename, duration_seconds, resolution_w, resolution_h,
                     fps, file_size_bytes, scene_count, scene_threshold, metadata,
                     drive_file_id, drive_folder_id, drive_folder_path, drive_filename,
                     drive_modified_at, drive_size_bytes)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    record.file_path,
                    record.filename,
                    record.duration_seconds,
                    record.resolution_w,
                    record.resolution_h,
                    record.fps,
                    record.file_size_bytes,
                    record.scene_count,
                    record.scene_threshold,
                    json.dumps(record.metadata),
                    record.drive_file_id,
                    record.drive_folder_id,
                    record.drive_folder_path,
                    record.drive_filename,
                    record.drive_modified_at,
                    record.drive_size_bytes,
                ),
            )
            row = cur.fetchone()
            return uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0]
```

- [ ] **Step 8: Add new query methods**

Add after `list_source_videos()` (after line 333):

```python
    def get_source_by_drive_id(self, drive_file_id: str) -> SourceVideoRecord | None:
        """Find a source video by Google Drive file ID. Returns None if not found."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._SOURCE_VIDEO_COLS} FROM source_videos "
                "WHERE drive_file_id = %s;",
                (drive_file_id,),
            )
            row = cur.fetchone()
            return self._row_to_source_video(row) if row else None

    def list_source_videos_by_folder(self, drive_folder_id: str) -> list[SourceVideoRecord]:
        """Return all source videos from a specific Google Drive folder."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._SOURCE_VIDEO_COLS} FROM source_videos "
                "WHERE drive_folder_id = %s ORDER BY ingested_at DESC;",
                (drive_folder_id,),
            )
            return [self._row_to_source_video(row) for row in cur.fetchall()]
```

- [ ] **Step 9: Run tests**

Run: `DATABASE_URL=postgresql://localhost:5432/creative_pipeline poetry run pytest tests/test_database.py::TestDriveColumns -v`
Expected: all 4 tests PASS

Run: `DATABASE_URL=postgresql://localhost:5432/creative_pipeline poetry run pytest tests/test_database.py -v`
Expected: all existing tests still PASS (Drive columns are NULL for old records)

- [ ] **Step 10: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "feat(db): add Drive columns to source_videos, additive migration"
```

---

### Task 3: DriveConnector — Exceptions and Dataclasses

**Files:**
- Create: `src/assets/drive.py`
- Test: `tests/test_drive.py`

- [ ] **Step 1: Write tests for dataclasses and exceptions**

Create `tests/test_drive.py`:

```python
"""Tests for src/assets/drive.py — Google Drive connector."""
from __future__ import annotations

from datetime import datetime

from src.assets.drive import (
    DriveAuthError,
    DriveDownloadError,
    DriveFolderInfo,
    DriveNotFoundError,
    DriveQuotaError,
    DriveVideoInfo,
)


class TestDriveDataclasses:
    def test_drive_video_info_fields(self):
        info = DriveVideoInfo(
            file_id="abc123",
            name="test.mp4",
            mime_type="video/mp4",
            size_bytes=1_000_000,
            folder_id="folder1",
            folder_path="Assets/Raw",
            modified_time=datetime(2026, 1, 1),
            already_ingested=False,
        )
        assert info.file_id == "abc123"
        assert info.size_bytes == 1_000_000
        assert info.already_ingested is False

    def test_drive_folder_info_fields(self):
        info = DriveFolderInfo(
            folder_id="folder1",
            name="Raw",
            path="Assets/Raw",
            video_count=5,
            subfolder_count=2,
        )
        assert info.folder_id == "folder1"
        assert info.video_count == 5


class TestDriveExceptions:
    def test_drive_auth_error(self):
        err = DriveAuthError("missing credentials.json")
        assert "credentials.json" in str(err)
        assert isinstance(err, Exception)

    def test_drive_download_error(self):
        err = DriveDownloadError("download failed")
        assert isinstance(err, Exception)

    def test_drive_not_found_error(self):
        err = DriveNotFoundError("file abc not found")
        assert isinstance(err, Exception)

    def test_drive_quota_error(self):
        err = DriveQuotaError("quota exceeded")
        assert isinstance(err, Exception)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_drive.py::TestDriveDataclasses tests/test_drive.py::TestDriveExceptions -v`
Expected: FAIL (module not found)

- [ ] **Step 3: Create src/assets/drive.py with dataclasses and exceptions**

```python
"""Google Drive connector — authentication, listing, and downloading.

Wraps the Google Drive v3 API. Read-only access (drive.readonly scope).
Downloads videos to a temp directory for processing; caller is responsible
for cleanup.
"""
from __future__ import annotations

import io
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.assets.database import AssetDatabase
    from src.config import Settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DriveAuthError(Exception):
    """Raised when Drive authentication fails or credentials are missing."""


class DriveDownloadError(Exception):
    """Raised when a file download fails."""


class DriveNotFoundError(Exception):
    """Raised when a Drive file or folder is not found."""


class DriveQuotaError(Exception):
    """Raised when the Google Drive API quota is exceeded."""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DriveVideoInfo:
    """Metadata for a video file on Google Drive."""

    file_id: str
    name: str
    mime_type: str
    size_bytes: int
    folder_id: str
    folder_path: str
    modified_time: datetime
    already_ingested: bool


@dataclass
class DriveFolderInfo:
    """Metadata for a folder on Google Drive."""

    folder_id: str
    name: str
    path: str
    video_count: int
    subfolder_count: int
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_drive.py::TestDriveDataclasses tests/test_drive.py::TestDriveExceptions -v`
Expected: all 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/assets/drive.py tests/test_drive.py
git commit -m "feat(drive): add DriveConnector dataclasses and exceptions"
```

---

### Task 4: DriveConnector — Authentication

**Files:**
- Modify: `src/assets/drive.py`
- Modify: `tests/test_drive.py`

- [ ] **Step 1: Write failing tests for authentication**

Add to `tests/test_drive.py`:

```python
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.assets.drive import DriveConnector


def _make_connector(tmp_path: Path) -> DriveConnector:
    """Create a DriveConnector with mock config and DB."""
    config = MagicMock()
    config.google_drive_credentials_path = str(tmp_path / "credentials.json")
    config.google_drive_token_path = str(tmp_path / "token.json")
    config.google_drive_folder_id = "root_folder"
    config.google_drive_temp_dir = str(tmp_path / "temp")
    config.google_drive_max_file_size_gb = 10.0
    db = MagicMock()
    return DriveConnector(config=config, db=db)


class TestDriveAuthentication:
    def test_authenticate_creates_service(self, tmp_path):
        connector = _make_connector(tmp_path)
        # Write a fake credentials.json so the path check passes
        creds_path = tmp_path / "credentials.json"
        creds_path.write_text("{}")

        mock_creds = MagicMock()
        mock_creds.valid = True

        with patch("src.assets.drive.Credentials") as mock_creds_class, \
             patch("src.assets.drive.build") as mock_build:
            mock_creds_class.from_authorized_user_file.return_value = mock_creds
            mock_build.return_value = MagicMock()

            # Write a fake token.json
            token_path = tmp_path / "token.json"
            token_path.write_text("{}")

            connector.authenticate()
            assert connector.service is not None
            mock_build.assert_called_once()

    def test_authenticate_raises_without_credentials(self, tmp_path):
        connector = _make_connector(tmp_path)
        # No credentials.json file exists
        with pytest.raises(DriveAuthError, match="credentials.json"):
            connector.authenticate()

    def test_authenticate_refreshes_expired_token(self, tmp_path):
        connector = _make_connector(tmp_path)
        creds_path = tmp_path / "credentials.json"
        creds_path.write_text("{}")
        token_path = tmp_path / "token.json"
        token_path.write_text("{}")

        mock_creds = MagicMock()
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token"

        with patch("src.assets.drive.Credentials") as mock_creds_class, \
             patch("src.assets.drive.build") as mock_build, \
             patch("src.assets.drive.Request") as mock_request:
            mock_creds_class.from_authorized_user_file.return_value = mock_creds
            mock_build.return_value = MagicMock()

            connector.authenticate()
            mock_creds.refresh.assert_called_once()
            assert connector.service is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_drive.py::TestDriveAuthentication -v`
Expected: FAIL (DriveConnector not defined or missing authenticate)

- [ ] **Step 3: Implement DriveConnector.__init__ and authenticate()**

Add to `src/assets/drive.py` after the dataclasses:

```python
# ---------------------------------------------------------------------------
# DriveConnector
# ---------------------------------------------------------------------------

# Lazy imports — only needed when authenticate() is called
_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


class DriveConnector:
    """Google Drive API wrapper — read-only access for video assets."""

    def __init__(self, config: Settings, db: AssetDatabase) -> None:
        self.config = config
        self.db = db
        self.service = None

    def authenticate(self) -> None:
        """Authenticate with Google Drive via OAuth2.

        Loads existing token if valid, refreshes if expired, or runs
        InstalledAppFlow for initial authorization.

        Uses module-level Credentials, build, Request (imported via try/except
        at top of file) so tests can patch them easily.
        """
        creds_path = Path(self.config.google_drive_credentials_path)
        token_path = Path(self.config.google_drive_token_path)

        if not creds_path.exists():
            raise DriveAuthError(
                f"credentials.json not found at {creds_path}. "
                "Download OAuth2 Desktop credentials from Google Cloud Console."
            )

        creds = None
        if token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)
            except Exception:
                logger.warning("Failed to load token.json, will re-authorize")
                creds = None

        if creds and not creds.valid:
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
                # Save refreshed token
                token_path.write_text(creds.to_json())
            else:
                creds = None

        if not creds:
            from google_auth_oauthlib.flow import InstalledAppFlow
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), _SCOPES)
            creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json())

        self.service = build("drive", "v3", credentials=creds)
        logger.info("Google Drive authenticated successfully")
```

Update the imports at the top of the file — the lazy imports (`Credentials`, `build`, `Request`) are done inside `authenticate()` to avoid import errors when google libs aren't configured. But we need to ensure the test patches work. Update the imports in the test to patch the correct location.

Actually, since the imports are inside the method, the patches need to target the module-level names. Let's use a different approach — import at module level but conditionally:

Replace the authenticate method to import from the proper locations and use module-level references for easy patching. Add at the top of `src/assets/drive.py` (after the existing imports):

```python
try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
except ImportError:
    Request = None  # type: ignore[assignment,misc]
    Credentials = None  # type: ignore[assignment,misc]
    build = None  # type: ignore[assignment,misc]
    MediaIoBaseDownload = None  # type: ignore[assignment,misc]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_drive.py::TestDriveAuthentication -v`
Expected: all 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/assets/drive.py tests/test_drive.py
git commit -m "feat(drive): implement DriveConnector authentication"
```

---

### Task 5: DriveConnector — list_videos, list_folders, get_file_info

**Files:**
- Modify: `src/assets/drive.py`
- Modify: `tests/test_drive.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_drive.py`:

```python
class TestDriveListVideos:
    def test_list_videos_filters_by_mime(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.service = MagicMock()
        # Mock files().list() to return a mix of video and non-video files
        mock_files = MagicMock()
        connector.service.files.return_value = mock_files
        mock_files.list.return_value.execute.return_value = {
            "files": [
                {"id": "v1", "name": "clip.mp4", "mimeType": "video/mp4",
                 "size": "1000", "parents": ["folder1"], "modifiedTime": "2026-01-01T00:00:00.000Z"},
                {"id": "d1", "name": "doc.pdf", "mimeType": "application/pdf",
                 "size": "500", "parents": ["folder1"], "modifiedTime": "2026-01-01T00:00:00.000Z"},
                {"id": "v2", "name": "clip.mov", "mimeType": "video/quicktime",
                 "size": "2000", "parents": ["folder1"], "modifiedTime": "2026-01-02T00:00:00.000Z"},
            ],
            "nextPageToken": None,
        }
        # Mock folder path resolution
        connector._resolve_folder_path = MagicMock(return_value="Assets/Raw")
        connector.db.get_source_by_drive_id.return_value = None

        videos = connector.list_videos(folder_id="folder1", recursive=False)
        # The query should only request video/* types, but we test the filter
        assert len(videos) >= 2
        assert all(v.mime_type.startswith("video/") for v in videos)

    def test_list_videos_marks_already_ingested(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.service = MagicMock()
        mock_files = MagicMock()
        connector.service.files.return_value = mock_files
        mock_files.list.return_value.execute.return_value = {
            "files": [
                {"id": "v1", "name": "a.mp4", "mimeType": "video/mp4",
                 "size": "1000", "parents": ["f1"], "modifiedTime": "2026-01-01T00:00:00.000Z"},
                {"id": "v2", "name": "b.mp4", "mimeType": "video/mp4",
                 "size": "2000", "parents": ["f1"], "modifiedTime": "2026-01-01T00:00:00.000Z"},
            ],
            "nextPageToken": None,
        }
        connector._resolve_folder_path = MagicMock(return_value="Assets")
        # v1 is already ingested, v2 is not
        connector.db.get_source_by_drive_id.side_effect = lambda fid: MagicMock() if fid == "v1" else None

        videos = connector.list_videos(folder_id="f1", recursive=False)
        ingested = {v.file_id: v.already_ingested for v in videos}
        assert ingested["v1"] is True
        assert ingested["v2"] is False

    def test_get_file_info(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.service = MagicMock()
        connector.service.files.return_value.get.return_value.execute.return_value = {
            "id": "abc", "name": "test.mp4", "mimeType": "video/mp4",
            "size": "5000", "parents": ["f1"], "modifiedTime": "2026-03-01T12:00:00.000Z",
        }
        connector._resolve_folder_path = MagicMock(return_value="Root")
        connector.db.get_source_by_drive_id.return_value = None

        info = connector.get_file_info("abc")
        assert info.file_id == "abc"
        assert info.name == "test.mp4"
        assert info.size_bytes == 5000


class TestDriveListFolders:
    def test_list_folders_returns_folder_info(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.service = MagicMock()
        mock_files = MagicMock()
        connector.service.files.return_value = mock_files

        # First call: list folders
        mock_files.list.return_value.execute.side_effect = [
            {
                "files": [
                    {"id": "sub1", "name": "Raw", "mimeType": "application/vnd.google-apps.folder",
                     "parents": ["root"]},
                ],
                "nextPageToken": None,
            },
            # Second call: count videos in sub1
            {"files": [{"id": "v1"}, {"id": "v2"}], "nextPageToken": None},
            # Third call: count subfolders in sub1
            {"files": [], "nextPageToken": None},
        ]
        connector._resolve_folder_path = MagicMock(return_value="Assets/Raw")

        folders = connector.list_folders(parent_folder_id="root")
        assert len(folders) == 1
        assert folders[0].name == "Raw"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_drive.py::TestDriveListVideos tests/test_drive.py::TestDriveListFolders -v`
Expected: FAIL

- [ ] **Step 3: Implement list_videos, list_folders, get_file_info, and _resolve_folder_path**

Add to `DriveConnector` class in `src/assets/drive.py`:

```python
    def _ensure_authenticated(self) -> None:
        """Raise if not yet authenticated."""
        if self.service is None:
            raise DriveAuthError("Not authenticated. Call authenticate() first.")

    def _resolve_folder_path(self, folder_id: str) -> str:
        """Build the full folder path by walking parent chain."""
        parts: list[str] = []
        current_id = folder_id
        seen: set[str] = set()
        while current_id and current_id not in seen:
            seen.add(current_id)
            try:
                meta = self.service.files().get(
                    fileId=current_id, fields="id, name, parents"
                ).execute()
            except Exception:
                break
            parts.append(meta.get("name", current_id))
            parents = meta.get("parents", [])
            current_id = parents[0] if parents else None
        parts.reverse()
        return "/".join(parts)

    def _parse_drive_datetime(self, dt_str: str) -> datetime:
        """Parse Google Drive datetime string to datetime object."""
        # Drive API returns ISO 8601 format: 2026-01-01T00:00:00.000Z
        return datetime.fromisoformat(dt_str.replace("Z", "+00:00"))

    def _file_to_video_info(self, file_data: dict, folder_path: str | None = None) -> DriveVideoInfo:
        """Convert a Drive API file dict to DriveVideoInfo."""
        parents = file_data.get("parents", [""])
        fid = parents[0] if parents else ""
        if folder_path is None:
            folder_path = self._resolve_folder_path(fid) if fid else ""
        already_ingested = self.db.get_source_by_drive_id(file_data["id"]) is not None
        return DriveVideoInfo(
            file_id=file_data["id"],
            name=file_data["name"],
            mime_type=file_data.get("mimeType", "video/mp4"),
            size_bytes=int(file_data.get("size", 0)),
            folder_id=fid,
            folder_path=folder_path,
            modified_time=self._parse_drive_datetime(file_data["modifiedTime"]),
            already_ingested=already_ingested,
        )

    def list_videos(
        self,
        folder_id: str | None = None,
        recursive: bool = True,
    ) -> list[DriveVideoInfo]:
        """List video files in a Drive folder.

        If folder_id is None, uses config.google_drive_folder_id.
        If recursive, traverses subfolders.
        """
        self._ensure_authenticated()
        folder_id = folder_id or self.config.google_drive_folder_id
        if not folder_id:
            raise ValueError("No folder_id provided and GOOGLE_DRIVE_FOLDER_ID not set")

        videos: list[DriveVideoInfo] = []
        folders_to_scan = [folder_id]

        while folders_to_scan:
            current_folder = folders_to_scan.pop(0)
            folder_path = self._resolve_folder_path(current_folder)
            page_token = None

            while True:
                query = (
                    f"'{current_folder}' in parents "
                    "and mimeType contains 'video/' "
                    "and trashed = false"
                )
                response = self.service.files().list(
                    q=query,
                    fields="nextPageToken, files(id, name, mimeType, size, parents, modifiedTime)",
                    pageSize=1000,
                    pageToken=page_token,
                ).execute()

                for f in response.get("files", []):
                    videos.append(self._file_to_video_info(f, folder_path=folder_path))

                page_token = response.get("nextPageToken")
                if not page_token:
                    break

            if recursive:
                # Find subfolders
                sub_token = None
                while True:
                    sub_query = (
                        f"'{current_folder}' in parents "
                        "and mimeType = 'application/vnd.google-apps.folder' "
                        "and trashed = false"
                    )
                    sub_response = self.service.files().list(
                        q=sub_query,
                        fields="nextPageToken, files(id)",
                        pageSize=1000,
                        pageToken=sub_token,
                    ).execute()
                    for f in sub_response.get("files", []):
                        folders_to_scan.append(f["id"])
                    sub_token = sub_response.get("nextPageToken")
                    if not sub_token:
                        break

        logger.info("Found %d video(s) in Drive folder %s", len(videos), folder_id)
        return videos

    def list_folders(self, parent_folder_id: str | None = None) -> list[DriveFolderInfo]:
        """List subfolders in a Drive folder with video/subfolder counts."""
        self._ensure_authenticated()
        parent_folder_id = parent_folder_id or self.config.google_drive_folder_id
        if not parent_folder_id:
            raise ValueError("No folder_id provided and GOOGLE_DRIVE_FOLDER_ID not set")

        query = (
            f"'{parent_folder_id}' in parents "
            "and mimeType = 'application/vnd.google-apps.folder' "
            "and trashed = false"
        )
        response = self.service.files().list(
            q=query,
            fields="files(id, name, parents)",
            pageSize=1000,
        ).execute()

        folders: list[DriveFolderInfo] = []
        for f in response.get("files", []):
            folder_path = self._resolve_folder_path(f["id"])

            # Count videos in this folder
            vid_resp = self.service.files().list(
                q=f"'{f['id']}' in parents and mimeType contains 'video/' and trashed = false",
                fields="files(id)",
                pageSize=1000,
            ).execute()
            video_count = len(vid_resp.get("files", []))

            # Count subfolders
            sub_resp = self.service.files().list(
                q=f"'{f['id']}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
                fields="files(id)",
                pageSize=1000,
            ).execute()
            subfolder_count = len(sub_resp.get("files", []))

            folders.append(DriveFolderInfo(
                folder_id=f["id"],
                name=f["name"],
                path=folder_path,
                video_count=video_count,
                subfolder_count=subfolder_count,
            ))

        return folders

    def get_file_info(self, file_id: str) -> DriveVideoInfo:
        """Get metadata for a single Drive file (no download)."""
        self._ensure_authenticated()
        file_data = self.service.files().get(
            fileId=file_id,
            fields="id, name, mimeType, size, parents, modifiedTime",
        ).execute()
        return self._file_to_video_info(file_data)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_drive.py::TestDriveListVideos tests/test_drive.py::TestDriveListFolders -v`
Expected: all tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/assets/drive.py tests/test_drive.py
git commit -m "feat(drive): implement list_videos, list_folders, get_file_info"
```

---

### Task 6: DriveConnector — download_to_temp

**Files:**
- Modify: `src/assets/drive.py`
- Modify: `tests/test_drive.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_drive.py`:

```python
class TestDriveDownload:
    def test_download_to_temp_creates_file(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.service = MagicMock()

        # Mock get() for file size check
        connector.service.files.return_value.get.return_value.execute.return_value = {
            "id": "v1", "name": "clip.mp4", "size": "1000",
        }

        # Mock MediaIoBaseDownload
        with patch("src.assets.drive.MediaIoBaseDownload") as mock_dl_class:
            mock_dl = MagicMock()
            mock_dl_class.return_value = mock_dl
            # Simulate: first chunk not done, second chunk done
            mock_dl.next_chunk.side_effect = [
                (MagicMock(progress=MagicMock(return_value=0.5)), False),
                (MagicMock(progress=MagicMock(return_value=1.0)), True),
            ]

            result_path = connector.download_to_temp("v1", filename="clip.mp4")
            assert result_path.exists()
            assert result_path.name == "clip.mp4"
            assert result_path.parent.parent == Path(connector.config.google_drive_temp_dir)
            # Cleanup
            import shutil
            shutil.rmtree(result_path.parent)

    def test_download_rejects_oversized_file(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.config.google_drive_max_file_size_gb = 0.001  # ~1MB limit
        connector.service = MagicMock()

        # File is 2GB — exceeds limit
        connector.service.files.return_value.get.return_value.execute.return_value = {
            "id": "big", "name": "huge.mp4", "size": str(2 * 1024**3),
        }

        with pytest.raises(DriveDownloadError, match="exceeds"):
            connector.download_to_temp("big")

    def test_download_cleans_up_on_error(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.service = MagicMock()

        connector.service.files.return_value.get.return_value.execute.return_value = {
            "id": "v1", "name": "clip.mp4", "size": "1000",
        }

        with patch("src.assets.drive.MediaIoBaseDownload") as mock_dl_class:
            mock_dl = MagicMock()
            mock_dl_class.return_value = mock_dl
            mock_dl.next_chunk.side_effect = Exception("Network error")

            with pytest.raises(DriveDownloadError):
                connector.download_to_temp("v1")

        # Verify temp dir was cleaned up
        temp_dir = Path(connector.config.google_drive_temp_dir)
        if temp_dir.exists():
            remaining = list(temp_dir.iterdir())
            assert len(remaining) == 0, f"Temp dir not cleaned up: {remaining}"

    def test_download_calls_progress_callback(self, tmp_path):
        connector = _make_connector(tmp_path)
        connector.service = MagicMock()

        connector.service.files.return_value.get.return_value.execute.return_value = {
            "id": "v1", "name": "clip.mp4", "size": "1000",
        }

        callback = MagicMock()

        with patch("src.assets.drive.MediaIoBaseDownload") as mock_dl_class:
            mock_dl = MagicMock()
            mock_dl_class.return_value = mock_dl
            mock_status = MagicMock()
            mock_status.resumable_progress = 500
            mock_status.total_size = 1000
            mock_dl.next_chunk.side_effect = [
                (mock_status, False),
                (MagicMock(resumable_progress=1000, total_size=1000), True),
            ]

            result_path = connector.download_to_temp("v1", progress_callback=callback)
            assert callback.call_count == 2
            # Cleanup
            import shutil
            shutil.rmtree(result_path.parent)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_drive.py::TestDriveDownload -v`
Expected: FAIL

- [ ] **Step 3: Implement download_to_temp**

Add to `DriveConnector` class in `src/assets/drive.py`:

```python
    def download_to_temp(
        self,
        file_id: str,
        filename: str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Download a Drive file to a temp directory.

        Returns the path to the downloaded file. Caller is responsible for
        cleanup (delete the file and its parent temp dir).

        Raises DriveDownloadError if the file exceeds max_file_size_gb or
        if the download fails.
        """
        self._ensure_authenticated()

        # Get file metadata for size check and filename
        file_meta = self.service.files().get(
            fileId=file_id, fields="id, name, size"
        ).execute()

        file_size = int(file_meta.get("size", 0))
        max_bytes = int(self.config.google_drive_max_file_size_gb * 1024**3)
        if file_size > max_bytes:
            raise DriveDownloadError(
                f"File {file_meta['name']} ({file_size / 1024**3:.1f} GB) "
                f"exceeds limit of {self.config.google_drive_max_file_size_gb} GB"
            )

        if filename is None:
            filename = file_meta.get("name", f"{file_id}.mp4")

        # Create unique temp dir
        temp_base = Path(self.config.google_drive_temp_dir)
        temp_base.mkdir(parents=True, exist_ok=True)
        temp_dir = temp_base / str(uuid.uuid4())
        temp_dir.mkdir()
        temp_path = temp_dir / filename

        start_time = time.time()
        try:
            request = self.service.files().get_media(fileId=file_id)
            with open(temp_path, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=50 * 1024 * 1024)
                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    if progress_callback and status:
                        progress_callback(
                            status.resumable_progress,
                            status.total_size or file_size,
                        )
        except DriveDownloadError:
            raise
        except Exception as exc:
            # Clean up on error
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise DriveDownloadError(f"Download failed for {file_id}: {exc}") from exc

        elapsed = time.time() - start_time
        speed_mb = (file_size / 1024**2) / elapsed if elapsed > 0 else 0
        logger.info(
            "Downloaded %s (%d bytes) in %.1fs (%.1f MB/s)",
            filename, file_size, elapsed, speed_mb,
        )
        return temp_path
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_drive.py::TestDriveDownload -v`
Expected: all 4 tests PASS

- [ ] **Step 5: Run all drive tests**

Run: `poetry run pytest tests/test_drive.py -v`
Expected: all tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/assets/drive.py tests/test_drive.py
git commit -m "feat(drive): implement download_to_temp with size guard and progress"
```

---

### Task 7: AssetIngestor — Drive Ingestion Methods

**Files:**
- Modify: `src/assets/ingest.py:189-205` (AssetIngestor.__init__)
- Modify: `tests/test_ingest.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_ingest.py`:

```python
import os
from datetime import datetime


class TestDriveIngestion:
    """Tests for Drive-specific ingestion methods."""

    def _make_ingestor(self, tmp_path, drive_connector=None):
        """Create an AssetIngestor with mocked DB and embedding service."""
        db = MagicMock()
        db.get_source_by_drive_id.return_value = None
        db.insert_source_video.return_value = uuid.uuid4()
        db.insert_asset.return_value = uuid.uuid4()

        embedding = MagicMock()
        embedding.embed_video_representative.return_value = np.zeros(1152, dtype=np.float32)
        embedding.compute_style_vector.return_value = np.zeros(149, dtype=np.float32)
        embedding.embed_text.return_value = np.zeros(1152, dtype=np.float32)
        embedding.embed_image.return_value = np.zeros(1152, dtype=np.float32)

        from src.assets.ingest import AssetIngestor
        return AssetIngestor(
            db=db,
            embedding_service=embedding,
            assets_dir=tmp_path / "assets",
            drive_connector=drive_connector,
        )

    def test_ingest_from_drive_raises_without_connector(self, tmp_path):
        ingestor = self._make_ingestor(tmp_path, drive_connector=None)
        with pytest.raises(ValueError, match="DriveConnector"):
            ingestor.ingest_from_drive("file123")

    def test_ingest_from_drive_skips_existing(self, tmp_path):
        drive = MagicMock()
        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        existing = MagicMock()
        existing.id = uuid.uuid4()
        ingestor.db.get_source_by_drive_id.return_value = existing

        result = ingestor.ingest_from_drive("file123")
        assert result.skipped is True
        assert result.source_video_id == existing.id
        drive.download_to_temp.assert_not_called()

    @requires_ffmpeg
    def test_ingest_from_drive_full_flow(self, tmp_path):
        """Full flow: download → scene detect → embed → store."""
        from src.assets.drive import DriveVideoInfo

        # Create a real dummy video for scene detection
        video_path = tmp_path / "temp_download" / "test.mp4"
        video_path.parent.mkdir(parents=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "color=c=red:s=1080x1920:d=2:r=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(video_path),
            ],
            capture_output=True, text=True, check=True,
        )

        drive = MagicMock()
        drive.get_file_info.return_value = DriveVideoInfo(
            file_id="drive_abc",
            name="test.mp4",
            mime_type="video/mp4",
            size_bytes=video_path.stat().st_size,
            folder_id="folder1",
            folder_path="Assets/Raw",
            modified_time=datetime(2026, 1, 1),
            already_ingested=False,
        )
        drive.download_to_temp.return_value = video_path

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        # Mock auto_tag to avoid loading SigLIP model in tests
        ingestor.auto_tag = MagicMock(return_value=["test_tag"])

        result = ingestor.ingest_from_drive(
            "drive_abc",
            tags=["test"],
            source="Google Drive",
        )

        assert result.skipped is False
        assert result.scene_count >= 1
        # Verify source_videos insert was called with drive fields
        insert_call = ingestor.db.insert_source_video.call_args[0][0]
        assert insert_call.file_path == "drive://drive_abc"
        assert insert_call.drive_file_id == "drive_abc"
        assert insert_call.drive_folder_id == "folder1"
        assert insert_call.metadata.get("file_hash") is not None

    @requires_ffmpeg
    def test_ingest_from_drive_cleans_temp_on_error(self, tmp_path):
        """Temp files are cleaned up even when processing fails."""
        from src.assets.drive import DriveVideoInfo

        video_path = tmp_path / "temp_download" / "test.mp4"
        video_path.parent.mkdir(parents=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "color=c=red:s=1080x1920:d=1:r=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(video_path),
            ],
            capture_output=True, text=True, check=True,
        )

        drive = MagicMock()
        drive.get_file_info.return_value = DriveVideoInfo(
            file_id="drive_err",
            name="test.mp4",
            mime_type="video/mp4",
            size_bytes=1000,
            folder_id="f1",
            folder_path="Assets",
            modified_time=datetime(2026, 1, 1),
            already_ingested=False,
        )
        drive.download_to_temp.return_value = video_path

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        # Make DB insert fail to trigger error path
        ingestor.db.insert_source_video.side_effect = RuntimeError("DB error")

        with pytest.raises(RuntimeError, match="DB error"):
            ingestor.ingest_from_drive("drive_err")

        # Temp dir should be cleaned up
        assert not video_path.parent.exists()

    def test_ingest_from_drive_with_force_deletes_existing(self, tmp_path):
        drive = MagicMock()
        from src.assets.drive import DriveVideoInfo

        existing = MagicMock()
        existing.id = uuid.uuid4()

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        ingestor.db.get_source_by_drive_id.return_value = existing

        # Create a dummy video for the download
        video_path = tmp_path / "temp" / "test.mp4"
        video_path.parent.mkdir(parents=True)
        video_path.write_bytes(b"fake video data")

        drive.get_file_info.return_value = DriveVideoInfo(
            file_id="drive_force",
            name="test.mp4",
            mime_type="video/mp4",
            size_bytes=100,
            folder_id="f1",
            folder_path="Assets",
            modified_time=datetime(2026, 1, 1),
            already_ingested=True,
        )
        drive.download_to_temp.return_value = video_path

        # Will fail on ffprobe of fake video, but force deletion should happen first
        try:
            ingestor.ingest_from_drive("drive_force", force=True)
        except Exception:
            pass  # Expected — fake video can't be ffprobed

        # Verify the old source was deleted before re-ingestion attempt
        ingestor.db.delete_source_video.assert_called_once_with(existing.id, cascade=True)

    def test_ingest_drive_folder_partial_failure(self, tmp_path):
        """One file failing does not abort the rest of the batch."""
        from src.assets.drive import DriveVideoInfo

        drive = MagicMock()
        drive.list_videos.return_value = [
            DriveVideoInfo(
                file_id=f"v{i}", name=f"v{i}.mp4", mime_type="video/mp4",
                size_bytes=1000, folder_id="f1", folder_path="Assets",
                modified_time=datetime(2026, 1, 1), already_ingested=False,
            )
            for i in range(3)
        ]

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)

        # Make get_file_info work but download fail for v1 only
        def mock_get_info(fid):
            return DriveVideoInfo(
                file_id=fid, name=f"{fid}.mp4", mime_type="video/mp4",
                size_bytes=1000, folder_id="f1", folder_path="Assets",
                modified_time=datetime(2026, 1, 1), already_ingested=False,
            )
        drive.get_file_info.side_effect = mock_get_info
        drive.download_to_temp.side_effect = [
            tmp_path / "ok1.mp4",  # v0 succeeds (will fail on ffprobe but that's ok)
            Exception("Network error"),  # v1 fails
            tmp_path / "ok3.mp4",  # v2 succeeds
        ]

        # Patch ingest_from_drive to track calls without real processing
        call_log = []
        original = ingestor.ingest_from_drive

        def tracked_ingest(file_id, **kwargs):
            call_log.append(file_id)
            if file_id == "v1":
                raise RuntimeError("v1 failed")
            return IngestResult(source_video_id=uuid.uuid4(), scene_count=1)

        ingestor.ingest_from_drive = tracked_ingest

        results = ingestor.ingest_drive_folder(folder_id="f1", recursive=False)
        # v0 and v2 should succeed, v1 should fail but not block others
        assert len(results) == 2
        assert len(call_log) == 3  # all 3 were attempted
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_ingest.py::TestDriveIngestion -v`
Expected: FAIL (AssetIngestor doesn't accept drive_connector)

- [ ] **Step 3: Add drive_connector to AssetIngestor.__init__**

In `src/assets/ingest.py`, modify the `__init__` (line 192-204):

```python
    def __init__(
        self,
        db: AssetDatabase,
        embedding_service: EmbeddingService,
        assets_dir: Path | str,
        drive_connector: Any | None = None,
    ) -> None:
        self.db = db
        self.embedding_service = embedding_service
        self.assets_dir = Path(assets_dir)
        self.originals_dir = self.assets_dir / "originals"
        self.scenes_dir = self.assets_dir / "scenes"
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.scenes_dir.mkdir(parents=True, exist_ok=True)
        self._desc_embeddings: dict[str, np.ndarray] | None = None
        self.drive = drive_connector
```

Also add at the top of the file, in the TYPE_CHECKING block (after the existing `from src.assets.embeddings import EmbeddingService` line):

```python
if TYPE_CHECKING:
    from src.assets.drive import DriveConnector, DriveVideoInfo
```

And change `drive_connector: Any | None = None` to `drive_connector: DriveConnector | None = None`.

- [ ] **Step 4: Implement ingest_from_drive**

Add after `ingest_file()` method (after line 364):

```python
    def ingest_from_drive(
        self,
        file_id: str,
        scene_type: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        scene_threshold: float = 27.0,
        force: bool = False,
    ) -> IngestResult:
        """Ingest a video from Google Drive: download to temp, process, cleanup.

        Downloads the video to a temp directory, runs scene detection + embedding,
        stores scene clips locally, then deletes the temp download. The original
        video stays on Drive.
        """
        if self.drive is None:
            raise ValueError("DriveConnector not configured — pass drive_connector to __init__")

        # Check if already ingested
        existing = self.db.get_source_by_drive_id(file_id)
        if existing and not force:
            logger.info("Skipping already-ingested Drive file: %s", file_id)
            return IngestResult(source_video_id=existing.id, skipped=True)
        if existing and force:
            logger.info("Force re-ingesting Drive file: %s (deleting old data)", file_id)
            self.db.delete_source_video(existing.id, cascade=True)

        # Get Drive metadata
        drive_info = self.drive.get_file_info(file_id)

        # Download to temp
        temp_path = self.drive.download_to_temp(file_id, filename=drive_info.name)
        try:
            return self._process_drive_download(
                temp_path=temp_path,
                file_id=file_id,
                drive_info=drive_info,
                scene_type=scene_type,
                tags=tags,
                source=source,
                scene_threshold=scene_threshold,
            )
        finally:
            # Always clean up temp files
            import shutil
            temp_dir = temp_path.parent
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
                logger.info("Cleaned up temp dir: %s", temp_dir)

    def _process_drive_download(
        self,
        temp_path: Path,
        file_id: str,
        drive_info: DriveVideoInfo,
        scene_type: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        scene_threshold: float = 27.0,
    ) -> IngestResult:
        """Process a downloaded Drive video: ffprobe, scene detect, embed, store."""
        # Compute file hash for cross-method dedup
        h = hashlib.sha256()
        with open(temp_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        file_hash = h.hexdigest()[:16]

        # Extract metadata
        meta = _ffprobe_metadata(temp_path)

        # Insert source_video with Drive fields
        source_record = SourceVideoRecord(
            file_path=f"drive://{file_id}",
            filename=drive_info.name,
            duration_seconds=meta["duration_seconds"],
            resolution_w=meta["resolution_w"],
            resolution_h=meta["resolution_h"],
            fps=meta["fps"],
            file_size_bytes=meta["file_size_bytes"],
            scene_threshold=scene_threshold,
            metadata={"file_hash": file_hash},
            drive_file_id=file_id,
            drive_folder_id=drive_info.folder_id,
            drive_folder_path=drive_info.folder_path,
            drive_filename=drive_info.name,
            drive_modified_at=drive_info.modified_time,
            drive_size_bytes=drive_info.size_bytes,
        )
        source_video_id = self.db.insert_source_video(source_record)
        logger.info("Inserted source_video %s for Drive file %s", source_video_id, file_id)

        # Detect scenes
        scenes = _detect_scenes(temp_path, threshold=scene_threshold)
        logger.info("Detected %d scene(s) in Drive file %s", len(scenes), drive_info.name)

        # Split, embed, and store each scene
        asset_ids: list[uuid.UUID] = []
        for i, (start_sec, end_sec) in enumerate(scenes):
            scene_filename = f"{source_video_id}_scene_{i:03d}.mp4"
            scene_path = self.scenes_dir / scene_filename

            _split_and_reencode(temp_path, scene_path, start_sec, end_sec)

            scene_meta = _ffprobe_metadata(scene_path)
            content_embedding = self.embedding_service.embed_video_representative(scene_path)
            style_embedding = self.embedding_service.compute_style_vector(scene_path)

            auto_tags = self.auto_tag(scene_path)
            all_tags = list(set((tags or []) + auto_tags))

            asset_record = AssetRecord(
                file_path=str(scene_path),
                filename=scene_filename,
                source_video_id=source_video_id,
                scene_index=i,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_seconds=scene_meta["duration_seconds"],
                resolution_w=scene_meta["resolution_w"],
                resolution_h=scene_meta["resolution_h"],
                fps=scene_meta["fps"],
                file_size_bytes=scene_meta["file_size_bytes"],
                content_embedding=content_embedding,
                style_embedding=style_embedding,
                scene_type=scene_type,
                tags=all_tags,
                source=source,
            )
            asset_id = self.db.insert_asset(asset_record)
            asset_ids.append(asset_id)
            logger.info("Inserted asset %s (scene %d/%d)", asset_id, i + 1, len(scenes))

        self.db.update_scene_count(source_video_id, len(scenes))

        return IngestResult(
            source_video_id=source_video_id,
            asset_ids=asset_ids,
            scene_count=len(scenes),
            skipped=False,
        )
```

- [ ] **Step 5: Implement ingest_drive_folder and reingest_from_drive**

Add after `ingest_from_drive`:

```python
    def ingest_drive_folder(
        self,
        folder_id: str | None = None,
        recursive: bool = True,
        **kwargs,
    ) -> list[IngestResult]:
        """Ingest all new videos from a Google Drive folder.

        Downloads each video to temp, processes it, then deletes the temp file
        before moving to the next video.
        """
        if self.drive is None:
            raise ValueError("DriveConnector not configured — pass drive_connector to __init__")

        from tqdm import tqdm

        videos = self.drive.list_videos(folder_id, recursive=recursive)
        new_videos = [v for v in videos if not v.already_ingested]
        logger.info(
            "Drive folder: %d total, %d new, %d already ingested",
            len(videos), len(new_videos), len(videos) - len(new_videos),
        )

        results: list[IngestResult] = []
        for video in tqdm(new_videos, desc="Ingesting from Drive"):
            try:
                result = self.ingest_from_drive(video.file_id, **kwargs)
                results.append(result)
            except Exception:
                logger.exception("Failed to ingest Drive file %s (%s)", video.file_id, video.name)

        ingested = sum(1 for r in results if not r.skipped)
        total_scenes = sum(r.scene_count for r in results)
        logger.info(
            "Drive folder complete: %d ingested, %d scenes, %d failed",
            ingested, total_scenes, len(new_videos) - len(results),
        )
        return results

    def reingest_from_drive(
        self,
        source_video_id: uuid.UUID,
        scene_threshold: float = 27.0,
    ) -> IngestResult:
        """Re-ingest a Drive-sourced video with a new scene threshold.

        Re-downloads from Drive, deletes old scenes, processes fresh.
        Cannot be used for local-only sources (drive_file_id is NULL).
        """
        if self.drive is None:
            raise ValueError("DriveConnector not configured — pass drive_connector to __init__")

        source = self.db.get_source_video(source_video_id)
        if source is None:
            raise ValueError(f"Source video {source_video_id} not found")
        if source.drive_file_id is None:
            raise ValueError(
                f"Source video {source_video_id} is local-only (no drive_file_id). "
                "Use reingest_source() instead."
            )

        # Preserve metadata from old assets
        old_scene_type = None
        old_tags: list[str] = []
        old_source_field: str | None = None
        old_assets = self.db.get_scenes_for_source(source_video_id)
        if old_assets:
            old_scene_type = old_assets[0].scene_type
            old_tags = old_assets[0].tags
            old_source_field = old_assets[0].source

        # Delete old data
        self.db.delete_source_video(source_video_id, cascade=True)
        logger.info("Deleted old source_video %s for re-ingestion from Drive", source_video_id)

        # Re-ingest from Drive
        return self.ingest_from_drive(
            source.drive_file_id,
            scene_type=old_scene_type,
            tags=old_tags,
            source=old_source_field,
            scene_threshold=scene_threshold,
            force=False,  # Old data already deleted
        )
```

- [ ] **Step 6: Run tests**

Run: `poetry run pytest tests/test_ingest.py::TestDriveIngestion -v`
Expected: all tests PASS

Run: `poetry run pytest tests/test_ingest.py -v`
Expected: all existing tests still PASS

- [ ] **Step 7: Commit**

```bash
git add src/assets/ingest.py tests/test_ingest.py
git commit -m "feat(ingest): add Drive ingestion methods (ingest_from_drive, ingest_drive_folder, reingest_from_drive)"
```

---

### Task 8: CLI — Drive Subcommand Group

**Files:**
- Modify: `src/cli.py:246-289` (add drive subparser)
- Modify: `src/cli.py:773-799` (add dispatch in main)

- [ ] **Step 1: Add drive subparser to build_parser()**

In `src/cli.py`, add after the `assets ingest reingest` parser block (after line 287, before `return parser`):

```python
    # -- drive subcommand ---------------------------------------------------
    drive_parser = subparsers.add_parser("drive", help="Google Drive integration.")
    drive_sub = drive_parser.add_subparsers(dest="drive_command", metavar="SUBCOMMAND")
    drive_sub.required = True

    # drive auth
    drive_sub.add_parser("auth", help="Authenticate with Google Drive.")

    # drive ls
    drive_ls_parser = drive_sub.add_parser("ls", help="List videos in Drive folder.")
    drive_ls_parser.add_argument("--folder", default=None, help="Drive folder ID (default: config).")
    drive_ls_parser.add_argument("--recursive", action="store_true", default=False, help="Recurse into subfolders.")

    # drive folders
    drive_folders_parser = drive_sub.add_parser("folders", help="List subfolders in Drive folder.")
    drive_folders_parser.add_argument("--folder", default=None, help="Parent folder ID (default: config).")

    # drive ingest
    drive_ingest_parser = drive_sub.add_parser("ingest", help="Ingest a single video from Drive.")
    drive_ingest_parser.add_argument("--file", required=True, help="Google Drive file ID.")
    drive_ingest_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    drive_ingest_parser.add_argument("--force", action="store_true", default=False, help="Force re-ingest even if already ingested.")
    drive_ingest_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    drive_ingest_parser.add_argument("--source", default=None, help="Source attribution.")
    drive_ingest_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # drive ingest-folder
    drive_ingest_folder_parser = drive_sub.add_parser("ingest-folder", help="Ingest all new videos from Drive folder.")
    drive_ingest_folder_parser.add_argument("--folder", default=None, help="Drive folder ID (default: config).")
    drive_ingest_folder_parser.add_argument("--recursive", action="store_true", default=False, help="Recurse into subfolders.")
    drive_ingest_folder_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    drive_ingest_folder_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    drive_ingest_folder_parser.add_argument("--source", default=None, help="Source attribution.")
    drive_ingest_folder_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # drive reingest
    drive_reingest_parser = drive_sub.add_parser("reingest", help="Re-download and re-process a Drive-sourced video.")
    drive_reingest_parser.add_argument("--source-id", required=True, help="UUID of the source video.")
    drive_reingest_parser.add_argument("--threshold", type=float, default=27.0, help="New scene detection threshold (default: %(default)s).")
    drive_reingest_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")
```

- [ ] **Step 2: Add drive command handlers**

Add before the `main()` function (before line 773):

```python
# ---------------------------------------------------------------------------
# Drive command handlers
# ---------------------------------------------------------------------------


def _get_drive_connector():
    """Create a DriveConnector with current config and database."""
    from src.assets.database import AssetDatabase
    from src.assets.drive import DriveConnector
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    database.migrate()
    connector = DriveConnector(config=settings, db=database)
    return connector, database


def cmd_drive_auth() -> None:
    """Authenticate with Google Drive via OAuth2."""
    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        # Try to get user info
        about = connector.service.about().get(fields="user").execute()
        email = about.get("user", {}).get("emailAddress", "unknown")
        print(f"Connected as {email}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_ls(args: argparse.Namespace) -> None:
    """List videos in a Drive folder."""
    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        videos = connector.list_videos(
            folder_id=args.folder,
            recursive=args.recursive,
        )
        if not videos:
            print("No videos found.")
            return

        # Print table header
        print(f"{'Name':<40} {'Size':>10} {'Folder':<30} {'Ingested?':>10}")
        print("-" * 95)
        for v in videos:
            size_mb = v.size_bytes / 1024**2
            status = "Yes" if v.already_ingested else "No"
            print(f"{v.name:<40} {size_mb:>8.1f}MB {v.folder_path:<30} {status:>10}")

        print(f"\nTotal: {len(videos)} videos")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_folders(args: argparse.Namespace) -> None:
    """List subfolders in a Drive folder."""
    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        folders = connector.list_folders(parent_folder_id=args.folder)
        if not folders:
            print("No subfolders found.")
            return

        print(f"{'Name':<30} {'Path':<40} {'Videos':>8} {'Subfolders':>12}")
        print("-" * 95)
        for f in folders:
            print(f"{f.name:<30} {f.path:<40} {f.video_count:>8} {f.subfolder_count:>12}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_ingest(args: argparse.Namespace) -> None:
    """Ingest a single video from Google Drive."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            db=connector.db,
            embedding_service=embedding_service,
            assets_dir=settings.assets_dir,
            drive_connector=connector,
        )

        result = ingestor.ingest_from_drive(
            args.file,
            tags=args.tags,
            source=args.source,
            scene_threshold=args.threshold,
            force=args.force,
        )

        if result.skipped:
            print(f"Skipped (already ingested): {args.file}")
            print(f"  Source video ID: {result.source_video_id}")
        else:
            print(f"Ingested from Drive: {args.file}")
            print(f"  Source video ID: {result.source_video_id}")
            print(f"  Scenes detected: {result.scene_count}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_ingest_folder(args: argparse.Namespace) -> None:
    """Ingest all new videos from a Drive folder."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            db=connector.db,
            embedding_service=embedding_service,
            assets_dir=settings.assets_dir,
            drive_connector=connector,
        )

        results = ingestor.ingest_drive_folder(
            folder_id=args.folder,
            recursive=args.recursive,
            tags=args.tags,
            source=args.source,
            scene_threshold=args.threshold,
        )

        ingested = sum(1 for r in results if not r.skipped)
        total_scenes = sum(r.scene_count for r in results)
        skipped = sum(1 for r in results if r.skipped)
        print(f"Ingested {ingested} files ({total_scenes} scenes, {skipped} skipped)")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_reingest(args: argparse.Namespace) -> None:
    """Re-ingest a Drive-sourced video with a new threshold."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    import uuid as uuid_mod
    try:
        source_id = uuid_mod.UUID(args.source_id)
    except ValueError:
        print(f"Error: Invalid UUID: {args.source_id}", file=sys.stderr)
        sys.exit(1)

    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            db=connector.db,
            embedding_service=embedding_service,
            assets_dir=settings.assets_dir,
            drive_connector=connector,
        )

        result = ingestor.reingest_from_drive(
            source_id,
            scene_threshold=args.threshold,
        )

        print(f"Re-ingested from Drive: source {result.source_video_id}")
        print(f"  Scenes detected: {result.scene_count}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass
```

- [ ] **Step 3: Add drive dispatch to main()**

In the `main()` function, add after the `assets` elif block (after line 795):

```python
    elif args.command == "drive":
        if args.drive_command == "auth":
            cmd_drive_auth()
        elif args.drive_command == "ls":
            cmd_drive_ls(args)
        elif args.drive_command == "folders":
            cmd_drive_folders(args)
        elif args.drive_command == "ingest":
            cmd_drive_ingest(args)
        elif args.drive_command == "ingest-folder":
            cmd_drive_ingest_folder(args)
        elif args.drive_command == "reingest":
            cmd_drive_reingest(args)
```

- [ ] **Step 4: Verify CLI parses correctly**

Run: `poetry run python -m src drive --help`
Expected: shows drive subcommands (auth, ls, folders, ingest, ingest-folder, reingest)

Run: `poetry run python -m src drive ingest --help`
Expected: shows --file, --threshold, --force, --tags, --source, --verbose flags

- [ ] **Step 5: Commit**

```bash
git add src/cli.py
git commit -m "feat(cli): add drive subcommand group (auth, ls, folders, ingest, reingest)"
```

---

### Task 9: Documentation — ARCHITECTURE.md

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Read current ARCHITECTURE.md to find insertion points**

Read the file and identify where to add the Drive integration section.

- [ ] **Step 2: Add Drive integration section**

Add a new section after the existing Asset Pipeline section in `docs/ARCHITECTURE.md`:

```markdown
### Google Drive Integration

Google Drive serves as the primary source of truth for raw video footage (read-only access).

**Architecture:**
- `DriveConnector` (`src/assets/drive.py`) wraps the Drive v3 API: OAuth2 auth, file listing, downloading
- Videos are downloaded to `/tmp/creative-pipeline/`, processed (scene detect + embed), temp deleted
- Only scene clips persist locally in `assets/scenes/`
- `source_videos` table stores `drive_file_id` for lineage and re-ingestion
- Local ingestion (`ingest_file`) remains as fallback — sets `drive_file_id=NULL`

**Data flow:**
```
Drive → download_to_temp → ffprobe + scene detect + embed → scenes/ clips + DB rows → delete temp
```

**CLI commands:**
- `python -m src drive auth` — OAuth2 setup
- `python -m src drive ls` — list Drive videos with ingestion status
- `python -m src drive ingest --file FILE_ID` — ingest single video
- `python -m src drive ingest-folder` — ingest all new videos

**Key columns on `source_videos`:**
- `drive_file_id` (TEXT UNIQUE) — Google Drive file ID, NULL for local sources
- `drive_folder_path` (TEXT) — folder hierarchy path on Drive
- `file_path` — set to `drive://{file_id}` for Drive sources (synthetic, no local file)
```

- [ ] **Step 3: Add google-api-python-client to dependencies table**

Find the dependencies table in ARCHITECTURE.md and add:

```
| google-api-python-client | Google Drive v3 API client |
| google-auth-oauthlib | OAuth2 authentication for Drive |
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: add Google Drive integration section to ARCHITECTURE.md"
```

---

### Task 10: Full Test Suite Verification

- [ ] **Step 1: Run the full test suite**

Run: `poetry run pytest -v`
Expected: all existing tests pass, new drive tests pass, no regressions

- [ ] **Step 2: Run linter**

Run: `poetry run ruff check src tests`
Expected: no errors

- [ ] **Step 3: Fix any lint issues**

Fix any lint errors that appear.

- [ ] **Step 4: Final commit if needed**

```bash
git add -A
git commit -m "fix: address lint issues in Drive connector"
```
