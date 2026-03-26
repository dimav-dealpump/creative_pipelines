# Google Drive Connector — Design Spec

## Goal

Add Google Drive as the primary asset source. Videos live on Drive (read-only); only scene clips persist locally in `scenes/`. Local ingestion remains as a fallback.

## Architecture

`DriveConnector` (`src/assets/drive.py`) is a stateless wrapper around the Google Drive v3 API. It handles OAuth2 authentication, file listing, and downloading to a temp directory. It depends on `Settings` for config paths and `AssetDatabase` for checking ingestion status (`already_ingested` flag). This coupling is a pragmatic trade-off: it keeps the `list_videos` API simple for callers at the cost of requiring a DB connection. If Drive needs to be used without a DB in the future, the `already_ingested` enrichment can be extracted to a separate utility.

`AssetIngestor` gains three new methods that use `DriveConnector`: `ingest_from_drive()`, `ingest_drive_folder()`, and `reingest_from_drive()`. The flow is: download to temp -> run existing scene detection + embedding pipeline -> delete temp file (always, even on error). Existing `ingest_file()` and `ingest_directory()` are unchanged.

The CLI gets a `drive` subcommand group. The Streamlit UI shows only a connection status note — no Drive browsing or ingestion in the UI for now.

## Data Flow

```
Google Drive (read-only)
    |
    v
DriveConnector.download_to_temp(file_id) --> /tmp/creative-pipeline/{uuid}/
    |
    v
AssetIngestor.ingest_from_drive(file_id)
    |-- ffprobe temp file --> duration, resolution, fps
    |-- Insert source_videos row (file_path="drive://{drive_file_id}", drive_file_id=...)
    |-- PySceneDetect --> scene boundaries
    |-- Split scenes to assets/scenes/{source_video_id}_scene_{idx:03d}.mp4
    |-- Embed content + style, auto-tag, insert assets rows
    |-- Update source_videos.scene_count
    |
    v
Delete temp file (in finally block, always)
```

## Components

### 1. `src/assets/drive.py` — DriveConnector

New file. Single responsibility: Google Drive API interactions.

```python
@dataclass
class DriveVideoInfo:
    file_id: str
    name: str
    mime_type: str
    size_bytes: int
    folder_id: str
    folder_path: str           # "Assets/March Shoot/Raw"
    modified_time: datetime
    already_ingested: bool     # checked against source_videos.drive_file_id

@dataclass
class DriveFolderInfo:
    folder_id: str
    name: str
    path: str
    video_count: int
    subfolder_count: int
```

**Class: `DriveConnector`**

```python
class DriveConnector:
    def __init__(self, config: Settings, db: AssetDatabase) -> None:
        # Stores config and db. Does NOT authenticate on init.
        self.service = None

    def authenticate(self) -> None:
        # Load token.json if valid, refresh if expired, run InstalledAppFlow if missing.
        # Scope: 'https://www.googleapis.com/auth/drive.readonly'
        # Build Drive v3 service, store as self.service.
        # Raise DriveAuthError if credentials.json missing.

    def list_videos(self, folder_id: str | None = None, recursive: bool = True) -> list[DriveVideoInfo]:
        # Query files().list() with q="mimeType contains 'video/'" scoped to folder.
        # If recursive, traverse subfolders. Build folder_path from parent chain.
        # Handle pagination (Drive API caps at 1000 per page).
        # Check each file_id against source_videos.drive_file_id -> set already_ingested.

    def list_folders(self, parent_folder_id: str | None = None) -> list[DriveFolderInfo]:
        # List subfolders with video/subfolder counts.

    def download_to_temp(self, file_id: str, filename: str | None = None,
                         progress_callback: Callable[[int, int], None] | None = None) -> Path:
        # Check file size against config.google_drive_max_file_size_gb (default 10GB).
        # Raise DriveDownloadError if file exceeds limit.
        # Create temp dir under config.google_drive_temp_dir.
        # Download with MediaIoBaseDownload, chunk_size=50MB.
        # Call progress_callback(bytes_downloaded, total_bytes) per chunk.
        # Log: filename, size, download time, speed MB/s.
        # Return temp file path. Raise DriveDownloadError on failure.

    def get_file_info(self, file_id: str) -> DriveVideoInfo:
        # Metadata only, no download.
```

**Exceptions** (defined in `src/assets/drive.py`):
- `DriveAuthError` — credentials.json missing or OAuth failed
- `DriveDownloadError` — download failed mid-transfer
- `DriveNotFoundError` — file_id doesn't exist on Drive
- `DriveQuotaError` — API quota exceeded

### 2. `src/assets/database.py` — Additive Schema Changes

**New columns on `source_videos`** (all nullable, no existing data affected):

```sql
ALTER TABLE source_videos ADD COLUMN drive_file_id     TEXT UNIQUE;
ALTER TABLE source_videos ADD COLUMN drive_folder_id   TEXT;
ALTER TABLE source_videos ADD COLUMN drive_folder_path TEXT;
ALTER TABLE source_videos ADD COLUMN drive_filename    TEXT;
ALTER TABLE source_videos ADD COLUMN drive_modified_at TIMESTAMPTZ;
ALTER TABLE source_videos ADD COLUMN drive_size_bytes  BIGINT;

CREATE INDEX IF NOT EXISTS idx_drive_file_id ON source_videos (drive_file_id);
```

For Drive-sourced videos, `file_path` is set to `"drive://{drive_file_id}"` — an explicit synthetic value indicating no local original exists. Existing `file_path` UNIQUE constraint still works. Primary dedup for Drive files uses `drive_file_id`. Additionally, `file_hash` is computed after download and stored in `metadata` JSONB (same as local ingestion), providing cross-method dedup protection if someone later ingests the same video locally.

For local ingestion, all `drive_*` columns remain NULL. No behavioral change.

**Migration strategy:** The `migrate()` method uses `CREATE TABLE IF NOT EXISTS`, which only runs on fresh DBs. For existing databases, add conditional `ALTER TABLE` logic that checks column existence via `information_schema.columns` before adding each new column. This is idempotent and safe to run multiple times.

**Updated `SourceVideoRecord` dataclass:**

```python
@dataclass
class SourceVideoRecord:
    file_path: str
    filename: str
    id: uuid.UUID | None = None
    duration_seconds: float | None = None
    resolution_w: int | None = None
    resolution_h: int | None = None
    fps: float | None = None
    file_size_bytes: int | None = None
    scene_count: int = 0
    scene_threshold: float = 27.0
    ingested_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Drive fields (NULL for local ingestion)
    drive_file_id: str | None = None
    drive_folder_id: str | None = None
    drive_folder_path: str | None = None
    drive_filename: str | None = None
    drive_modified_at: datetime | None = None
    drive_size_bytes: int | None = None
```

**Updated methods:**
- `_SOURCE_VIDEO_COLS` — add 6 new column names
- `_row_to_source_video()` — map new columns from row tuple
- `insert_source_video()` — include new columns in INSERT

**New methods:**
- `get_source_by_drive_id(drive_file_id: str) -> SourceVideoRecord | None` — lookup by Drive file ID
- `list_source_videos_by_folder(drive_folder_id: str) -> list[SourceVideoRecord]` — all sources from a Drive folder

### 3. `src/assets/ingest.py` — New Methods

`DriveConnector` is an optional dependency, injected via `__init__`:

```python
class AssetIngestor:
    def __init__(
        self,
        db: AssetDatabase,
        embedding_service: EmbeddingService,
        assets_dir: Path | str,
        drive_connector: DriveConnector | None = None,  # NEW
    ) -> None:
        self.drive = drive_connector
        # ... existing init unchanged
```

**New method: `ingest_from_drive()`**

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
```

Steps:
1. Check `self.drive` is not None (raise if missing).
2. `db.get_source_by_drive_id(file_id)` — if exists and not `force`, skip (return `IngestResult(source_video_id=existing.id, skipped=True)`). If `force=True` and exists, delete existing source_videos row + cascade assets (same as `reingest_from_drive`), then proceed with fresh ingestion.
3. `drive.get_file_info(file_id)` -> metadata (name, folder, size, modified_time).
4. `drive.download_to_temp(file_id)` -> `temp_path`.
5. `try`:
   - `_ffprobe_metadata(temp_path)` -> duration, resolution, fps.
   - Compute `file_hash` (SHA-256, first 16 chars) of the downloaded temp file for cross-method dedup.
   - Build `SourceVideoRecord` with `file_path="drive://{file_id}"`, `filename=drive_info.name`, `drive_file_id=file_id`, `drive_folder_id=drive_info.folder_id`, `drive_folder_path=drive_info.folder_path`, `drive_filename=drive_info.name`, `drive_modified_at=drive_info.modified_time`, `drive_size_bytes=drive_info.size_bytes`, `metadata={"file_hash": file_hash}`.
   - `db.insert_source_video(record)` -> `source_video_id`.
   - `_detect_scenes(temp_path, threshold)` -> scene boundaries.
   - For each scene: split to `scenes/{source_video_id}_scene_{i:03d}.mp4`, embed, auto-tag, insert asset.
   - `db.update_scene_count(source_video_id, len(scenes))`.
6. `finally`: delete `temp_path` and its parent temp dir. Always.
7. Return `IngestResult`.

**New method: `ingest_drive_folder()`**

```python
def ingest_drive_folder(
    self,
    folder_id: str | None = None,
    recursive: bool = True,
    **kwargs,
) -> list[IngestResult]:
```

Steps:
1. `drive.list_videos(folder_id, recursive)` -> filter out `already_ingested`.
2. Ingest each sequentially with tqdm progress bar.
3. Log summary: found, skipped, ingested, failed.

**New method: `reingest_from_drive()`**

```python
def reingest_from_drive(
    self,
    source_video_id: uuid.UUID,
    scene_threshold: float = 27.0,
) -> IngestResult:
```

Steps:
1. `db.get_source_video(source_video_id)` -> get `drive_file_id`.
2. Raise error if `drive_file_id` is None (local-only source, can't re-download).
3. Preserve old metadata (scene_type, tags, source) from existing assets.
4. Delete source_videos row + cascade all scene clips and asset rows (matches existing `reingest_source` pattern via `db.delete_source_video(source_video_id, cascade=True)`).
5. Re-download from Drive via `drive.download_to_temp(drive_file_id)`.
6. `try`: re-process — create new source_videos row + scenes (same as `ingest_from_drive` steps 5, using preserved metadata). `finally`: delete temp.

### 4. `src/config.py` — New Fields

```python
class Settings(BaseSettings):
    # ... existing fields ...
    google_drive_credentials_path: str = "credentials.json"
    google_drive_token_path: str = "token.json"
    google_drive_folder_id: str = ""
    google_drive_temp_dir: str = "/tmp/creative-pipeline"
    google_drive_max_file_size_gb: float = 10.0  # reject downloads larger than this
```

### 5. `src/cli.py` — `drive` Subcommand Group

Add a `drive` subcommand at the top level (alongside `render`, `generate`, `assets`). Drive is top-level rather than under `assets` because `drive auth`, `drive ls`, and `drive folders` are Drive operations, not asset operations. Ingestion commands (`drive ingest`, `drive ingest-folder`, `drive reingest`) bridge both domains but live under `drive` for discoverability:

```
python -m src drive auth
    Run OAuth flow, save token.json, print "Connected as <email>".

python -m src drive ls [--folder FOLDER_ID] [--recursive]
    Table output: name | size | folder_path | ingested?

python -m src drive folders [--folder FOLDER_ID]
    Table output: folder_name | path | video_count | subfolders

python -m src drive ingest --file FILE_ID [--threshold 27.0] [--force]
    Ingest single video from Drive. Shows download progress + processing steps.

python -m src drive ingest-folder [--folder FOLDER_ID] [--recursive] [--threshold 27.0]
    Ingest all new videos in folder. Uses config.google_drive_folder_id as default.

python -m src drive reingest --source-id UUID [--threshold 30.0]
    Re-download from Drive + re-process with new scene threshold.
```

All commands share `--verbose` flag. All authenticate lazily on first Drive API call.

### 6. Supporting Changes

**`pyproject.toml`** — Add dependencies:
```
google-api-python-client = ">=2.0"
google-auth-httplib2 = ">=0.1"
google-auth-oauthlib = ">=1.0"
```

**`.env.example`** — Add:
```
GOOGLE_DRIVE_CREDENTIALS_PATH=credentials.json
GOOGLE_DRIVE_TOKEN_PATH=token.json
GOOGLE_DRIVE_FOLDER_ID=
GOOGLE_DRIVE_TEMP_DIR=/tmp/creative-pipeline
```

**`Makefile`** — Add targets:
```makefile
drive-auth:
    poetry run python -m src drive auth
drive-ls:
    poetry run python -m src drive ls --recursive
drive-ingest:
    poetry run python -m src drive ingest-folder --recursive
```

**`docs/ARCHITECTURE.md`** — Add Drive integration section:
- Google Drive is primary asset source (read-only)
- Videos downloaded to temp, processed, temp deleted
- Only scene clips persist locally in scenes/
- source_videos stores drive_file_id for lineage and re-ingestion
- Local ingestion remains as fallback (drive_file_id=NULL)

**Streamlit UI** — Add a note in the Asset Library page sidebar or header indicating connected Drive link/status. No Drive browsing or ingestion in UI.

### 7. Tests

**`tests/test_drive.py`** (new file, all Drive API calls mocked):
- `test_authenticate_creates_service` — mock InstalledAppFlow, verify self.service set
- `test_list_videos_filters_by_mime` — mock files().list() with mixed types, verify only videos returned
- `test_list_videos_marks_already_ingested` — mock DB with known drive_file_id, verify flag
- `test_download_to_temp_creates_and_returns_path` — mock MediaIoBaseDownload, verify file exists
- `test_download_to_temp_cleans_up_on_error` — mock download to raise, verify temp cleaned
- `test_list_folders_returns_folder_info` — mock files().list() for folders
- `test_download_rejects_oversized_file` — mock file info with size > max_file_size_gb, verify DriveDownloadError

**`tests/test_ingest.py`** (additions to existing):
- `test_ingest_from_drive_full_flow` — mock DriveConnector.download_to_temp to return real dummy video, verify source_videos row has drive_file_id, assets rows exist, temp deleted
- `test_ingest_from_drive_skips_existing` — insert source with drive_file_id, call again, verify skip
- `test_ingest_from_drive_cleans_temp_on_error` — mock embedding to raise, verify temp still deleted
- `test_reingest_from_drive_deletes_old_scenes` — create source with scenes, reingest, verify old clips deleted
- `test_ingest_from_drive_with_force_reingests` — existing drive_file_id + force=True, verify re-ingestion
- `test_ingest_drive_folder_partial_failure` — mock one file to fail embedding, verify other files still ingested
- `test_list_source_videos_by_folder` — insert sources with different drive_folder_ids, verify filtering

## Not in Scope

- Streamlit Drive UI (browsing, ingestion, auth flow in browser)
- Sync/diff tracking (new/modified/deleted comparison)
- Docker-specific changes (no special mounts needed)
- Renaming existing methods (ingest_file stays ingest_file)
- Destructive schema migration (additive columns only)
- Async/background processing
- Watch/polling mode
- Multi-folder file parents (Google Drive files assumed single-parent; multi-parent is rare in newer Drive model)
- Windows support for temp dir (hardcoded /tmp default; configurable via env var)
