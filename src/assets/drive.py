"""Google Drive connector — authentication, listing, and downloading.

Wraps the Google Drive v3 API. Read-only access (drive.readonly scope).
Downloads videos to a temp directory for processing; caller is responsible
for cleanup.
"""
from __future__ import annotations

import logging
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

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


# ---------------------------------------------------------------------------
# DriveConnector
# ---------------------------------------------------------------------------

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
                token_path.write_text(creds.to_json())
                token_path.chmod(0o600)
            else:
                creds = None

        if not creds:
            from google_auth_oauthlib.flow import InstalledAppFlow
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), _SCOPES)
            creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json())
            token_path.chmod(0o600)

        self.service = build("drive", "v3", credentials=creds)
        logger.info("Google Drive authenticated successfully")

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _ensure_authenticated(self) -> None:
        """Raise DriveAuthError if the service has not been initialised."""
        if self.service is None:
            raise DriveAuthError(
                "Not authenticated. Call authenticate() before using the connector."
            )

    def _resolve_folder_path(self, folder_id: str) -> str:
        """Walk the parent chain and return the full folder path string.

        Starts from *folder_id* and repeatedly fetches the first parent until
        no parents are returned, then joins the collected names in order.
        """
        parts: list[str] = []
        current_id: str | None = folder_id
        seen: set[str] = set()
        max_depth = 50
        while current_id and current_id not in seen and len(parts) < max_depth:
            seen.add(current_id)
            result = (
                self.service.files()
                .get(fileId=current_id, fields="id,name,parents")
                .execute()
            )
            parts.append(result["name"])
            parents = result.get("parents")
            if not parents:
                break
            current_id = parents[0]
        parts.reverse()
        return "/".join(parts)

    def _parse_drive_datetime(self, dt_str: str) -> datetime:
        """Parse a Drive API ISO 8601 datetime string into a timezone-aware :class:`datetime`."""
        # Drive returns strings like "2026-01-15T10:30:00.000Z"
        # Replace Z with +00:00 so fromisoformat returns a timezone-aware datetime (UTC).
        return datetime.fromisoformat(dt_str.replace("Z", "+00:00"))

    def _handle_api_error(self, exc: Exception, context: str = "") -> None:
        """Convert Google API errors to custom exceptions."""
        error_str = str(exc)
        if "404" in error_str or "notFound" in error_str:
            raise DriveNotFoundError(f"{context}: not found on Drive") from exc
        if "403" in error_str or "rateLimitExceeded" in error_str:
            raise DriveQuotaError(f"Drive API quota exceeded: {exc}") from exc
        raise DriveDownloadError(f"{context}: {exc}") from exc

    def _file_to_video_info(
        self, file_data: dict[str, Any], folder_path: str
    ) -> DriveVideoInfo:
        """Convert a Drive API file dict to a :class:`DriveVideoInfo`."""
        folder_id = (file_data.get("parents") or [""])[0]
        already_ingested = self.db.get_source_by_drive_id(file_data["id"]) is not None
        return DriveVideoInfo(
            file_id=file_data["id"],
            name=file_data["name"],
            mime_type=file_data["mimeType"],
            size_bytes=int(file_data.get("size", 0)),
            folder_id=folder_id,
            folder_path=folder_path,
            modified_time=self._parse_drive_datetime(file_data["modifiedTime"]),
            already_ingested=already_ingested,
        )

    # -----------------------------------------------------------------------
    # Public listing API
    # -----------------------------------------------------------------------

    def list_videos(
        self, folder_id: str | None = None, recursive: bool = False
    ) -> list[DriveVideoInfo]:
        """List video files under *folder_id* (defaults to configured root).

        Uses BFS when *recursive* is True: subfolders are added to the scan
        queue and processed in order.
        """
        self._ensure_authenticated()
        root = folder_id or self.config.google_drive_folder_id

        videos: list[DriveVideoInfo] = []
        folders_to_scan: list[tuple[str, str | None]] = [(root, None)]

        while folders_to_scan:
            current_folder_id, cached_path = folders_to_scan.pop(0)

            folder_path = cached_path if cached_path is not None else self._resolve_folder_path(current_folder_id)

            # Collect video files with pagination
            page_token: str | None = None
            while True:
                query = (
                    f"'{current_folder_id}' in parents "
                    "and mimeType contains 'video/' "
                    "and trashed = false"
                )
                kwargs: dict[str, Any] = dict(
                    q=query,
                    fields="nextPageToken,files(id,name,mimeType,size,parents,modifiedTime)",
                    pageSize=100,
                )
                if page_token:
                    kwargs["pageToken"] = page_token

                try:
                    response = self.service.files().list(**kwargs).execute()
                except Exception as exc:
                    self._handle_api_error(exc, f"list_videos(folder={current_folder_id})")
                for f in response.get("files", []):
                    videos.append(self._file_to_video_info(f, folder_path))

                page_token = response.get("nextPageToken")
                if not page_token:
                    break

            if recursive:
                sub_query = (
                    f"'{current_folder_id}' in parents "
                    "and mimeType = 'application/vnd.google-apps.folder' "
                    "and trashed = false"
                )
                try:
                    sub_response = (
                        self.service.files()
                        .list(q=sub_query, fields="files(id,name)", pageSize=100)
                        .execute()
                    )
                except Exception as exc:
                    self._handle_api_error(exc, f"list_videos subfolders(folder={current_folder_id})")
                for sub in sub_response.get("files", []):
                    sub_path = f"{folder_path}/{sub['name']}"
                    folders_to_scan.append((sub["id"], sub_path))

        return videos

    def list_folders(
        self, parent_folder_id: str | None = None
    ) -> list[DriveFolderInfo]:
        """List immediate subfolders of *parent_folder_id* with counts."""
        self._ensure_authenticated()
        root = parent_folder_id or self.config.google_drive_folder_id

        parent_path = self._resolve_folder_path(root)

        query = (
            f"'{root}' in parents "
            "and mimeType = 'application/vnd.google-apps.folder' "
            "and trashed = false"
        )
        try:
            response = (
                self.service.files()
                .list(q=query, fields="files(id,name)", pageSize=100)
                .execute()
            )
        except Exception as exc:
            self._handle_api_error(exc, f"list_folders(parent={root})")
        folders = response.get("files", [])

        result: list[DriveFolderInfo] = []
        for folder in folders:
            fid = folder["id"]
            folder_path = f"{parent_path}/{folder['name']}"

            try:
                video_resp = (
                    self.service.files()
                    .list(
                        q=(
                            f"'{fid}' in parents "
                            "and mimeType contains 'video/' "
                            "and trashed = false"
                        ),
                        fields="files(id)",
                        pageSize=1000,
                    )
                    .execute()
                )
            except Exception as exc:
                self._handle_api_error(exc, f"list_folders video_count(folder={fid})")
            video_count = len(video_resp.get("files", []))

            try:
                sub_resp = (
                    self.service.files()
                    .list(
                        q=(
                            f"'{fid}' in parents "
                            "and mimeType = 'application/vnd.google-apps.folder' "
                            "and trashed = false"
                        ),
                        fields="files(id)",
                        pageSize=1000,
                    )
                    .execute()
                )
            except Exception as exc:
                self._handle_api_error(exc, f"list_folders subfolder_count(folder={fid})")
            subfolder_count = len(sub_resp.get("files", []))

            result.append(
                DriveFolderInfo(
                    folder_id=fid,
                    name=folder["name"],
                    path=folder_path,
                    video_count=video_count,
                    subfolder_count=subfolder_count,
                )
            )

        return result

    def get_file_info(self, file_id: str) -> DriveVideoInfo:
        """Fetch metadata for a single Drive file by *file_id*."""
        self._ensure_authenticated()
        try:
            file_data = (
                self.service.files()
                .get(
                    fileId=file_id,
                    fields="id,name,mimeType,size,parents,modifiedTime",
                )
                .execute()
            )
        except Exception as exc:
            self._handle_api_error(exc, f"get_file_info({file_id})")
        folder_id = (file_data.get("parents") or [""])[0]
        folder_path = self._resolve_folder_path(folder_id) if folder_id else ""
        return self._file_to_video_info(file_data, folder_path)

    # -----------------------------------------------------------------------
    # Download
    # -----------------------------------------------------------------------

    def download_to_temp(
        self,
        file_id: str,
        filename: str,
        progress_callback: Callable[[float], None] | None = None,
    ) -> Path:
        """Download *file_id* to a unique temp directory and return the path.

        Raises :class:`DriveDownloadError` if the file exceeds
        ``config.google_drive_max_file_size_gb`` or if the download fails.
        The temp directory is cleaned up on error.
        """
        self._ensure_authenticated()

        # Size guard — fetch metadata first
        try:
            meta = (
                self.service.files()
                .get(fileId=file_id, fields="size,name")
                .execute()
            )
        except Exception as exc:
            self._handle_api_error(exc, f"download_to_temp({file_id})")
        size_bytes = int(meta.get("size", 0))
        max_bytes = self.config.google_drive_max_file_size_gb * 1024 ** 3
        if size_bytes > max_bytes:
            size_gb = size_bytes / 1024 ** 3
            raise DriveDownloadError(
                f"File '{filename}' is {size_gb:.2f} GB which exceeds the "
                f"{self.config.google_drive_max_file_size_gb} GB limit."
            )

        temp_dir = Path(self.config.google_drive_temp_dir) / str(uuid.uuid4())
        temp_dir.mkdir(parents=True, exist_ok=True)
        dest = temp_dir / filename

        try:
            request = self.service.files().get_media(fileId=file_id)
            chunk_size = 50 * 1024 * 1024  # 50 MB
            start = time.monotonic()
            with dest.open("wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=chunk_size)
                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    if progress_callback is not None and status is not None:
                        progress_callback(status.progress())
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise DriveDownloadError(
                f"Failed to download '{filename}': {exc}"
            ) from exc

        elapsed = time.monotonic() - start
        size_mb = size_bytes / 1024 ** 2
        speed_mbps = size_mb / elapsed if elapsed > 0 else 0
        logger.info(
            "Downloaded '%s' (%.1f MB) in %.1f s (%.1f MB/s)",
            filename,
            size_mb,
            elapsed,
            speed_mbps,
        )
        return dest
