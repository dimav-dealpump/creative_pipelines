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
            else:
                creds = None

        if not creds:
            from google_auth_oauthlib.flow import InstalledAppFlow
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), _SCOPES)
            creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json())

        self.service = build("drive", "v3", credentials=creds)
        logger.info("Google Drive authenticated successfully")
