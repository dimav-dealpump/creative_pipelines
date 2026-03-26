"""Tests for src/assets/drive.py — Google Drive connector."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.assets.drive import (
    DriveAuthError,
    DriveConnector,
    DriveDownloadError,
    DriveFolderInfo,
    DriveNotFoundError,
    DriveQuotaError,
    DriveVideoInfo,
)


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


class TestDriveAuthentication:
    def test_authenticate_creates_service(self, tmp_path):
        connector = _make_connector(tmp_path)
        creds_path = tmp_path / "credentials.json"
        creds_path.write_text("{}")

        mock_creds = MagicMock()
        mock_creds.valid = True

        with patch("src.assets.drive.Credentials") as mock_creds_class, \
             patch("src.assets.drive.build") as mock_build:
            mock_creds_class.from_authorized_user_file.return_value = mock_creds
            mock_build.return_value = MagicMock()

            token_path = tmp_path / "token.json"
            token_path.write_text("{}")

            connector.authenticate()
            assert connector.service is not None
            mock_build.assert_called_once()

    def test_authenticate_raises_without_credentials(self, tmp_path):
        connector = _make_connector(tmp_path)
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
        mock_creds.to_json.return_value = "{}"

        with patch("src.assets.drive.Credentials") as mock_creds_class, \
             patch("src.assets.drive.build") as mock_build, \
             patch("src.assets.drive.Request") as mock_request:
            mock_creds_class.from_authorized_user_file.return_value = mock_creds
            mock_build.return_value = MagicMock()

            connector.authenticate()
            mock_creds.refresh.assert_called_once()
            assert connector.service is not None
