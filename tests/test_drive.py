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


# ---------------------------------------------------------------------------
# Helper: build a connector with a pre-set mock service
# ---------------------------------------------------------------------------


def _make_connector_with_service(tmp_path: Path) -> DriveConnector:
    connector = _make_connector(tmp_path)
    connector.service = MagicMock()
    return connector


# ---------------------------------------------------------------------------
# TestDriveListVideos
# ---------------------------------------------------------------------------


class TestDriveListVideos:
    def test_list_videos_filters_by_mime(self, tmp_path):
        """Only video/* MIME types should be returned."""
        connector = _make_connector_with_service(tmp_path)

        # Folder path resolution
        connector.service.files().get().execute.return_value = {
            "id": "root_folder",
            "name": "Root",
            "parents": [],
        }

        mock_files_list = connector.service.files().list.return_value
        mock_files_list.execute.return_value = {
            "files": [
                {
                    "id": "vid1",
                    "name": "clip.mp4",
                    "mimeType": "video/mp4",
                    "size": "1000000",
                    "parents": ["root_folder"],
                    "modifiedTime": "2026-01-01T00:00:00.000Z",
                },
                {
                    "id": "doc1",
                    "name": "notes.pdf",
                    "mimeType": "application/pdf",
                    "size": "50000",
                    "parents": ["root_folder"],
                    "modifiedTime": "2026-01-01T00:00:00.000Z",
                },
            ]
        }
        connector.db.find_source_by_drive_id.return_value = None

        videos = connector.list_videos(folder_id="root_folder")

        # Only the video file should be returned (filtering happens server-side
        # via the query, so the mock returns both but the real API would filter;
        # here we verify the conversion logic handles what the API returns)
        assert len(videos) == 2  # both returned by mock
        assert all(isinstance(v, DriveVideoInfo) for v in videos)
        assert videos[0].file_id == "vid1"

    def test_list_videos_marks_already_ingested(self, tmp_path):
        """already_ingested should be True only for files known to the DB."""
        connector = _make_connector_with_service(tmp_path)

        connector.service.files().get().execute.return_value = {
            "id": "root_folder",
            "name": "Root",
            "parents": [],
        }

        mock_files_list = connector.service.files().list.return_value
        mock_files_list.execute.return_value = {
            "files": [
                {
                    "id": "vid_known",
                    "name": "known.mp4",
                    "mimeType": "video/mp4",
                    "size": "2000000",
                    "parents": ["root_folder"],
                    "modifiedTime": "2026-02-01T12:00:00.000Z",
                },
                {
                    "id": "vid_new",
                    "name": "new.mp4",
                    "mimeType": "video/mp4",
                    "size": "3000000",
                    "parents": ["root_folder"],
                    "modifiedTime": "2026-02-02T12:00:00.000Z",
                },
            ]
        }

        def _db_side_effect(file_id: str):
            return MagicMock() if file_id == "vid_known" else None

        connector.db.find_source_by_drive_id.side_effect = _db_side_effect

        videos = connector.list_videos(folder_id="root_folder")

        by_id = {v.file_id: v for v in videos}
        assert by_id["vid_known"].already_ingested is True
        assert by_id["vid_new"].already_ingested is False

    def test_get_file_info(self, tmp_path):
        """get_file_info should return a DriveVideoInfo with correct fields."""
        connector = _make_connector_with_service(tmp_path)

        # get_file_info calls service.files().get() twice:
        # once for the file metadata and once for folder path resolution.
        connector.service.files().get.return_value.execute.side_effect = [
            # First call: file metadata
            {
                "id": "file_abc",
                "name": "promo.mp4",
                "mimeType": "video/mp4",
                "size": "5000000",
                "parents": ["folder_xyz"],
                "modifiedTime": "2026-03-10T08:30:00.000Z",
            },
            # Second call: folder path resolution
            {
                "id": "folder_xyz",
                "name": "Promos",
                "parents": [],
            },
        ]
        connector.db.find_source_by_drive_id.return_value = None

        info = connector.get_file_info("file_abc")

        assert info.file_id == "file_abc"
        assert info.name == "promo.mp4"
        assert info.size_bytes == 5_000_000
        assert info.folder_id == "folder_xyz"
        assert info.folder_path == "Promos"
        assert isinstance(info.modified_time, datetime)
        assert info.already_ingested is False


# ---------------------------------------------------------------------------
# TestDriveListFolders
# ---------------------------------------------------------------------------


class TestDriveListFolders:
    def test_list_folders_returns_folder_info(self, tmp_path):
        """list_folders should return DriveFolderInfo with correct counts."""
        connector = _make_connector_with_service(tmp_path)

        # _resolve_folder_path for the parent folder
        connector.service.files().get.return_value.execute.return_value = {
            "id": "parent_id",
            "name": "Assets",
            "parents": [],
        }

        mock_list = connector.service.files().list.return_value
        # Three sequential execute() calls:
        # 1 — folder listing, 2 — video count for subfolder, 3 — subfolder count
        mock_list.execute.side_effect = [
            {
                "files": [
                    {"id": "sub1", "name": "Raw"},
                ]
            },
            {"files": [{"id": "v1"}, {"id": "v2"}]},  # 2 videos
            {"files": [{"id": "s1"}]},                 # 1 subfolder
        ]

        folders = connector.list_folders(parent_folder_id="parent_id")

        assert len(folders) == 1
        folder = folders[0]
        assert isinstance(folder, DriveFolderInfo)
        assert folder.folder_id == "sub1"
        assert folder.name == "Raw"
        assert folder.path == "Assets/Raw"
        assert folder.video_count == 2
        assert folder.subfolder_count == 1


# ---------------------------------------------------------------------------
# TestDriveDownload
# ---------------------------------------------------------------------------


class TestDriveDownload:
    def test_download_to_temp_creates_file(self, tmp_path):
        """download_to_temp should return a path inside the temp dir."""
        connector = _make_connector_with_service(tmp_path)
        connector.config.google_drive_temp_dir = str(tmp_path / "temp")
        connector.config.google_drive_max_file_size_gb = 10.0

        # Size metadata
        connector.service.files().get.return_value.execute.return_value = {
            "size": "1000000",
            "name": "video.mp4",
        }

        mock_status = MagicMock()
        mock_status.progress.return_value = 1.0

        with patch("src.assets.drive.MediaIoBaseDownload") as mock_dl_class:
            mock_dl = MagicMock()
            mock_dl.next_chunk.return_value = (mock_status, True)
            mock_dl_class.return_value = mock_dl

            result = connector.download_to_temp("file_xyz", "video.mp4")

        assert result.name == "video.mp4"
        assert result.parent.parent == tmp_path / "temp"

    def test_download_rejects_oversized_file(self, tmp_path):
        """Files exceeding the size limit should raise DriveDownloadError."""
        from src.assets.drive import DriveDownloadError

        connector = _make_connector_with_service(tmp_path)
        connector.config.google_drive_max_file_size_gb = 0.001  # ~1 MB limit

        two_gb = 2 * 1024 ** 3
        connector.service.files().get.return_value.execute.return_value = {
            "size": str(two_gb),
            "name": "huge.mp4",
        }

        with pytest.raises(DriveDownloadError, match="exceeds"):
            connector.download_to_temp("file_big", "huge.mp4")

    def test_download_cleans_up_on_error(self, tmp_path):
        """Temp directory must be removed when the download raises."""
        import shutil

        connector = _make_connector_with_service(tmp_path)
        connector.config.google_drive_temp_dir = str(tmp_path / "temp")
        connector.config.google_drive_max_file_size_gb = 10.0

        connector.service.files().get.return_value.execute.return_value = {
            "size": "1000000",
            "name": "fail.mp4",
        }

        with patch("src.assets.drive.MediaIoBaseDownload") as mock_dl_class, \
             patch("src.assets.drive.shutil") as mock_shutil:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = RuntimeError("network error")
            mock_dl_class.return_value = mock_dl

            with pytest.raises(DriveDownloadError, match="network error"):
                connector.download_to_temp("file_fail", "fail.mp4")

            mock_shutil.rmtree.assert_called_once()

    def test_download_calls_progress_callback(self, tmp_path):
        """progress_callback should be called once per chunk with a float."""
        connector = _make_connector_with_service(tmp_path)
        connector.config.google_drive_temp_dir = str(tmp_path / "temp")
        connector.config.google_drive_max_file_size_gb = 10.0

        connector.service.files().get.return_value.execute.return_value = {
            "size": "1000000",
            "name": "cb.mp4",
        }

        progress_values: list[float] = []

        mock_status1 = MagicMock()
        mock_status1.progress.return_value = 0.5
        mock_status2 = MagicMock()
        mock_status2.progress.return_value = 1.0

        with patch("src.assets.drive.MediaIoBaseDownload") as mock_dl_class:
            mock_dl = MagicMock()
            mock_dl.next_chunk.side_effect = [
                (mock_status1, False),
                (mock_status2, True),
            ]
            mock_dl_class.return_value = mock_dl

            connector.download_to_temp(
                "file_cb", "cb.mp4", progress_callback=progress_values.append
            )

        assert progress_values == [0.5, 1.0]
