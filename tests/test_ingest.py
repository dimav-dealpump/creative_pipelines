"""Tests for src/assets/ingest.py — asset ingestor."""
from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.assets.database import SourceVideoRecord
from src.assets.ingest import IngestResult


def test_ingest_result_defaults():
    """IngestResult has expected fields."""
    sid = uuid.uuid4()
    result = IngestResult(
        source_video_id=sid,
        asset_ids=[uuid.uuid4()],
        scene_count=1,
        skipped=False,
    )
    assert result.source_video_id == sid
    assert len(result.asset_ids) == 1
    assert result.scene_count == 1
    assert result.skipped is False


def test_ingest_result_skipped():
    """IngestResult can represent a skipped ingest."""
    sid = uuid.uuid4()
    result = IngestResult(
        source_video_id=sid,
        asset_ids=[],
        scene_count=0,
        skipped=True,
    )
    assert result.skipped is True
    assert result.asset_ids == []
