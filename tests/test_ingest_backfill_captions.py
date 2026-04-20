"""Tests for AssetIngestor.backfill_captions + the assets backfill-captions CLI."""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image as _Image


def _make_asset_record(caption_text=None, caption_embedding=None):
    """Build a mock asset record with configurable caption fields."""
    from src.assets.database import AssetRecord
    return AssetRecord(
        file_path=f"/tmp/seed_{uuid.uuid4().hex}.mp4",
        filename="seed.mp4",
        id=uuid.uuid4(),
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_text=caption_text,
        caption_embedding=caption_embedding,
        tags=[],
        scene_type=None,
    )


def _patch_frames(ingestor):
    """Bypass ffmpeg — return 3 dummy PIL Images for any asset."""
    ingestor._backfill_extract_frames = lambda asset_id, file_path, n=3: [
        _Image.new("RGB", (32, 32)) for _ in range(n)
    ]


def test_backfill_captions_only_touches_null_rows(tmp_path):
    """Invariant #1: backfill UPDATE never overwrites an existing caption."""
    from src.assets.ingest import AssetIngestor

    with_cap_rec = _make_asset_record(
        caption_text="already here",
        caption_embedding=np.ones(1152, dtype=np.float32),
    )
    without_cap_rec = _make_asset_record()

    mock_db = MagicMock()
    mock_db.find_assets_without_captions.return_value = [
        (without_cap_rec.id, without_cap_rec.file_path),
    ]
    mock_db.get_by_id.return_value = without_cap_rec
    mock_db.update_asset_captions.return_value = True

    mock_embed = MagicMock()
    mock_embed.embed_text.return_value = np.zeros(1152, dtype=np.float32)

    captioner = MagicMock()
    captioner.caption_asset.return_value = "new caption"
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=mock_db, embedding_service=mock_embed,
        assets_dir=tmp_path,
        captioner=captioner,
    )
    _patch_frames(ingestor)

    n = ingestor.backfill_captions()

    assert n == 1
    # find_assets_without_captions already filtered — with_cap row never appears
    mock_db.update_asset_captions.assert_called_once()
    args, kwargs = mock_db.update_asset_captions.call_args
    assert (args[0] == without_cap_rec.id) or (kwargs.get("asset_id") == without_cap_rec.id)


def test_backfill_captions_is_idempotent(tmp_path):
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    # First call returns one asset, second call (after UPDATE) returns none
    asset_rec = _make_asset_record()
    mock_db.find_assets_without_captions.side_effect = [
        [(asset_rec.id, asset_rec.file_path)],
        [],
    ]
    mock_db.get_by_id.return_value = asset_rec
    mock_db.update_asset_captions.return_value = True

    mock_embed = MagicMock()
    mock_embed.embed_text.return_value = np.zeros(1152, dtype=np.float32)

    captioner = MagicMock()
    captioner.caption_asset.return_value = "c"
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=mock_db, embedding_service=mock_embed,
        assets_dir=tmp_path, captioner=captioner,
    )
    _patch_frames(ingestor)

    first = ingestor.backfill_captions()
    second = ingestor.backfill_captions()
    assert first == 1
    assert second == 0


def test_backfill_captions_continues_on_per_asset_failure(tmp_path, caplog):
    from src.assets.ingest import AssetIngestor

    a1 = _make_asset_record()
    a2 = _make_asset_record()

    mock_db = MagicMock()
    mock_db.find_assets_without_captions.return_value = [
        (a1.id, a1.file_path),
        (a2.id, a2.file_path),
    ]
    def _get(aid):
        return a1 if aid == a1.id else a2
    mock_db.get_by_id.side_effect = _get
    mock_db.update_asset_captions.return_value = True

    mock_embed = MagicMock()
    mock_embed.embed_text.return_value = np.zeros(1152, dtype=np.float32)

    captioner = MagicMock()
    captioner.caption_asset.side_effect = ["ok", RuntimeError("boom")]
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=mock_db, embedding_service=mock_embed,
        assets_dir=tmp_path, captioner=captioner,
    )
    _patch_frames(ingestor)

    n = ingestor.backfill_captions()
    assert n == 1
    assert any("backfill failed" in rec.message.lower() for rec in caplog.records)


def test_backfill_captions_dry_run_writes_nothing(tmp_path):
    from src.assets.ingest import AssetIngestor

    rec = _make_asset_record()
    mock_db = MagicMock()
    mock_db.find_assets_without_captions.return_value = [(rec.id, rec.file_path)]

    mock_embed = MagicMock()

    captioner = MagicMock()
    captioner.caption_asset.return_value = "would be written"
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=mock_db, embedding_service=mock_embed,
        assets_dir=tmp_path, captioner=captioner,
    )
    _patch_frames(ingestor)

    n = ingestor.backfill_captions(dry_run=True)
    assert n == 0
    captioner.caption_asset.assert_not_called()
    mock_db.update_asset_captions.assert_not_called()
