"""Tests for src/assets/database.py — asset database with pgvector."""
from __future__ import annotations

import os
import uuid

import numpy as np
import pytest

from src.assets.database import (
    AssetCharacterRecord,
    AssetRecord,
    CharacterFaceSampleRecord,
    CharacterRecord,
    GeneratedVideoRecord,
    KeyframeRecord,
    SourceVideoRecord,
)

# ---------------------------------------------------------------------------
# Skip marker
# ---------------------------------------------------------------------------
#
# The ``db`` fixture performs an unconditional ``DELETE FROM`` on every table it
# knows about at teardown. That is fine for an isolated test database and
# catastrophic for a shared/dev one. Tests gate on ``TEST_DATABASE_URL`` so
# the fixture can *never* accidentally consume ``DATABASE_URL``. To run the DB
# tests, create a dedicated database (e.g. ``creative_pipeline_test``) and
# point ``TEST_DATABASE_URL`` at it.

requires_db = pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="TEST_DATABASE_URL not set or not PostgreSQL",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_asset_with_embeddings(
    path: str,
    content_dir: float = 0.0,
    style_dir: float = 0.0,
) -> AssetRecord:
    """Create an AssetRecord with deterministic embeddings pushed in specified directions.

    content_dir and style_dir shift the first element of the embedding to create
    controlled similarity differences between assets.
    """
    content = np.zeros(1152, dtype=np.float32)
    content[0] = 1.0 + content_dir
    content[1] = 0.5
    norm = np.linalg.norm(content)
    if norm > 0:
        content = content / norm

    style = np.zeros(149, dtype=np.float32)
    style[0] = 1.0 + style_dir
    style[1] = 0.3
    norm = np.linalg.norm(style)
    if norm > 0:
        style = style / norm

    return AssetRecord(
        file_path=path,
        filename=path.split("/")[-1],
        content_embedding=content,
        style_embedding=style,
        duration_seconds=5.0,
        scene_type="action",
        tags=["test", "generated"],
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db():
    """Create an AssetDatabase against TEST_DATABASE_URL, migrate, yield, then clean up.

    Refuses to run if ``TEST_DATABASE_URL`` matches ``DATABASE_URL``, since the
    teardown below DELETEs every row on every tracked table.
    """
    from src.assets.database import AssetDatabase

    test_url = os.environ.get("TEST_DATABASE_URL", "")
    prod_url = os.environ.get("DATABASE_URL", "")
    if test_url and prod_url and test_url == prod_url:
        raise RuntimeError(
            "TEST_DATABASE_URL must differ from DATABASE_URL — the db fixture "
            "DELETEs all rows at teardown and would destroy non-test data."
        )
    database = AssetDatabase(test_url)
    database.migrate()
    yield database
    # Clean up — child tables must be deleted before parents (FK constraint)
    with database._conn() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM generated_videos;")
        cur.execute("DELETE FROM asset_keyframes;")
        cur.execute("DELETE FROM character_face_samples;")
        cur.execute("DELETE FROM asset_characters;")
        cur.execute("DELETE FROM assets;")
        cur.execute("DELETE FROM source_videos;")
        cur.execute("DELETE FROM characters;")
    database.close()


# ---------------------------------------------------------------------------
# Dataclass defaults (no DB required)
# ---------------------------------------------------------------------------


def test_source_video_record_defaults():
    """SourceVideoRecord has sensible defaults."""
    rec = SourceVideoRecord(file_path="/test.mp4", filename="test.mp4")
    assert rec.id is None
    assert rec.file_path == "/test.mp4"
    assert rec.filename == "test.mp4"
    assert rec.duration_seconds is None
    assert rec.resolution_w is None
    assert rec.resolution_h is None
    assert rec.fps is None
    assert rec.file_size_bytes is None
    assert rec.scene_count == 0
    assert rec.scene_threshold == 27.0
    assert rec.ingested_at is None
    assert rec.metadata == {}


def test_asset_record_defaults():
    """AssetRecord has sensible defaults."""
    rec = AssetRecord(file_path="/scene.mp4", filename="scene.mp4")
    assert rec.id is None
    assert rec.file_path == "/scene.mp4"
    assert rec.filename == "scene.mp4"
    assert rec.source_video_id is None
    assert rec.scene_index is None
    assert rec.start_sec is None
    assert rec.end_sec is None
    assert rec.duration_seconds is None
    assert rec.content_embedding is None
    assert rec.style_embedding is None
    assert rec.scene_type is None
    assert rec.tags == []
    assert rec.source is None
    assert rec.created_at is None
    assert rec.metadata == {}


# ---------------------------------------------------------------------------
# Connection and migration
# ---------------------------------------------------------------------------


@requires_db
def test_database_connects(db):
    """Database pool is created and usable."""
    assert db._pool is not None
    # Verify we can get a connection
    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT 1;")
        assert cur.fetchone()[0] == 1


@requires_db
def test_migrate_creates_tables(db):
    """migrate() creates source_videos and assets tables."""
    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN ('source_videos', 'assets');"
        )
        tables = {row[0] for row in cur.fetchall()}
    assert "source_videos" in tables
    assert "assets" in tables


@requires_db
def test_migrate_is_idempotent(db):
    """Calling migrate() twice does not raise errors."""
    db.migrate()  # Already called once in fixture; call again
    # If we get here without error, idempotency is confirmed


# ---------------------------------------------------------------------------
# Source video CRUD
# ---------------------------------------------------------------------------


@requires_db
def test_insert_source_video(db):
    """Insert and retrieve a source video."""
    rec = SourceVideoRecord(
        file_path="/videos/test.mp4",
        filename="test.mp4",
        duration_seconds=120.5,
        resolution_w=1920,
        resolution_h=1080,
        fps=29.97,
        file_size_bytes=50_000_000,
        scene_count=5,
        metadata={"codec": "h264"},
    )
    vid_id = db.insert_source_video(rec)
    assert isinstance(vid_id, uuid.UUID)

    retrieved = db.get_source_video(vid_id)
    assert retrieved is not None
    assert retrieved.file_path == "/videos/test.mp4"
    assert retrieved.filename == "test.mp4"
    assert retrieved.duration_seconds == pytest.approx(120.5)
    assert retrieved.resolution_w == 1920
    assert retrieved.resolution_h == 1080
    assert retrieved.fps == pytest.approx(29.97)
    assert retrieved.file_size_bytes == 50_000_000
    assert retrieved.scene_count == 5
    assert retrieved.metadata == {"codec": "h264"}
    assert retrieved.ingested_at is not None


@requires_db
def test_get_source_video_not_found(db):
    """get_source_video returns None for unknown ID."""
    result = db.get_source_video(uuid.uuid4())
    assert result is None


@requires_db
def test_find_source_by_hash(db):
    """find_source_by_hash returns the source video matching the hash."""
    rec = SourceVideoRecord(
        file_path="/videos/hashed.mp4",
        filename="hashed.mp4",
        metadata={"file_hash": "abc123"},
    )
    vid_id = db.insert_source_video(rec)

    found = db.find_source_by_hash("abc123")
    assert found is not None
    assert found.id == vid_id

    # Non-existent hash returns None
    assert db.find_source_by_hash("nonexistent") is None


@requires_db
def test_update_scene_count(db):
    """update_scene_count sets the scene_count on a source video."""
    rec = SourceVideoRecord(
        file_path="/videos/scene_count.mp4",
        filename="scene_count.mp4",
    )
    vid_id = db.insert_source_video(rec)

    db.update_scene_count(vid_id, 5)

    updated = db.get_source_video(vid_id)
    assert updated.scene_count == 5


# ---------------------------------------------------------------------------
# Asset CRUD
# ---------------------------------------------------------------------------


@requires_db
def test_insert_asset(db):
    """Insert and retrieve an asset with embeddings."""
    asset = _make_asset_with_embeddings("/clips/scene_001.mp4")
    asset_id = db.insert_asset(asset)
    assert isinstance(asset_id, uuid.UUID)

    retrieved = db.get_by_id(asset_id)
    assert retrieved is not None
    assert retrieved.file_path == "/clips/scene_001.mp4"
    assert retrieved.content_embedding is not None
    assert retrieved.content_embedding.shape == (1152,)
    assert retrieved.style_embedding is not None
    assert retrieved.style_embedding.shape == (149,)
    # Check values are close to originals
    np.testing.assert_allclose(
        retrieved.content_embedding, asset.content_embedding, atol=1e-5,
    )
    np.testing.assert_allclose(
        retrieved.style_embedding, asset.style_embedding, atol=1e-5,
    )


@requires_db
def test_insert_asset_with_source_video(db):
    """Asset can reference a source video via FK."""
    src = SourceVideoRecord(
        file_path="/videos/source.mp4",
        filename="source.mp4",
        duration_seconds=60.0,
    )
    src_id = db.insert_source_video(src)

    asset = _make_asset_with_embeddings("/clips/scene_from_source.mp4")
    asset.source_video_id = src_id
    asset.scene_index = 0
    asset_id = db.insert_asset(asset)

    retrieved = db.get_by_id(asset_id)
    assert retrieved is not None
    assert retrieved.source_video_id == src_id
    assert retrieved.scene_index == 0


@requires_db
def test_get_by_id_not_found(db):
    """get_by_id returns None for unknown ID."""
    result = db.get_by_id(uuid.uuid4())
    assert result is None


@requires_db
def test_get_scenes_for_source(db):
    """Get all scenes linked to a source video."""
    src = SourceVideoRecord(
        file_path="/videos/multi_scene.mp4",
        filename="multi_scene.mp4",
    )
    src_id = db.insert_source_video(src)

    for i in range(3):
        asset = _make_asset_with_embeddings(f"/clips/multi_scene_{i}.mp4")
        asset.source_video_id = src_id
        asset.scene_index = i
        db.insert_asset(asset)

    scenes = db.get_scenes_for_source(src_id)
    assert len(scenes) == 3
    assert [s.scene_index for s in scenes] == [0, 1, 2]


@requires_db
def test_count(db):
    """count() reflects inserted assets."""
    assert db.count() == 0

    db.insert_asset(_make_asset_with_embeddings("/clips/count_a.mp4"))
    db.insert_asset(_make_asset_with_embeddings("/clips/count_b.mp4"))
    assert db.count() == 2


@requires_db
def test_list_tags(db):
    """list_tags returns unique tags across all assets."""
    a1 = _make_asset_with_embeddings("/clips/tags_a.mp4")
    a1.tags = ["action", "outdoor"]
    db.insert_asset(a1)

    a2 = _make_asset_with_embeddings("/clips/tags_b.mp4")
    a2.tags = ["outdoor", "night"]
    db.insert_asset(a2)

    tags = db.list_tags()
    assert set(tags) == {"action", "outdoor", "night"}


@requires_db
def test_count_source_videos(db):
    """count_source_videos() reflects inserted source videos."""
    assert db.count_source_videos() == 0

    db.insert_source_video(SourceVideoRecord(
        file_path="/videos/sv_count_a.mp4",
        filename="sv_count_a.mp4",
    ))
    assert db.count_source_videos() == 1

    db.insert_source_video(SourceVideoRecord(
        file_path="/videos/sv_count_b.mp4",
        filename="sv_count_b.mp4",
    ))
    assert db.count_source_videos() == 2


@requires_db
def test_list_tags_with_counts(db):
    """list_tags_with_counts returns (tag, count) tuples sorted by count desc."""
    a1 = _make_asset_with_embeddings("/clips/twc_a.mp4")
    a1.tags = ["action", "outdoor"]
    db.insert_asset(a1)

    a2 = _make_asset_with_embeddings("/clips/twc_b.mp4")
    a2.tags = ["outdoor", "night"]
    db.insert_asset(a2)

    a3 = _make_asset_with_embeddings("/clips/twc_c.mp4")
    a3.tags = ["outdoor"]
    db.insert_asset(a3)

    result = db.list_tags_with_counts()

    # Result is a list of (str, int) tuples
    assert all(isinstance(tag, str) and isinstance(cnt, int) for tag, cnt in result)

    counts = dict(result)
    assert counts["outdoor"] == 3
    assert counts["action"] == 1
    assert counts["night"] == 1

    # Sorted by count descending: outdoor (3) must come first
    assert result[0] == ("outdoor", 3)


# ---------------------------------------------------------------------------
# Content search
# ---------------------------------------------------------------------------


@requires_db
def test_search_by_content(db):
    """search_by_content returns results ordered by cosine similarity."""
    # Create assets with different content directions
    close = _make_asset_with_embeddings("/clips/close.mp4", content_dir=0.0)
    mid = _make_asset_with_embeddings("/clips/mid.mp4", content_dir=1.0)
    far = _make_asset_with_embeddings("/clips/far.mp4", content_dir=5.0)

    db.insert_asset(close)
    db.insert_asset(mid)
    db.insert_asset(far)

    # Query with close's embedding — close should be first
    results = db.search_by_content(close.content_embedding, limit=3)
    assert len(results) == 3
    assert results[0].file_path == "/clips/close.mp4"


@requires_db
def test_search_by_content_with_filters(db):
    """search_by_content respects scene_type and tag filters."""
    a1 = _make_asset_with_embeddings("/clips/filt_a.mp4")
    a1.scene_type = "action"
    a1.tags = ["outdoor"]
    db.insert_asset(a1)

    a2 = _make_asset_with_embeddings("/clips/filt_b.mp4", content_dir=0.1)
    a2.scene_type = "dialogue"
    a2.tags = ["indoor"]
    db.insert_asset(a2)

    # Filter by scene_type
    results = db.search_by_content(
        a1.content_embedding, limit=10, filters={"scene_type": "action"},
    )
    assert len(results) == 1
    assert results[0].file_path == "/clips/filt_a.mp4"

    # Filter by tags
    results = db.search_by_content(
        a1.content_embedding, limit=10, filters={"tags": ["indoor"]},
    )
    assert len(results) == 1
    assert results[0].file_path == "/clips/filt_b.mp4"


@requires_db
def test_search_by_content_duration_filter(db):
    """search_by_content respects min_duration filter."""
    short = _make_asset_with_embeddings("/clips/short.mp4")
    short.duration_seconds = 2.0
    db.insert_asset(short)

    long = _make_asset_with_embeddings("/clips/long.mp4", content_dir=0.1)
    long.duration_seconds = 10.0
    db.insert_asset(long)

    results = db.search_by_content(
        short.content_embedding, limit=10, filters={"min_duration": 5.0},
    )
    assert len(results) == 1
    assert results[0].file_path == "/clips/long.mp4"


@requires_db
def test_search_by_content_with_scores(db):
    """search_by_content_with_scores returns (AssetRecord, float) tuples ordered by score."""
    close = _make_asset_with_embeddings("/clips/scored_close.mp4", content_dir=0.0)
    far = _make_asset_with_embeddings("/clips/scored_far.mp4", content_dir=5.0)

    db.insert_asset(close)
    db.insert_asset(far)

    results = db.search_by_content_with_scores(close.content_embedding, limit=2)

    assert len(results) == 2
    # Each result is a (AssetRecord, float) tuple
    asset_0, score_0 = results[0]
    asset_1, score_1 = results[1]

    assert asset_0.file_path == "/clips/scored_close.mp4"
    assert asset_1.file_path == "/clips/scored_far.mp4"

    # Scores are floats in [0, 1], descending order
    assert isinstance(score_0, float)
    assert isinstance(score_1, float)
    assert 0.0 <= score_1 <= score_0 <= 1.0
    # Close should have higher score than far
    assert score_0 > score_1


@requires_db
def test_search_by_content_with_scores_filters(db):
    """search_by_content_with_scores works correctly with filters active."""
    a1 = _make_asset_with_embeddings("/clips/scored_tagged.mp4", content_dir=0.0)
    a1.tags = ["outdoor"]
    db.insert_asset(a1)

    a2 = _make_asset_with_embeddings("/clips/scored_untagged.mp4", content_dir=0.1)
    a2.tags = ["indoor"]
    db.insert_asset(a2)

    # Filter by tags — should only return the matching asset
    results = db.search_by_content_with_scores(
        a1.content_embedding, limit=10, filters={"tags": ["outdoor"]},
    )
    assert len(results) == 1
    asset, score = results[0]
    assert asset.file_path == "/clips/scored_tagged.mp4"
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Style search
# ---------------------------------------------------------------------------


@requires_db
def test_search_by_style(db):
    """search_by_style returns results ordered by style similarity."""
    close = _make_asset_with_embeddings("/clips/style_close.mp4", style_dir=0.0)
    far = _make_asset_with_embeddings("/clips/style_far.mp4", style_dir=5.0)

    db.insert_asset(close)
    db.insert_asset(far)

    results = db.search_by_style(close.style_embedding, limit=2)
    assert len(results) == 2
    assert results[0].file_path == "/clips/style_close.mp4"


@requires_db
def test_search_by_style_min_similarity(db):
    """search_by_style filters by minimum similarity threshold."""
    close = _make_asset_with_embeddings("/clips/sim_close.mp4", style_dir=0.0)
    far = _make_asset_with_embeddings("/clips/sim_far.mp4", style_dir=10.0)

    db.insert_asset(close)
    db.insert_asset(far)

    # High threshold should filter out the dissimilar asset
    results = db.search_by_style(close.style_embedding, limit=10, min_similarity=0.99)
    assert len(results) == 1
    assert results[0].file_path == "/clips/sim_close.mp4"


# ---------------------------------------------------------------------------
# Two-stage search
# ---------------------------------------------------------------------------


@requires_db
def test_search_two_stage_without_style(db):
    """Without style_anchor, two-stage search falls back to content-only."""
    a1 = _make_asset_with_embeddings("/clips/twostage_a.mp4", content_dir=0.0)
    a2 = _make_asset_with_embeddings("/clips/twostage_b.mp4", content_dir=2.0)

    db.insert_asset(a1)
    db.insert_asset(a2)

    results = db.search_two_stage(a1.content_embedding, style_anchor=None, limit=2)
    assert len(results) == 2
    assert results[0].file_path == "/clips/twostage_a.mp4"


@requires_db
def test_search_two_stage_with_style(db):
    """Two-stage search blends content and style scores, changing ranking order."""
    # Asset a: best in content, worst in style
    a = _make_asset_with_embeddings(
        "/clips/blend_a.mp4", content_dir=0.0, style_dir=5.0,
    )
    # Asset b: worst in content, best in style
    b = _make_asset_with_embeddings(
        "/clips/blend_b.mp4", content_dir=5.0, style_dir=0.0,
    )

    db.insert_asset(a)
    db.insert_asset(b)

    # Query: content close to a, style close to b
    query_content = a.content_embedding
    query_style = b.style_embedding

    # With low style_weight (content dominates), a should rank first
    results_content = db.search_two_stage(
        query_content, style_anchor=query_style, limit=2, style_weight=0.1,
    )
    assert results_content[0].file_path == "/clips/blend_a.mp4"
    assert results_content[1].file_path == "/clips/blend_b.mp4"

    # With high style_weight (style dominates), b should rank first
    results_style = db.search_two_stage(
        query_content, style_anchor=query_style, limit=2, style_weight=0.9,
    )
    assert results_style[0].file_path == "/clips/blend_b.mp4"
    assert results_style[1].file_path == "/clips/blend_a.mp4"


# ---------------------------------------------------------------------------
# Delete operations
# ---------------------------------------------------------------------------


@requires_db
def test_delete_asset(db):
    """delete_asset removes the row."""
    asset = _make_asset_with_embeddings("/clips/to_delete.mp4")
    asset_id = db.insert_asset(asset)

    assert db.get_by_id(asset_id) is not None
    db.delete_asset(asset_id)
    assert db.get_by_id(asset_id) is None


@requires_db
def test_delete_source_video_no_cascade(db):
    """Deleting source video without cascade nulls the asset FK."""
    src = SourceVideoRecord(
        file_path="/videos/del_src.mp4",
        filename="del_src.mp4",
    )
    src_id = db.insert_source_video(src)

    asset = _make_asset_with_embeddings("/clips/del_linked.mp4")
    asset.source_video_id = src_id
    asset_id = db.insert_asset(asset)

    db.delete_source_video(src_id, cascade=False)

    assert db.get_source_video(src_id) is None
    # Asset should still exist but with source_video_id set to NULL
    remaining = db.get_by_id(asset_id)
    assert remaining is not None
    assert remaining.source_video_id is None


@requires_db
def test_delete_source_video_cascade(db):
    """Deleting source video with cascade removes linked assets too."""
    src = SourceVideoRecord(
        file_path="/videos/cascade_src.mp4",
        filename="cascade_src.mp4",
    )
    src_id = db.insert_source_video(src)

    asset = _make_asset_with_embeddings("/clips/cascade_linked.mp4")
    asset.source_video_id = src_id
    asset_id = db.insert_asset(asset)

    db.delete_source_video(src_id, cascade=True)

    assert db.get_source_video(src_id) is None
    assert db.get_by_id(asset_id) is None


# ---------------------------------------------------------------------------
# List methods
# ---------------------------------------------------------------------------


@requires_db
def test_list_assets_returns_list(db):
    """list_assets returns a list of AssetRecord objects."""
    results = db.list_assets(page=1, page_size=10)
    assert isinstance(results, list)


@requires_db
def test_list_assets_pagination(db):
    """list_assets respects page and page_size parameters."""
    for i in range(5):
        db.insert_asset(_make_asset_with_embeddings(f"/clips/paged_{i}.mp4"))

    page1 = db.list_assets(page=1, page_size=3)
    page2 = db.list_assets(page=2, page_size=3)

    assert len(page1) == 3
    assert len(page2) == 2
    # No overlap between pages
    paths_p1 = {a.file_path for a in page1}
    paths_p2 = {a.file_path for a in page2}
    assert paths_p1.isdisjoint(paths_p2)


@requires_db
def test_list_assets_ordered_by_created_at_desc(db):
    """list_assets returns assets ordered by created_at descending."""
    for i in range(3):
        db.insert_asset(_make_asset_with_embeddings(f"/clips/ordered_{i}.mp4"))

    results = db.list_assets(page=1, page_size=10)
    assert len(results) == 3
    # Most recently created comes first
    dates = [a.created_at for a in results if a.created_at is not None]
    assert dates == sorted(dates, reverse=True)


@requires_db
def test_list_source_videos_returns_list(db):
    """list_source_videos returns a list of SourceVideoRecord objects."""
    results = db.list_source_videos()
    assert isinstance(results, list)


@requires_db
def test_list_source_videos_content(db):
    """list_source_videos returns all inserted source videos."""
    db.insert_source_video(SourceVideoRecord(
        file_path="/videos/list_sv_a.mp4",
        filename="list_sv_a.mp4",
    ))
    db.insert_source_video(SourceVideoRecord(
        file_path="/videos/list_sv_b.mp4",
        filename="list_sv_b.mp4",
    ))

    results = db.list_source_videos()
    assert len(results) == 2
    paths = {r.file_path for r in results}
    assert "/videos/list_sv_a.mp4" in paths
    assert "/videos/list_sv_b.mp4" in paths


@requires_db
def test_list_source_videos_ordered_by_ingested_at_desc(db):
    """list_source_videos returns source videos ordered by ingested_at descending."""
    for i in range(3):
        db.insert_source_video(SourceVideoRecord(
            file_path=f"/videos/ordered_sv_{i}.mp4",
            filename=f"ordered_sv_{i}.mp4",
        ))

    results = db.list_source_videos()
    assert len(results) == 3
    dates = [r.ingested_at for r in results if r.ingested_at is not None]
    assert dates == sorted(dates, reverse=True)


# ---------------------------------------------------------------------------
# Text search (mocked embedding service)
# ---------------------------------------------------------------------------


@requires_db
def test_search_by_text(db):
    """search_by_text embeds text then delegates to search_two_stage."""
    from unittest.mock import MagicMock

    asset = _make_asset_with_embeddings("/clips/text_search.mp4")
    db.insert_asset(asset)

    mock_service = MagicMock()
    mock_service.embed_text.return_value = asset.content_embedding

    results = db.search_by_text("test query", mock_service, limit=5)
    mock_service.embed_text.assert_called_once_with("test query")
    assert len(results) >= 1
    assert results[0].file_path == "/clips/text_search.mp4"


# ---------------------------------------------------------------------------
# Drive columns
# ---------------------------------------------------------------------------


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


class TestGeneratedVideoDataclass:
    """Tests for GeneratedVideoRecord (no DB required)."""

    def test_defaults(self):
        record = GeneratedVideoRecord()
        assert record.status == "draft"
        assert record.platform == "meta"
        assert record.total_cost == 0.0
        assert record.hook_asset_ids == []
        assert record.settings == {}
        assert record.segments == []
        assert record.costs == {}
        assert record.metadata == {}

    def test_custom_fields(self):
        record = GeneratedVideoRecord(
            platform="tiktok",
            actual_duration=28.5,
            style_coherence=0.85,
            total_cost=0.02,
            hook_asset_ids=[uuid.uuid4()],
            settings={"caption_style": "bold_white"},
            segments=[{"type": "hook", "asset_count": 2}],
            costs={"brief_processing": 0.01, "voiceover": 0.01},
        )
        assert record.platform == "tiktok"
        assert record.actual_duration == 28.5
        assert len(record.hook_asset_ids) == 1


@requires_db
class TestGeneratedVideoCRUD:
    """Tests for generated_videos DB operations."""

    def test_insert_and_retrieve(self, db):
        hook_id = uuid.uuid4()
        record = GeneratedVideoRecord(
            platform="meta",
            output_path="output/ad_test.mp4",
            actual_duration=29.5,
            style_coherence=0.78,
            total_cost=0.017,
            hook_asset_ids=[hook_id],
            settings={
                "caption_style": "bold_white",
                "voice_id": "test123",
                "duration_target": 30,
                "style_consistency": 0.4,
                "anchor_mode": "first_clip",
            },
            segments=[
                {
                    "type": "hook",
                    "search_queries": ["energetic opener"],
                    "target_duration": 5.0,
                    "actual_duration": 5.2,
                    "asset_count": 1,
                    "avg_content_score": 0.73,
                    "avg_style_score": 0.61,
                    "assets": [
                        {
                            "asset_id": str(uuid.uuid4()),
                            "content_score": 0.73,
                            "style_score": 0.61,
                            "duration": 5.2,
                            "tags": ["fitness"],
                        }
                    ],
                }
            ],
            costs={"brief_processing": 0.002, "voiceover": 0.015, "render_time_seconds": 8.1},
        )
        vid = db.insert_generated_video(record)
        assert vid is not None

        fetched = db.get_generated_video(vid)
        assert fetched is not None
        assert fetched.status == "draft"
        assert fetched.platform == "meta"
        assert fetched.actual_duration == 29.5
        assert fetched.style_coherence == 0.78
        assert abs(fetched.total_cost - 0.017) < 0.001
        assert len(fetched.hook_asset_ids) == 1
        assert fetched.hook_asset_ids[0] == hook_id
        # JSONB roundtrip
        assert fetched.settings["caption_style"] == "bold_white"
        assert len(fetched.segments) == 1
        assert fetched.segments[0]["type"] == "hook"
        assert fetched.segments[0]["assets"][0]["tags"] == ["fitness"]
        assert fetched.costs["render_time_seconds"] == 8.1

    def test_update_status(self, db):
        record = GeneratedVideoRecord(platform="meta")
        vid = db.insert_generated_video(record)
        fetched = db.get_generated_video(vid)
        assert fetched.status == "draft"
        assert fetched.updated_at is None

        db.update_generated_video_status(vid, "approved")
        fetched = db.get_generated_video(vid)
        assert fetched.status == "approved"
        assert fetched.updated_at is not None

    def test_list_filters(self, db):
        r1 = GeneratedVideoRecord(platform="meta", status="draft")
        r2 = GeneratedVideoRecord(platform="meta", status="approved")
        r3 = GeneratedVideoRecord(platform="tiktok", status="approved")
        db.insert_generated_video(r1)
        db.insert_generated_video(r2)
        db.insert_generated_video(r3)

        all_vids = db.list_generated_videos()
        assert len(all_vids) >= 3

        approved = db.list_generated_videos(status="approved")
        assert all(v.status == "approved" for v in approved)

        meta_approved = db.list_generated_videos(status="approved", platform="meta")
        assert all(v.platform == "meta" and v.status == "approved" for v in meta_approved)

    def test_external_id_unique(self, db):
        r1 = GeneratedVideoRecord(platform="meta", external_id="ext_001")
        r2 = GeneratedVideoRecord(platform="meta", external_id="ext_001")
        db.insert_generated_video(r1)
        with pytest.raises(Exception):
            db.insert_generated_video(r2)

    def test_get_nonexistent_returns_none(self, db):
        assert db.get_generated_video(uuid.uuid4()) is None


# ---------------------------------------------------------------------------
# Keyframe CRUD
# ---------------------------------------------------------------------------


def _make_keyframe(
    asset_id: uuid.UUID,
    frame_index: int,
    timestamp_sec: float = 0.0,
) -> KeyframeRecord:
    """Create a KeyframeRecord with deterministic embeddings."""
    content = np.zeros(1152, dtype=np.float32)
    content[frame_index % 1152] = 1.0
    norm = np.linalg.norm(content)
    if norm > 0:
        content = content / norm

    style = np.zeros(149, dtype=np.float32)
    style[frame_index % 149] = 1.0
    norm = np.linalg.norm(style)
    if norm > 0:
        style = style / norm

    return KeyframeRecord(
        asset_id=asset_id,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        content_embedding=content,
        style_embedding=style,
    )


@requires_db
class TestKeyframeCRUD:
    """Tests for asset_keyframes table CRUD operations."""

    def test_insert_and_fetch_keyframes(self, db):
        """Insert 5 keyframes and verify shape and ordering on fetch."""
        asset = _make_asset_with_embeddings("/clips/kf_test.mp4")
        asset_id = db.insert_asset(asset)

        keyframes = [
            _make_keyframe(asset_id, i, timestamp_sec=float(i) * 0.5)
            for i in range(5)
        ]
        db.insert_keyframes(keyframes)

        result = db.get_keyframes_for_assets([asset_id])
        assert asset_id in result
        fetched = result[asset_id]
        assert len(fetched) == 5

        # Ordered by frame_index
        assert [kf.frame_index for kf in fetched] == [0, 1, 2, 3, 4]

        # Check embedding shapes
        for kf in fetched:
            assert kf.content_embedding.shape == (1152,)
            assert kf.style_embedding.shape == (149,)
            assert kf.asset_id == asset_id
            assert kf.id is not None

        # Timestamps are correct
        assert fetched[0].timestamp_sec == pytest.approx(0.0)
        assert fetched[2].timestamp_sec == pytest.approx(1.0)

    def test_fetch_keyframes_empty(self, db):
        """Fetching keyframes for a non-existent asset returns an empty dict."""
        result = db.get_keyframes_for_assets([uuid.uuid4()])
        assert result == {}

    def test_keyframes_cascade_delete(self, db):
        """Deleting an asset cascades to its keyframes."""
        asset = _make_asset_with_embeddings("/clips/kf_cascade.mp4")
        asset_id = db.insert_asset(asset)

        keyframes = [_make_keyframe(asset_id, i) for i in range(3)]
        db.insert_keyframes(keyframes)

        # Confirm keyframes exist
        result = db.get_keyframes_for_assets([asset_id])
        assert len(result[asset_id]) == 3

        # Delete the asset — keyframes should cascade-delete
        db.delete_asset(asset_id)

        result_after = db.get_keyframes_for_assets([asset_id])
        assert result_after == {}

    def test_fetch_keyframes_multiple_assets(self, db):
        """Batch-fetch keyframes for 2 different assets."""
        asset_a = _make_asset_with_embeddings("/clips/kf_multi_a.mp4")
        asset_b = _make_asset_with_embeddings("/clips/kf_multi_b.mp4")
        id_a = db.insert_asset(asset_a)
        id_b = db.insert_asset(asset_b)

        db.insert_keyframes([_make_keyframe(id_a, i) for i in range(3)])
        db.insert_keyframes([_make_keyframe(id_b, i) for i in range(2)])

        result = db.get_keyframes_for_assets([id_a, id_b])
        assert len(result) == 2
        assert len(result[id_a]) == 3
        assert len(result[id_b]) == 2


@requires_db
class TestTwoStageKeyframes:
    def test_two_stage_uses_keyframes_for_reranking(self, db):
        """search_two_stage re-ranks using keyframe embeddings when available."""
        source = SourceVideoRecord(file_path="/tmp/ts_kf.mp4", filename="ts_kf.mp4")
        source_id = db.insert_source_video(source)

        # Asset A: mediocre aggregate, but one keyframe is perfect match
        asset_a = _make_asset_with_embeddings("/tmp/ts_kf_a.mp4", content_dir=0.3)
        asset_a.source_video_id = source_id
        aid_a = db.insert_asset(asset_a)

        # Asset B: decent aggregate, no keyframes
        asset_b = _make_asset_with_embeddings("/tmp/ts_kf_b.mp4", content_dir=0.1)
        asset_b.source_video_id = source_id
        aid_b = db.insert_asset(asset_b)

        # Create a keyframe for asset A that perfectly matches query
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        query = query / np.linalg.norm(query)

        perfect_kf_content = query.copy()
        style = np.random.randn(149).astype(np.float32)
        style = style / np.linalg.norm(style)
        db.insert_keyframes([KeyframeRecord(
            id=None, asset_id=aid_a, frame_index=0,
            timestamp_sec=0.5,
            content_embedding=perfect_kf_content,
            style_embedding=style,
        )])

        results = db.search_two_stage(query, limit=2)
        assert results[0].id == aid_a


# ---------------------------------------------------------------------------
# keyframe_content_score_with_match tests
# ---------------------------------------------------------------------------


class TestKeyframeContentScoreWithMatch:
    def _make_kf(self, asset_id, idx, ts, content_vec):
        import uuid as uuid_mod
        from src.assets.database import KeyframeRecord
        import numpy as np
        style = np.zeros(149, dtype=np.float32)
        return KeyframeRecord(
            asset_id=asset_id,
            frame_index=idx,
            timestamp_sec=ts,
            content_embedding=content_vec.astype(np.float32),
            style_embedding=style,
        )

    def test_returns_anchor_of_best_matching_keyframe(self):
        """Score and the timestamp of the winning keyframe are both returned."""
        import uuid as uuid_mod
        import numpy as np
        from src.assets.database import keyframe_content_score_with_match

        aid = uuid_mod.uuid4()
        # Three keyframes at t=0.5, 1.5, 2.5 — middle one most similar to query
        query = np.array([1.0, 0.0, 0.0] + [0.0] * 1149, dtype=np.float32)
        kf_bad_a = self._make_kf(aid, 0, 0.5, np.array([0.1, 0.9, 0.0] + [0.0] * 1149))
        kf_best = self._make_kf(aid, 1, 1.5, np.array([0.9, 0.1, 0.0] + [0.0] * 1149))
        kf_bad_b = self._make_kf(aid, 2, 2.5, np.array([0.2, 0.8, 0.0] + [0.0] * 1149))

        score, anchor_ts = keyframe_content_score_with_match(
            query_embeddings=[query],
            keyframes=[kf_bad_a, kf_best, kf_bad_b],
            fallback_embedding=None,
        )
        assert anchor_ts == 1.5
        assert score == pytest.approx(0.9, rel=1e-5)

    def test_returns_none_anchor_when_no_keyframes(self):
        """With no keyframes, fallback embedding is used and anchor_ts is None."""
        import numpy as np
        from src.assets.database import keyframe_content_score_with_match

        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        fallback = np.array([0.8, 0.2] + [0.0] * 1150, dtype=np.float32)

        score, anchor_ts = keyframe_content_score_with_match(
            query_embeddings=[query],
            keyframes=None,
            fallback_embedding=fallback,
        )
        assert anchor_ts is None
        assert score == pytest.approx(0.8, rel=1e-5)

    def test_legacy_wrapper_returns_just_float(self):
        """Existing keyframe_content_score still returns just the float."""
        import numpy as np
        from src.assets.database import keyframe_content_score

        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        fallback = np.array([0.8, 0.2] + [0.0] * 1150, dtype=np.float32)

        result = keyframe_content_score(
            query_embeddings=[query],
            keyframes=None,
            fallback_embedding=fallback,
        )
        assert isinstance(result, float)
        assert result == pytest.approx(0.8, rel=1e-5)


# ---------------------------------------------------------------------------
# Character dataclass defaults (no DB required)
# ---------------------------------------------------------------------------


def test_character_record_defaults():
    """CharacterRecord has sensible defaults."""
    rec = CharacterRecord(name="Sarah")
    assert rec.id is None
    assert rec.name == "Sarah"
    assert rec.face_embedding is None
    assert rec.thumbnail_path is None
    assert rec.source_type == "unknown"
    assert rec.metadata == {}
    assert rec.created_at is None
    assert rec.updated_at is None


def test_asset_character_record_defaults():
    """AssetCharacterRecord has sensible defaults."""
    asset_id = uuid.uuid4()
    character_id = uuid.uuid4()
    rec = AssetCharacterRecord(
        asset_id=asset_id,
        character_id=character_id,
        confidence=0.87,
    )
    assert rec.asset_id == asset_id
    assert rec.character_id == character_id
    assert rec.confidence == 0.87
    assert rec.is_primary is True


def test_character_face_sample_record_defaults():
    """CharacterFaceSampleRecord has sensible defaults."""
    character_id = uuid.uuid4()
    embedding = np.zeros(512, dtype=np.float32)
    rec = CharacterFaceSampleRecord(
        character_id=character_id,
        face_embedding=embedding,
    )
    assert rec.id is None
    assert rec.character_id == character_id
    assert np.array_equal(rec.face_embedding, embedding)
    assert rec.source_asset_id is None
    assert rec.frame_timestamp is None
    assert rec.created_at is None


# ---------------------------------------------------------------------------
# Character schema migration
# ---------------------------------------------------------------------------


@requires_db
def test_migrate_creates_character_tables(db):
    """migrate() creates characters, asset_characters, character_face_samples tables."""
    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' "
            "AND table_name IN ('characters', 'asset_characters', 'character_face_samples');"
        )
        tables = {row[0] for row in cur.fetchall()}
    assert "characters" in tables
    assert "asset_characters" in tables
    assert "character_face_samples" in tables


@requires_db
def test_character_table_has_vector_column(db):
    """characters.face_embedding is a pgvector(512) column."""
    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT data_type, udt_name FROM information_schema.columns "
            "WHERE table_name = 'characters' AND column_name = 'face_embedding';"
        )
        row = cur.fetchone()
    assert row is not None
    assert row[1] == "vector"


@requires_db
def test_asset_characters_unique_constraint(db):
    """asset_characters enforces UNIQUE(asset_id, character_id)."""
    import psycopg2
    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO characters (name, source_type) VALUES ('Sarah', 'real') RETURNING id;"
        )
        char_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO source_videos (file_path, filename) VALUES ('/v.mp4', 'v.mp4') RETURNING id;"
        )
        video_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO assets (file_path, filename, source_video_id) "
            "VALUES ('/a.mp4', 'a.mp4', %s) RETURNING id;",
            (video_id,),
        )
        asset_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO asset_characters (asset_id, character_id, confidence) "
            "VALUES (%s, %s, 0.9);",
            (asset_id, char_id),
        )
    # Second insert with same (asset_id, character_id) must fail
    with pytest.raises(psycopg2.errors.UniqueViolation):
        with db._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO asset_characters (asset_id, character_id, confidence) "
                "VALUES (%s, %s, 0.8);",
                (asset_id, char_id),
            )


@requires_db
def test_character_cascade_deletes_links_and_samples(db):
    """Deleting a character cascades to asset_characters and character_face_samples."""
    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO characters (name) VALUES ('Temp') RETURNING id;"
        )
        char_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO source_videos (file_path, filename) VALUES ('/v.mp4', 'v.mp4') RETURNING id;"
        )
        video_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO assets (file_path, filename, source_video_id) "
            "VALUES ('/a.mp4', 'a.mp4', %s) RETURNING id;",
            (video_id,),
        )
        asset_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO asset_characters (asset_id, character_id, confidence) "
            "VALUES (%s, %s, 0.9);",
            (asset_id, char_id),
        )
        emb = np.zeros(512, dtype=np.float32)
        cur.execute(
            "INSERT INTO character_face_samples "
            "(character_id, face_embedding, source_asset_id, frame_timestamp) "
            "VALUES (%s, %s, %s, 1.0);",
            (char_id, emb, asset_id),
        )
        cur.execute("DELETE FROM characters WHERE id = %s;", (char_id,))
        cur.execute(
            "SELECT COUNT(*) FROM asset_characters WHERE character_id = %s;", (char_id,)
        )
        assert cur.fetchone()[0] == 0
        cur.execute(
            "SELECT COUNT(*) FROM character_face_samples WHERE character_id = %s;", (char_id,)
        )
        assert cur.fetchone()[0] == 0


# ---------------------------------------------------------------------------
# Character CRUD
# ---------------------------------------------------------------------------


def _make_face_embedding(seed: int) -> np.ndarray:
    """Build a deterministic unit 512d vector pointing roughly in direction `seed`."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(512).astype(np.float32)
    v /= np.linalg.norm(v)
    return v


class TestCharacterCRUD:
    @requires_db
    def test_insert_and_get_character(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah", source_type="real"))
        got = db.get_character(char_id)
        assert got is not None
        assert got.id == char_id
        assert got.name == "Sarah"
        assert got.source_type == "real"
        assert got.created_at is not None

    @requires_db
    def test_get_character_not_found(self, db):
        assert db.get_character(uuid.uuid4()) is None

    @requires_db
    def test_insert_character_with_embedding(self, db):
        emb = _make_face_embedding(1)
        char_id = db.insert_character(
            CharacterRecord(name="Avatar_01", source_type="ai_avatar", face_embedding=emb)
        )
        got = db.get_character(char_id)
        assert got is not None
        assert got.face_embedding is not None
        assert np.allclose(got.face_embedding, emb, atol=1e-5)

    @requires_db
    def test_list_characters(self, db):
        db.insert_character(CharacterRecord(name="A"))
        db.insert_character(CharacterRecord(name="B"))
        all_chars = db.list_characters()
        names = {c.name for c in all_chars}
        assert {"A", "B"} <= names

    @requires_db
    def test_update_character(self, db):
        char_id = db.insert_character(CharacterRecord(name="Old Name"))
        db.update_character(char_id, name="New Name", source_type="ai_avatar")
        got = db.get_character(char_id)
        assert got.name == "New Name"
        assert got.source_type == "ai_avatar"
        assert got.updated_at is not None

    @requires_db
    def test_delete_character(self, db):
        char_id = db.insert_character(CharacterRecord(name="Temp"))
        db.delete_character(char_id)
        assert db.get_character(char_id) is None


class TestAssetCharacterLinks:
    @requires_db
    def test_link_and_get_characters_for_asset(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path="/v.mp4", filename="v.mp4")
        )
        asset_id = db.insert_asset(
            AssetRecord(file_path="/a.mp4", filename="a.mp4", source_video_id=video_id)
        )
        db.link_asset_to_character(asset_id, char_id, confidence=0.87)
        links = db.get_characters_for_asset(asset_id)
        assert len(links) == 1
        char, conf = links[0]
        assert char.id == char_id
        assert conf == pytest.approx(0.87)

    @requires_db
    def test_link_is_upsert(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path="/v.mp4", filename="v.mp4")
        )
        asset_id = db.insert_asset(
            AssetRecord(file_path="/a.mp4", filename="a.mp4", source_video_id=video_id)
        )
        db.link_asset_to_character(asset_id, char_id, confidence=0.5)
        db.link_asset_to_character(asset_id, char_id, confidence=0.9)
        links = db.get_characters_for_asset(asset_id)
        assert len(links) == 1
        assert links[0][1] == pytest.approx(0.9)

    @requires_db
    def test_unlink_asset_from_character(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path="/v.mp4", filename="v.mp4")
        )
        asset_id = db.insert_asset(
            AssetRecord(file_path="/a.mp4", filename="a.mp4", source_video_id=video_id)
        )
        db.link_asset_to_character(asset_id, char_id, confidence=0.9)
        db.unlink_asset_from_character(asset_id, char_id)
        assert db.get_characters_for_asset(asset_id) == []

    @requires_db
    def test_get_assets_for_character(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path="/v.mp4", filename="v.mp4")
        )
        a1 = db.insert_asset(
            AssetRecord(file_path="/a1.mp4", filename="a1.mp4", source_video_id=video_id)
        )
        a2 = db.insert_asset(
            AssetRecord(file_path="/a2.mp4", filename="a2.mp4", source_video_id=video_id)
        )
        db.link_asset_to_character(a1, char_id, confidence=0.9)
        db.link_asset_to_character(a2, char_id, confidence=0.7)
        assets = db.get_assets_for_character(char_id)
        ids = {a.id for a, _ in assets}
        assert ids == {a1, a2}


class TestCharacterFaceSamples:
    @requires_db
    def test_insert_face_sample_sets_centroid(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        emb = _make_face_embedding(42)
        db.insert_face_sample(
            CharacterFaceSampleRecord(character_id=char_id, face_embedding=emb)
        )
        got = db.get_character(char_id)
        assert got.face_embedding is not None
        assert np.allclose(got.face_embedding, emb, atol=1e-5)

    @requires_db
    def test_insert_second_face_sample_averages_centroid(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        e1 = _make_face_embedding(1)
        e2 = _make_face_embedding(2)
        db.insert_face_sample(CharacterFaceSampleRecord(character_id=char_id, face_embedding=e1))
        db.insert_face_sample(CharacterFaceSampleRecord(character_id=char_id, face_embedding=e2))
        got = db.get_character(char_id)
        expected = (e1 + e2) / 2.0
        assert np.allclose(got.face_embedding, expected, atol=1e-5)

    @requires_db
    def test_delete_face_sample_recalculates_centroid(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        e1 = _make_face_embedding(1)
        e2 = _make_face_embedding(2)
        s1 = db.insert_face_sample(CharacterFaceSampleRecord(character_id=char_id, face_embedding=e1))
        db.insert_face_sample(CharacterFaceSampleRecord(character_id=char_id, face_embedding=e2))
        db.delete_face_sample(s1)
        got = db.get_character(char_id)
        assert np.allclose(got.face_embedding, e2, atol=1e-5)

    @requires_db
    def test_delete_last_face_sample_nulls_centroid(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        e1 = _make_face_embedding(1)
        s1 = db.insert_face_sample(CharacterFaceSampleRecord(character_id=char_id, face_embedding=e1))
        db.delete_face_sample(s1)
        got = db.get_character(char_id)
        assert got.face_embedding is None

    @requires_db
    def test_get_face_samples(self, db):
        char_id = db.insert_character(CharacterRecord(name="Sarah"))
        db.insert_face_sample(
            CharacterFaceSampleRecord(
                character_id=char_id,
                face_embedding=_make_face_embedding(1),
                frame_timestamp=0.5,
            )
        )
        db.insert_face_sample(
            CharacterFaceSampleRecord(
                character_id=char_id,
                face_embedding=_make_face_embedding(2),
                frame_timestamp=1.5,
            )
        )
        samples = db.get_face_samples(char_id)
        assert len(samples) == 2
        timestamps = sorted(s.frame_timestamp for s in samples)
        assert timestamps == [0.5, 1.5]


class TestMergeCharacters:
    @requires_db
    def test_merge_reassigns_links_and_face_samples_then_deletes_source(self, db):
        # Two characters, each with one linked asset and one face sample
        src_id = db.insert_character(CharacterRecord(name="DupA"))
        tgt_id = db.insert_character(CharacterRecord(name="DupB"))

        video_id = db.insert_source_video(
            SourceVideoRecord(file_path="/v.mp4", filename="v.mp4")
        )
        a1 = db.insert_asset(AssetRecord(file_path="/a1.mp4", filename="a1.mp4", source_video_id=video_id))
        a2 = db.insert_asset(AssetRecord(file_path="/a2.mp4", filename="a2.mp4", source_video_id=video_id))

        db.link_asset_to_character(a1, src_id, confidence=0.8)
        db.link_asset_to_character(a2, tgt_id, confidence=0.7)

        e1 = _make_face_embedding(11)
        e2 = _make_face_embedding(12)
        db.insert_face_sample(CharacterFaceSampleRecord(character_id=src_id, face_embedding=e1))
        db.insert_face_sample(CharacterFaceSampleRecord(character_id=tgt_id, face_embedding=e2))

        new_count = db.merge_characters(src_id, tgt_id)

        # Source gone
        assert db.get_character(src_id) is None
        # Target retained, both links transferred
        tgt_assets = db.get_assets_for_character(tgt_id)
        ids = {a.id for a, _ in tgt_assets}
        assert {a1, a2} <= ids
        # Both face samples now under target
        samples = db.get_face_samples(tgt_id)
        assert len(samples) == 2
        # Centroid recalculated to mean of both
        tgt = db.get_character(tgt_id)
        expected = (e1 + e2) / 2.0
        assert tgt.face_embedding is not None
        assert np.allclose(tgt.face_embedding, expected, atol=1e-5)
        # Returns new clip count
        assert new_count == 2

    @requires_db
    def test_merge_keeps_higher_confidence_on_overlap(self, db):
        """When the same asset is linked to both characters, keep the higher confidence."""
        src_id = db.insert_character(CharacterRecord(name="DupA"))
        tgt_id = db.insert_character(CharacterRecord(name="DupB"))
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path="/v.mp4", filename="v.mp4")
        )
        a1 = db.insert_asset(AssetRecord(file_path="/a.mp4", filename="a.mp4", source_video_id=video_id))

        db.link_asset_to_character(a1, src_id, confidence=0.95)  # higher
        db.link_asset_to_character(a1, tgt_id, confidence=0.5)   # lower

        db.merge_characters(src_id, tgt_id)

        links = db.get_characters_for_asset(a1)
        assert len(links) == 1
        char, conf = links[0]
        assert char.id == tgt_id
        assert conf == pytest.approx(0.95)

    @requires_db
    def test_merge_same_id_is_noop(self, db):
        char_id = db.insert_character(CharacterRecord(name="Solo"))
        # Should not raise, should not delete
        result = db.merge_characters(char_id, char_id)
        assert db.get_character(char_id) is not None
        assert isinstance(result, int)


class TestCharacterFilteredSearch:
    @staticmethod
    def _setup_two_characters(db):
        """Create 2 characters and 3 assets (2 linked to char A, 1 linked to char B)."""
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path="/v.mp4", filename="v.mp4")
        )
        asset_a1 = db.insert_asset(_make_asset_with_embeddings("/a1.mp4"))
        asset_a2 = db.insert_asset(_make_asset_with_embeddings("/a2.mp4"))
        asset_b1 = db.insert_asset(_make_asset_with_embeddings("/b1.mp4"))
        # Reassign to shared source video
        with db._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE assets SET source_video_id = %s WHERE id = ANY(%s::uuid[]);",
                (str(video_id), [str(asset_a1), str(asset_a2), str(asset_b1)]),
            )
        char_a = db.insert_character(CharacterRecord(name="A"))
        char_b = db.insert_character(CharacterRecord(name="B"))
        db.link_asset_to_character(asset_a1, char_a, confidence=0.9)
        db.link_asset_to_character(asset_a2, char_a, confidence=0.7)
        db.link_asset_to_character(asset_b1, char_b, confidence=0.9)
        return char_a, char_b, {asset_a1, asset_a2}, {asset_b1}

    @requires_db
    def test_search_by_content_filters_by_character(self, db):
        char_a, _, a_assets, _ = self._setup_two_characters(db)
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        query[1] = 0.5
        query /= np.linalg.norm(query)
        results = db.search_by_content(query, limit=10, character_id=char_a)
        result_ids = {r.id for r in results}
        assert result_ids == a_assets

    @requires_db
    def test_search_by_content_respects_min_character_confidence(self, db):
        char_a, _, _, _ = self._setup_two_characters(db)
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        query[1] = 0.5
        query /= np.linalg.norm(query)
        results = db.search_by_content(
            query, limit=10, character_id=char_a, min_character_confidence=0.8,
        )
        # Only the 0.9-confidence link survives the 0.8 floor.
        assert len(results) == 1

    @requires_db
    def test_search_by_content_with_scores_filters_by_character(self, db):
        char_a, _, a_assets, _ = self._setup_two_characters(db)
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        query[1] = 0.5
        query /= np.linalg.norm(query)
        results = db.search_by_content_with_scores(query, limit=10, character_id=char_a)
        result_ids = {asset.id for asset, _ in results}
        assert result_ids == a_assets
        for _, score in results:
            assert 0.0 <= score <= 1.0

    @requires_db
    def test_search_two_stage_filters_by_character(self, db):
        char_a, _, a_assets, _ = self._setup_two_characters(db)
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        query[1] = 0.5
        query /= np.linalg.norm(query)
        results = db.search_two_stage(query, limit=10, character_id=char_a)
        result_ids = {r.id for r in results}
        assert result_ids == a_assets

    @requires_db
    def test_search_without_character_id_returns_all(self, db):
        self._setup_two_characters(db)
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        query[1] = 0.5
        query /= np.linalg.norm(query)
        results = db.search_by_content(query, limit=10)
        # All 3 assets match; no character filter applied.
        assert len(results) == 3


# ---------------------------------------------------------------------------
# Caption columns — Tasks 3 + 4
# ---------------------------------------------------------------------------


@requires_db
def test_migrate_adds_caption_columns_idempotent(db):
    """Invariant #1: caption columns are added as NULL, re-running migrate() is a no-op."""
    db.migrate()  # first call already ran in fixture; this is the idempotency check

    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT column_name, data_type, is_nullable "
            "FROM information_schema.columns "
            "WHERE table_name='assets' AND column_name IN ('caption_text', 'caption_embedding') "
            "ORDER BY column_name;"
        )
        rows = cur.fetchall()

    names = [r[0] for r in rows]
    assert names == ["caption_embedding", "caption_text"]
    # Both must be nullable.
    assert all(r[2] == "YES" for r in rows)


@requires_db
def test_migrate_preserves_existing_caption_rows(db):
    """Invariant #1: migrate() never overwrites non-NULL captions."""
    # Seed one asset with a caption.
    import uuid as _uuid
    rec = AssetRecord(
        file_path=f"/tmp/test_seed_{_uuid.uuid4().hex}.mp4",
        filename="seed.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_text="a young woman walks through a park",
        caption_embedding=np.ones(1152, dtype=np.float32),
    )
    seed_id = db.insert_asset(rec)

    db.migrate()  # re-run — must not touch existing row

    with db._conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT caption_text FROM assets WHERE id = %s;", (str(seed_id),))
        row = cur.fetchone()
    assert row[0] == "a young woman walks through a park"


@requires_db
def test_insert_asset_stores_nullable_caption_fields(db):
    rec_null = AssetRecord(
        file_path=f"/tmp/test_null_{uuid.uuid4().hex}.mp4",
        filename="null.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        # caption_text and caption_embedding omitted — default None
    )
    null_id = db.insert_asset(rec_null)
    fetched_null = db.get_by_id(null_id)
    assert fetched_null.caption_text is None
    assert fetched_null.caption_embedding is None

    rec_cap = AssetRecord(
        file_path=f"/tmp/test_cap_{uuid.uuid4().hex}.mp4",
        filename="cap.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_text="a young woman walks through a park",
        caption_embedding=np.ones(1152, dtype=np.float32),
    )
    cap_id = db.insert_asset(rec_cap)
    fetched_cap = db.get_by_id(cap_id)
    assert fetched_cap.caption_text == "a young woman walks through a park"
    assert fetched_cap.caption_embedding is not None
    assert fetched_cap.caption_embedding.shape == (1152,)


# ---------------------------------------------------------------------------
# Caption search methods (Task 5)
# ---------------------------------------------------------------------------


@requires_db
def test_search_by_caption_text_skips_null_caption_rows(db):
    """Invariant #3: rows with NULL caption_embedding are invisible to caption search."""
    with_cap = AssetRecord(
        file_path=f"/tmp/with_{uuid.uuid4().hex}.mp4",
        filename="with.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_text="park walk",
        caption_embedding=np.ones(1152, dtype=np.float32) * 0.1,
    )
    without_cap = AssetRecord(
        file_path=f"/tmp/without_{uuid.uuid4().hex}.mp4",
        filename="without.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
    )
    db.insert_asset(with_cap)
    db.insert_asset(without_cap)

    query = np.ones(1152, dtype=np.float32) * 0.1
    results = db.search_by_caption_text(query, limit=10)
    result_files = {r.filename for r in results}
    assert "with.mp4" in result_files
    assert "without.mp4" not in result_files


@requires_db
def test_search_by_caption_text_respects_tag_filter(db):
    cap_a = AssetRecord(
        file_path=f"/tmp/tag_a_{uuid.uuid4().hex}.mp4",
        filename="a.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_embedding=np.ones(1152, dtype=np.float32) * 0.1,
        caption_text="a",
        tags=["fashion"],
    )
    cap_b = AssetRecord(
        file_path=f"/tmp/tag_b_{uuid.uuid4().hex}.mp4",
        filename="b.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_embedding=np.ones(1152, dtype=np.float32) * 0.1,
        caption_text="b",
        tags=["sports"],
    )
    db.insert_asset(cap_a)
    db.insert_asset(cap_b)

    query = np.ones(1152, dtype=np.float32) * 0.1
    results = db.search_by_caption_text(query, limit=10, filters={"tags": ["fashion"]})
    names = {r.filename for r in results}
    assert names == {"a.mp4"}


@requires_db
def test_search_by_caption_text_with_scores_returns_cosine(db):
    # Embed with a vector that yields a non-trivial cosine similarity.
    v = np.zeros(1152, dtype=np.float32)
    v[0] = 1.0
    rec = AssetRecord(
        file_path=f"/tmp/score_{uuid.uuid4().hex}.mp4",
        filename="score.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_embedding=v,
        caption_text="x",
    )
    db.insert_asset(rec)

    results = db.search_by_caption_text_with_scores(v, limit=10)
    assert len(results) >= 1
    asset, score = results[0]
    assert asset.filename == "score.mp4"
    assert 0.0 <= score <= 1.0
    # Self-cosine is 1.0 (within float tolerance)
    assert abs(score - 1.0) < 1e-4


@requires_db
def test_find_assets_without_captions_returns_only_null_rows(db):
    with_cap = AssetRecord(
        file_path=f"/tmp/fa_with_{uuid.uuid4().hex}.mp4",
        filename="fa_with.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_text="present",
        caption_embedding=np.ones(1152, dtype=np.float32) * 0.1,
    )
    without_cap = AssetRecord(
        file_path=f"/tmp/fa_without_{uuid.uuid4().hex}.mp4",
        filename="fa_without.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
    )
    db.insert_asset(with_cap)
    db.insert_asset(without_cap)

    candidates = db.find_assets_without_captions()
    names = {path.rsplit("/", 1)[-1] for _, path in candidates}
    assert "fa_without.mp4" in names
    assert "fa_with.mp4" not in names
