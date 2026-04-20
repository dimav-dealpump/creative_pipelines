"""Asset database — PostgreSQL + pgvector storage for video assets and embeddings.

Provides CRUD operations and vector similarity search for content and style
embeddings. Uses pgvector's cosine distance operator (<=>) for nearest-neighbor
retrieval, with optional two-stage re-ranking that blends content and style scores.
"""
from __future__ import annotations

import json
import logging
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from psycopg2.pool import SimpleConnectionPool

from pgvector.psycopg2 import register_vector

if TYPE_CHECKING:
    from src.assets.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SourceVideoRecord:
    """A source video ingested into the pipeline."""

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


@dataclass
class GeneratedVideoRecord:
    """Tracking record for a generated video ad."""

    id: uuid.UUID | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    status: str = "draft"
    output_path: str | None = None
    external_id: str | None = None
    platform: str = "meta"
    actual_duration: float | None = None
    style_coherence: float | None = None
    total_cost: float = 0.0
    hook_asset_ids: list[uuid.UUID] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    segments: list[dict[str, Any]] = field(default_factory=list)
    costs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AssetRecord:
    """A single video asset (scene clip) with embeddings and metadata."""

    file_path: str
    filename: str
    id: uuid.UUID | None = None
    source_video_id: uuid.UUID | None = None
    scene_index: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    duration_seconds: float | None = None
    resolution_w: int | None = None
    resolution_h: int | None = None
    fps: float | None = None
    file_size_bytes: int | None = None
    content_embedding: np.ndarray | None = None
    style_embedding: np.ndarray | None = None
    scene_type: str | None = None
    tags: list[str] = field(default_factory=list)
    source: str | None = None
    created_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    caption_text: str | None = None
    caption_embedding: np.ndarray | None = None
    # Joined data (populated by queries that join source_videos)
    source_video: SourceVideoRecord | None = None


@dataclass
class KeyframeRecord:
    """A single keyframe embedding for a video asset."""

    asset_id: uuid.UUID
    frame_index: int
    timestamp_sec: float
    content_embedding: np.ndarray  # 1152d SigLIP 2
    style_embedding: np.ndarray    # 149d HSV histogram + stats
    id: uuid.UUID | None = None


@dataclass
class CharacterRecord:
    """A person (real or AI avatar) whose appearance should stay consistent across clips."""

    name: str
    id: uuid.UUID | None = None
    face_embedding: np.ndarray | None = None  # 512d ArcFace centroid
    thumbnail_path: str | None = None
    source_type: str = "unknown"  # "real" | "ai_avatar" | "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass
class AssetCharacterRecord:
    """Link row associating an asset with a character, with match confidence."""

    asset_id: uuid.UUID
    character_id: uuid.UUID
    confidence: float  # 0..1 — cosine similarity from face match, or 1.0 if manual
    is_primary: bool = True


@dataclass
class CharacterFaceSampleRecord:
    """A single face embedding sample contributing to a character's centroid."""

    character_id: uuid.UUID
    face_embedding: np.ndarray  # 512d ArcFace
    id: uuid.UUID | None = None
    source_asset_id: uuid.UUID | None = None
    frame_timestamp: float | None = None
    created_at: datetime | None = None


# ---------------------------------------------------------------------------
# Keyframe scoring helpers
# ---------------------------------------------------------------------------


def _safe_dot(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product with NaN/inf guard. Returns 0.0 for non-finite results."""
    val = float(np.dot(a, b))
    return val if np.isfinite(val) else 0.0


def keyframe_content_score_with_match(
    query_embeddings: list[np.ndarray],
    keyframes: list[KeyframeRecord] | None,
    fallback_embedding: np.ndarray | None,
) -> tuple[float, float | None]:
    """Compute content similarity; return (score, timestamp_sec_of_best_keyframe_or_None).

    When keyframes are provided, returns the max similarity across all
    (query, keyframe) pairs AND the timestamp of the keyframe that won.
    When no keyframes exist, falls back to the aggregate asset embedding and
    returns (score, None).
    """
    if keyframes:
        best_score = float("-inf")
        best_ts: float | None = None
        for q in query_embeddings:
            for kf in keyframes:
                s = _safe_dot(q, kf.content_embedding)
                if s > best_score:
                    best_score = s
                    best_ts = kf.timestamp_sec
        if best_score == float("-inf"):
            return 0.0, None
        return best_score, best_ts
    if fallback_embedding is not None and query_embeddings:
        return max(_safe_dot(q, fallback_embedding) for q in query_embeddings), None
    return 0.0, None


def keyframe_content_score(
    query_embeddings: list[np.ndarray],
    keyframes: list[KeyframeRecord] | None,
    fallback_embedding: np.ndarray | None,
) -> float:
    """Compute content similarity: max across keyframes, or fallback to aggregate.

    Thin wrapper around keyframe_content_score_with_match for callers that
    don't need the anchor timestamp.
    """
    score, _ = keyframe_content_score_with_match(
        query_embeddings, keyframes, fallback_embedding
    )
    return score


def keyframe_style_score(
    style_anchor: np.ndarray | None,
    keyframes: list[KeyframeRecord] | None,
    fallback_embedding: np.ndarray | None,
) -> float:
    """Compute style similarity: max across keyframes, or fallback to aggregate."""
    if style_anchor is None:
        return 0.0
    if keyframes:
        return max(_safe_dot(style_anchor, kf.style_embedding) for kf in keyframes)
    if fallback_embedding is not None:
        return _safe_dot(style_anchor, fallback_embedding)
    return 0.0


# ---------------------------------------------------------------------------
# Database class
# ---------------------------------------------------------------------------


class AssetDatabase:
    """PostgreSQL + pgvector asset database."""

    _SOURCE_VIDEO_COLS = (
        "id, file_path, filename, duration_seconds, resolution_w, resolution_h, "
        "fps, file_size_bytes, scene_count, scene_threshold, ingested_at, metadata, "
        "drive_file_id, drive_folder_id, drive_folder_path, drive_filename, "
        "drive_modified_at, drive_size_bytes"
    )

    _ASSET_COLS = (
        "id, file_path, filename, source_video_id, scene_index, start_sec, end_sec, "
        "duration_seconds, resolution_w, resolution_h, fps, file_size_bytes, "
        "content_embedding, style_embedding, scene_type, tags, source, created_at, metadata, "
        "caption_text, caption_embedding"
    )

    _GENERATED_VIDEO_COLS = (
        "id, created_at, status, updated_at, output_path, external_id, "
        "platform, actual_duration, style_coherence, total_cost, hook_asset_ids, "
        "settings, segments, costs, metadata"
    )

    _CHARACTER_COLS = (
        "id, name, face_embedding, thumbnail_path, source_type, metadata, "
        "created_at, updated_at"
    )

    _FACE_SAMPLE_COLS = (
        "id, character_id, face_embedding, source_asset_id, frame_timestamp, created_at"
    )

    def __init__(self, database_url: str, min_conn: int = 1, max_conn: int = 5) -> None:
        self._pool = SimpleConnectionPool(min_conn, max_conn, database_url)
        logger.info("AssetDatabase pool created (min=%d, max=%d)", min_conn, max_conn)

    @contextmanager
    def _conn(self):
        """Get a connection from the pool, register pgvector, auto-commit/rollback."""
        conn = self._pool.getconn()
        try:
            register_vector(conn)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def close(self) -> None:
        """Close all connections in the pool."""
        self._pool.closeall()
        logger.info("AssetDatabase pool closed")

    # -----------------------------------------------------------------------
    # Schema migration
    # -----------------------------------------------------------------------

    def migrate(self) -> None:
        """Create pgvector extension and tables if they don't exist."""
        # Create extension using a raw connection (before register_vector).
        raw_conn = self._pool.getconn()
        try:
            raw_conn.autocommit = True
            raw_conn.cursor().execute("CREATE EXTENSION IF NOT EXISTS vector;")
            raw_conn.autocommit = False
        finally:
            self._pool.putconn(raw_conn)

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS source_videos (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    file_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    duration_seconds FLOAT,
                    resolution_w INT,
                    resolution_h INT,
                    fps FLOAT,
                    file_size_bytes BIGINT,
                    scene_count INT DEFAULT 0,
                    scene_threshold FLOAT DEFAULT 27.0,
                    ingested_at TIMESTAMPTZ DEFAULT NOW(),
                    metadata JSONB DEFAULT '{}',
                    drive_file_id TEXT UNIQUE,
                    drive_folder_id TEXT,
                    drive_folder_path TEXT,
                    drive_filename TEXT,
                    drive_modified_at TIMESTAMPTZ,
                    drive_size_bytes BIGINT
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS assets (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    file_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    source_video_id UUID REFERENCES source_videos(id) ON DELETE SET NULL,
                    scene_index INT,
                    start_sec FLOAT,
                    end_sec FLOAT,
                    duration_seconds FLOAT,
                    resolution_w INT,
                    resolution_h INT,
                    fps FLOAT,
                    file_size_bytes BIGINT,
                    content_embedding vector(1152),
                    style_embedding vector(149),
                    scene_type TEXT,
                    tags TEXT[],
                    source TEXT,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    metadata JSONB DEFAULT '{}'
                );
            """)
            # IVFFlat indexes require non-empty tables. Create only if enough rows exist.
            # On empty tables (first-time setup), indexes are skipped and queries fall
            # back to sequential scan. Call migrate() again after ingesting data.
            cur.execute("SELECT COUNT(*) FROM assets;")
            row_count = cur.fetchone()[0]
            if row_count >= 200:
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_content_emb
                    ON assets USING ivfflat (content_embedding vector_cosine_ops) WITH (lists = 20);
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_style_emb
                    ON assets USING ivfflat (style_embedding vector_cosine_ops) WITH (lists = 10);
                """)
            else:
                logger.info(
                    "Skipping IVFFlat indexes (%d rows, need >= 200). "
                    "Queries use sequential scan until then.", row_count
                )
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_source_video ON assets (source_video_id);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_file_hash
                ON source_videos ((metadata->>'file_hash'));
            """)
            # -- asset_keyframes table ------------------------------------------
            cur.execute("""
                CREATE TABLE IF NOT EXISTS asset_keyframes (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    asset_id UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
                    frame_index INT NOT NULL,
                    timestamp_sec FLOAT NOT NULL,
                    content_embedding vector(1152) NOT NULL,
                    style_embedding vector(149) NOT NULL,
                    UNIQUE (asset_id, frame_index)
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_kf_asset
                    ON asset_keyframes (asset_id);
            """)
            cur.execute("SELECT COUNT(*) FROM asset_keyframes;")
            kf_count = cur.fetchone()[0]
            if kf_count >= 1000:
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_kf_content_emb
                        ON asset_keyframes USING ivfflat (content_embedding vector_cosine_ops)
                        WITH (lists = 30);
                """)
            else:
                logger.info(
                    "Skipping keyframe IVFFlat index (%d rows, need >= 1000).", kf_count
                )
            # Additive migration: caption columns (docs/adr/013-caption-hybrid-retrieval.md)
            # Both nullable; index created only after backfill has populated enough rows.
            cur.execute(
                "ALTER TABLE assets ADD COLUMN IF NOT EXISTS caption_text TEXT;"
            )
            cur.execute(
                "ALTER TABLE assets ADD COLUMN IF NOT EXISTS caption_embedding vector(1152);"
            )
            cur.execute(
                "SELECT COUNT(*) FROM assets WHERE caption_embedding IS NOT NULL;"
            )
            caption_rows = cur.fetchone()[0]
            if caption_rows >= 200:
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_caption_emb
                    ON assets USING ivfflat (caption_embedding vector_cosine_ops)
                    WITH (lists = 20);
                """)
            else:
                logger.info(
                    "Skipping caption IVFFlat index (%d rows with captions, need >= 200). "
                    "Queries use sequential scan until then.", caption_rows,
                )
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
            cur.execute("""
                CREATE TABLE IF NOT EXISTS generated_videos (
                    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    created_at      TIMESTAMPTZ DEFAULT NOW(),
                    status          TEXT NOT NULL DEFAULT 'draft'
                                    CHECK (status IN ('draft', 'approved', 'rejected')),
                    updated_at      TIMESTAMPTZ,
                    output_path     TEXT,
                    external_id     TEXT UNIQUE,
                    platform        TEXT NOT NULL,
                    actual_duration FLOAT,
                    style_coherence FLOAT,
                    total_cost      FLOAT DEFAULT 0,
                    hook_asset_ids  UUID[],
                    settings        JSONB DEFAULT '{}',
                    segments        JSONB DEFAULT '[]',
                    costs           JSONB DEFAULT '{}',
                    metadata        JSONB DEFAULT '{}'
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_gv_status ON generated_videos (status);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_gv_platform ON generated_videos (platform);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_gv_created ON generated_videos (created_at DESC);
            """)
            # -- characters & face samples -------------------------------------
            cur.execute("""
                CREATE TABLE IF NOT EXISTS characters (
                    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    name            TEXT NOT NULL,
                    face_embedding  vector(512),
                    thumbnail_path  TEXT,
                    source_type     TEXT NOT NULL DEFAULT 'unknown'
                                    CHECK (source_type IN ('real', 'ai_avatar', 'unknown')),
                    metadata        JSONB DEFAULT '{}',
                    created_at      TIMESTAMPTZ DEFAULT NOW(),
                    updated_at      TIMESTAMPTZ
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS asset_characters (
                    asset_id      UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
                    character_id  UUID NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
                    confidence    FLOAT NOT NULL,
                    is_primary    BOOLEAN NOT NULL DEFAULT TRUE,
                    PRIMARY KEY (asset_id, character_id)
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_ac_character
                    ON asset_characters (character_id);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_ac_confidence
                    ON asset_characters (character_id, confidence DESC);
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS character_face_samples (
                    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    character_id     UUID NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
                    face_embedding   vector(512) NOT NULL,
                    source_asset_id  UUID REFERENCES assets(id) ON DELETE SET NULL,
                    frame_timestamp  FLOAT,
                    created_at       TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_cfs_character
                    ON character_face_samples (character_id);
            """)
            # IVFFlat on characters.face_embedding only once we have enough characters.
            cur.execute("SELECT COUNT(*) FROM characters WHERE face_embedding IS NOT NULL;")
            char_count = cur.fetchone()[0]
            if char_count >= 50:
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_char_face_emb
                        ON characters USING ivfflat (face_embedding vector_cosine_ops)
                        WITH (lists = 10);
                """)
            else:
                logger.info(
                    "Skipping character face IVFFlat index (%d characters, need >= 50).",
                    char_count,
                )
        logger.info("Database migration complete")

    # -----------------------------------------------------------------------
    # Row mappers
    # -----------------------------------------------------------------------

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

    @staticmethod
    def _row_to_generated_video(row: tuple) -> GeneratedVideoRecord:
        hook_ids = []
        if row[10]:
            hook_ids = [
                uuid.UUID(h) if not isinstance(h, uuid.UUID) else h
                for h in row[10]
            ]
        return GeneratedVideoRecord(
            id=uuid.UUID(row[0]) if row[0] and not isinstance(row[0], uuid.UUID) else row[0],
            created_at=row[1],
            status=row[2],
            updated_at=row[3],
            output_path=row[4],
            external_id=row[5],
            platform=row[6],
            actual_duration=row[7],
            style_coherence=row[8],
            total_cost=row[9],
            hook_asset_ids=hook_ids,
            settings=row[11] or {},
            segments=row[12] or [],
            costs=row[13] or {},
            metadata=row[14] or {},
        )

    @staticmethod
    def _row_to_asset(row: tuple) -> AssetRecord:
        # pgvector's register_vector typecaster returns np.float32 arrays;
        # we keep them as-is (no copy needed)
        return AssetRecord(
            id=uuid.UUID(row[0]) if row[0] and not isinstance(row[0], uuid.UUID) else row[0],
            file_path=row[1],
            filename=row[2],
            source_video_id=uuid.UUID(row[3]) if row[3] and not isinstance(row[3], uuid.UUID) else row[3],
            scene_index=row[4],
            start_sec=row[5],
            end_sec=row[6],
            duration_seconds=row[7],
            resolution_w=row[8],
            resolution_h=row[9],
            fps=row[10],
            file_size_bytes=row[11],
            content_embedding=row[12],
            style_embedding=row[13],
            scene_type=row[14],
            tags=row[15] or [],
            source=row[16],
            created_at=row[17],
            metadata=row[18] or {},
            caption_text=row[19],
            caption_embedding=row[20],
        )

    # -----------------------------------------------------------------------
    # CRUD — source videos
    # -----------------------------------------------------------------------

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

    def get_source_video(self, video_id: uuid.UUID) -> SourceVideoRecord | None:
        """Retrieve a source video by ID. Returns None if not found."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._SOURCE_VIDEO_COLS} FROM source_videos WHERE id = %s;",
                (str(video_id),),
            )
            row = cur.fetchone()
            return self._row_to_source_video(row) if row else None

    def find_source_by_hash(self, file_hash: str) -> SourceVideoRecord | None:
        """Find a source video by file_hash stored in metadata. Returns None if not found."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._SOURCE_VIDEO_COLS} FROM source_videos "
                "WHERE metadata->>'file_hash' = %s;",
                (file_hash,),
            )
            row = cur.fetchone()
            return self._row_to_source_video(row) if row else None

    def update_scene_count(self, video_id: uuid.UUID, scene_count: int) -> None:
        """Update the scene_count on a source video."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE source_videos SET scene_count = %s WHERE id = %s;",
                (scene_count, str(video_id)),
            )

    def delete_source_video(self, video_id: uuid.UUID, cascade: bool = False) -> None:
        """Delete a source video. If cascade, delete linked asset rows and clip files."""
        with self._conn() as conn:
            cur = conn.cursor()
            if cascade:
                # Delete scene clip files from disk
                cur.execute(
                    "SELECT file_path FROM assets WHERE source_video_id = %s;",
                    (str(video_id),),
                )
                for row in cur.fetchall():
                    clip_path = Path(row[0])
                    if clip_path.exists():
                        clip_path.unlink()
                cur.execute("DELETE FROM assets WHERE source_video_id = %s;", (str(video_id),))
            cur.execute("DELETE FROM source_videos WHERE id = %s;", (str(video_id),))

    def list_source_videos(self) -> list[SourceVideoRecord]:
        """Return all source videos ordered by ingested_at descending."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._SOURCE_VIDEO_COLS} FROM source_videos "
                "ORDER BY ingested_at DESC;"
            )
            return [self._row_to_source_video(row) for row in cur.fetchall()]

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

    # -----------------------------------------------------------------------
    # CRUD — assets
    # -----------------------------------------------------------------------

    def insert_asset(self, asset: AssetRecord) -> uuid.UUID:
        """Insert an asset record. Returns the generated UUID."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO assets
                    (file_path, filename, source_video_id, scene_index, start_sec, end_sec,
                     duration_seconds, resolution_w, resolution_h, fps, file_size_bytes,
                     content_embedding, style_embedding, scene_type, tags, source, metadata,
                     caption_text, caption_embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    asset.file_path,
                    asset.filename,
                    str(asset.source_video_id) if asset.source_video_id else None,
                    asset.scene_index,
                    asset.start_sec,
                    asset.end_sec,
                    asset.duration_seconds,
                    asset.resolution_w,
                    asset.resolution_h,
                    asset.fps,
                    asset.file_size_bytes,
                    asset.content_embedding,
                    asset.style_embedding,
                    asset.scene_type,
                    asset.tags,
                    asset.source,
                    json.dumps(asset.metadata),
                    asset.caption_text,
                    asset.caption_embedding,
                ),
            )
            row = cur.fetchone()
            return uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0]

    def get_by_id(self, asset_id: uuid.UUID) -> AssetRecord | None:
        """Retrieve an asset by ID. Returns None if not found."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._ASSET_COLS} FROM assets WHERE id = %s;",
                (str(asset_id),),
            )
            row = cur.fetchone()
            return self._row_to_asset(row) if row else None

    def get_scenes_for_source(self, source_video_id: uuid.UUID) -> list[AssetRecord]:
        """Get all asset scenes linked to a source video, ordered by scene_index."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._ASSET_COLS} FROM assets "
                "WHERE source_video_id = %s ORDER BY scene_index;",
                (str(source_video_id),),
            )
            return [self._row_to_asset(row) for row in cur.fetchall()]

    def count(self) -> int:
        """Return total number of assets."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM assets;")
            return cur.fetchone()[0]

    def list_tags(self) -> list[str]:
        """Return all unique tags across all assets."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT DISTINCT unnest(tags) FROM assets ORDER BY 1;")
            return [row[0] for row in cur.fetchall()]

    def count_source_videos(self) -> int:
        """Return total number of source videos."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM source_videos;")
            return cur.fetchone()[0]

    def list_tags_with_counts(self) -> list[tuple[str, int]]:
        """Return all tags with their usage counts, sorted by count descending."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT tag, COUNT(*) as cnt "
                "FROM (SELECT unnest(tags) AS tag FROM assets) t "
                "GROUP BY tag ORDER BY cnt DESC;"
            )
            return [(row[0], row[1]) for row in cur.fetchall()]

    def add_tags(self, asset_ids: list[uuid.UUID], tags: list[str]) -> int:
        """Add tags to assets (merges with existing, no duplicates). Returns count updated."""
        if not asset_ids or not tags:
            return 0
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE assets "
                "SET tags = ARRAY(SELECT DISTINCT unnest(tags || %s::text[])) "
                "WHERE id = ANY(%s::uuid[]);",
                (tags, [str(aid) for aid in asset_ids]),
            )
            return cur.rowcount

    def update_asset_captions(
        self,
        asset_id: uuid.UUID,
        caption_text: str,
        caption_embedding: np.ndarray,
    ) -> bool:
        """Persist caption_text + caption_embedding for one asset.

        Guarded by `WHERE caption_text IS NULL` so this method will never
        overwrite a pre-existing caption. Returns True if a row was updated,
        False if the asset already had a caption (nothing to do).
        """
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE assets SET caption_text = %s, caption_embedding = %s "
                "WHERE id = %s AND caption_text IS NULL;",
                (caption_text, caption_embedding, str(asset_id)),
            )
            return cur.rowcount > 0

    def add_tags_by_source(self, source_video_id: uuid.UUID, tags: list[str]) -> int:
        """Add tags to all assets from a given source video. Returns count updated."""
        if not tags:
            return 0
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE assets "
                "SET tags = ARRAY(SELECT DISTINCT unnest(tags || %s::text[])) "
                "WHERE source_video_id = %s;",
                (tags, str(source_video_id)),
            )
            return cur.rowcount

    def delete_asset(self, asset_id: uuid.UUID) -> None:
        """Delete an asset row and its scene clip file from disk."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT file_path FROM assets WHERE id = %s;", (str(asset_id),))
            row = cur.fetchone()
            if row:
                clip_path = Path(row[0])
                if clip_path.exists():
                    clip_path.unlink()
                cur.execute("DELETE FROM assets WHERE id = %s;", (str(asset_id),))

    def list_all_asset_refs(self) -> list[tuple[uuid.UUID, str, str]]:
        """Return (id, file_path, filename) for every asset — lightweight scan for prune."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT id, file_path, filename FROM assets;")
            return [(row[0], row[1], row[2]) for row in cur.fetchall()]

    def list_all_source_video_refs(self) -> list[tuple[uuid.UUID, str, str]]:
        """Return (id, file_path, filename) for every source video."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT id, file_path, filename FROM source_videos;")
            return [(row[0], row[1], row[2]) for row in cur.fetchall()]

    def delete_assets_bulk(self, asset_ids: list[uuid.UUID]) -> int:
        """Delete many asset rows in a single statement. Returns rowcount.

        Cascades to asset_keyframes and asset_characters. Does not touch files
        on disk — this helper is intended for pruning rows whose files are
        already missing.
        """
        if not asset_ids:
            return 0
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "DELETE FROM assets WHERE id = ANY(%s::uuid[]);",
                ([str(i) for i in asset_ids],),
            )
            return cur.rowcount

    def delete_source_videos_bulk(self, source_video_ids: list[uuid.UUID]) -> int:
        """Delete many source_video rows in a single statement. Returns rowcount.

        assets.source_video_id is ON DELETE SET NULL, so scene rows are kept.
        """
        if not source_video_ids:
            return 0
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "DELETE FROM source_videos WHERE id = ANY(%s::uuid[]);",
                ([str(i) for i in source_video_ids],),
            )
            return cur.rowcount

    def list_assets(self, page: int = 1, page_size: int = 20) -> list[AssetRecord]:
        """Return assets paginated, ordered by created_at descending."""
        offset = (page - 1) * page_size
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._ASSET_COLS} FROM assets "
                "ORDER BY created_at DESC "
                "LIMIT %s OFFSET %s;",
                (page_size, offset),
            )
            return [self._row_to_asset(row) for row in cur.fetchall()]

    # -----------------------------------------------------------------------
    # CRUD — asset keyframes
    # -----------------------------------------------------------------------

    _KEYFRAME_COLS = (
        "id, asset_id, frame_index, timestamp_sec, content_embedding, style_embedding"
    )

    @staticmethod
    def _row_to_keyframe(row: tuple) -> KeyframeRecord:
        return KeyframeRecord(
            id=uuid.UUID(row[0]) if row[0] and not isinstance(row[0], uuid.UUID) else row[0],
            asset_id=uuid.UUID(row[1]) if row[1] and not isinstance(row[1], uuid.UUID) else row[1],
            frame_index=row[2],
            timestamp_sec=row[3],
            content_embedding=row[4],
            style_embedding=row[5],
        )

    def insert_keyframes(self, keyframes: list[KeyframeRecord]) -> None:
        """Batch-insert keyframe records for one or more assets."""
        if not keyframes:
            return
        with self._conn() as conn:
            cur = conn.cursor()
            for kf in keyframes:
                cur.execute(
                    """
                    INSERT INTO asset_keyframes
                        (asset_id, frame_index, timestamp_sec,
                         content_embedding, style_embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (asset_id, frame_index) DO UPDATE SET
                        timestamp_sec = EXCLUDED.timestamp_sec,
                        content_embedding = EXCLUDED.content_embedding,
                        style_embedding = EXCLUDED.style_embedding;
                    """,
                    (
                        str(kf.asset_id),
                        kf.frame_index,
                        kf.timestamp_sec,
                        kf.content_embedding,
                        kf.style_embedding,
                    ),
                )

    def get_keyframes_for_assets(
        self, asset_ids: list[uuid.UUID],
    ) -> dict[uuid.UUID, list[KeyframeRecord]]:
        """Batch-fetch keyframe embeddings for a set of assets."""
        if not asset_ids:
            return {}
        with self._conn() as conn:
            cur = conn.cursor()
            placeholders = ",".join(["%s"] * len(asset_ids))
            cur.execute(
                f"SELECT {self._KEYFRAME_COLS} FROM asset_keyframes "
                f"WHERE asset_id IN ({placeholders}) "
                "ORDER BY asset_id, frame_index;",
                [str(aid) for aid in asset_ids],
            )
            result: dict[uuid.UUID, list[KeyframeRecord]] = {}
            for row in cur.fetchall():
                kf = self._row_to_keyframe(row)
                result.setdefault(kf.asset_id, []).append(kf)
            return result

    def find_assets_without_keyframes(self) -> list[tuple[uuid.UUID, str]]:
        """Find assets that have content_embedding but no keyframes."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT a.id, a.file_path FROM assets a "
                "LEFT JOIN asset_keyframes ak ON a.id = ak.asset_id "
                "WHERE ak.id IS NULL AND a.content_embedding IS NOT NULL "
                "ORDER BY a.created_at;"
            )
            return [
                (uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0], row[1])
                for row in cur.fetchall()
            ]

    def find_assets_without_character_links(self) -> list[tuple[uuid.UUID, str]]:
        """Find assets with no entry in asset_characters (face backfill candidates)."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT a.id, a.file_path FROM assets a "
                "LEFT JOIN asset_characters ac ON a.id = ac.asset_id "
                "WHERE ac.asset_id IS NULL "
                "ORDER BY a.created_at;"
            )
            return [
                (uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0], row[1])
                for row in cur.fetchall()
            ]

    def update_asset_embeddings(
        self, asset_id: uuid.UUID, content_embedding: np.ndarray, style_embedding: np.ndarray,
    ) -> None:
        """Update the aggregate content and style embeddings for an asset."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE assets SET content_embedding = %s, style_embedding = %s WHERE id = %s;",
                (content_embedding, style_embedding, str(asset_id)),
            )

    # -----------------------------------------------------------------------
    # Vector search
    # -----------------------------------------------------------------------

    def search_by_content(
        self,
        embedding: np.ndarray,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
        character_id: uuid.UUID | None = None,
        min_character_confidence: float = 0.4,
    ) -> list[AssetRecord]:
        """Search assets by content embedding similarity (cosine distance).

        Filters:
            scene_type (str): exact match
            tags (list[str]): ANY match via && (overlap operator)
            min_duration (float): duration_seconds >= value
            max_duration (float): duration_seconds <= value

        Character filter:
            character_id: if provided, only assets linked to that character with
                asset_characters.confidence >= min_character_confidence are returned.
        """
        where_clauses = ["assets.content_embedding IS NOT NULL"]
        params: list[Any] = []
        join_sql = ""

        if character_id is not None:
            join_sql = (
                " JOIN asset_characters ON asset_characters.asset_id = assets.id "
            )
            where_clauses.append(
                "asset_characters.character_id = %s AND asset_characters.confidence >= %s"
            )
            params.extend([str(character_id), min_character_confidence])

        if filters:
            if "scene_type" in filters:
                where_clauses.append("assets.scene_type = %s")
                params.append(filters["scene_type"])
            if "tags" in filters:
                where_clauses.append("assets.tags && %s")
                params.append(filters["tags"])
            if "min_duration" in filters:
                where_clauses.append("assets.duration_seconds >= %s")
                params.append(filters["min_duration"])
            if "max_duration" in filters:
                where_clauses.append("assets.duration_seconds <= %s")
                params.append(filters["max_duration"])

        where_sql = " AND ".join(where_clauses)
        params.extend([embedding, limit])

        cols = ", ".join(f"assets.{c}" for c in self._ASSET_COLS.split(", "))
        sql = (
            f"SELECT {cols} FROM assets{join_sql} "
            f"WHERE {where_sql} "
            "ORDER BY assets.content_embedding <=> %s ASC "
            "LIMIT %s;"
        )

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            return [self._row_to_asset(row) for row in cur.fetchall()]

    def search_by_content_with_scores(
        self,
        embedding: np.ndarray,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
        character_id: uuid.UUID | None = None,
        min_character_confidence: float = 0.4,
    ) -> list[tuple[AssetRecord, float]]:
        """Search assets by content embedding, returning (asset, similarity_score) pairs.

        Score is ``1 - cosine_distance``, range [0, 1].  Results ordered
        descending by score (best match first). When ``character_id`` is
        provided, results are restricted to that character's linked assets.
        """
        where_clauses = ["assets.content_embedding IS NOT NULL"]
        params: list[Any] = []
        join_sql = ""

        if character_id is not None:
            join_sql = (
                " JOIN asset_characters ON asset_characters.asset_id = assets.id "
            )
            where_clauses.append(
                "asset_characters.character_id = %s AND asset_characters.confidence >= %s"
            )
            params.extend([str(character_id), min_character_confidence])

        if filters:
            if "scene_type" in filters:
                where_clauses.append("assets.scene_type = %s")
                params.append(filters["scene_type"])
            if "tags" in filters:
                where_clauses.append("assets.tags && %s")
                params.append(filters["tags"])
            if "min_duration" in filters:
                where_clauses.append("assets.duration_seconds >= %s")
                params.append(filters["min_duration"])
            if "max_duration" in filters:
                where_clauses.append("assets.duration_seconds <= %s")
                params.append(filters["max_duration"])

        where_sql = " AND ".join(where_clauses)

        # Param order must match SQL placeholder order:
        # SELECT %s (score embedding), JOIN + WHERE %s... (filters),
        # ORDER BY %s (embedding), LIMIT %s
        all_params: list[Any] = [embedding] + params + [embedding, limit]

        cols = ", ".join(f"assets.{c}" for c in self._ASSET_COLS.split(", "))
        sql = (
            f"SELECT {cols}, 1 - (assets.content_embedding <=> %s) AS score "
            f"FROM assets{join_sql} "
            f"WHERE {where_sql} "
            "ORDER BY assets.content_embedding <=> %s ASC "
            "LIMIT %s;"
        )

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, all_params)
            results = []
            for row in cur.fetchall():
                # row has _ASSET_COLS (21 columns) + score (1 column) = 22 total
                asset = self._row_to_asset(row[:21])
                score = float(row[21])
                results.append((asset, score))
            return results

    def search_by_caption_text(
        self,
        embedding: np.ndarray,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[AssetRecord]:
        """Search assets by caption_embedding similarity (cosine distance).

        Mirrors search_by_content but:
          - queries caption_embedding column
          - hard-filters WHERE caption_embedding IS NOT NULL (so rows pre-backfill
            are invisible to caption search — visual search still finds them)

        Filters supported: same as search_by_content (scene_type, tags,
        min_duration, max_duration). character_id filter deliberately omitted
        for this iteration; reopen if character-aware caption search is needed.
        """
        where_clauses = ["assets.caption_embedding IS NOT NULL"]
        params: list[Any] = []

        if filters:
            if "scene_type" in filters:
                where_clauses.append("assets.scene_type = %s")
                params.append(filters["scene_type"])
            if "tags" in filters:
                where_clauses.append("assets.tags && %s")
                params.append(filters["tags"])
            if "min_duration" in filters:
                where_clauses.append("assets.duration_seconds >= %s")
                params.append(filters["min_duration"])
            if "max_duration" in filters:
                where_clauses.append("assets.duration_seconds <= %s")
                params.append(filters["max_duration"])

        where_sql = " AND ".join(where_clauses)
        params.extend([embedding, limit])

        cols = ", ".join(f"assets.{c}" for c in self._ASSET_COLS.split(", "))
        sql = (
            f"SELECT {cols} FROM assets "
            f"WHERE {where_sql} "
            "ORDER BY assets.caption_embedding <=> %s ASC "
            "LIMIT %s;"
        )

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            return [self._row_to_asset(row) for row in cur.fetchall()]

    def search_by_caption_text_with_scores(
        self,
        embedding: np.ndarray,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[AssetRecord, float]]:
        """Search by caption_embedding, returning (asset, 1 - cosine_distance) pairs.

        Score range [0, 1]; 1.0 = identical direction. Results ordered
        descending by score.
        """
        where_clauses = ["assets.caption_embedding IS NOT NULL"]
        params: list[Any] = []

        if filters:
            if "scene_type" in filters:
                where_clauses.append("assets.scene_type = %s")
                params.append(filters["scene_type"])
            if "tags" in filters:
                where_clauses.append("assets.tags && %s")
                params.append(filters["tags"])
            if "min_duration" in filters:
                where_clauses.append("assets.duration_seconds >= %s")
                params.append(filters["min_duration"])
            if "max_duration" in filters:
                where_clauses.append("assets.duration_seconds <= %s")
                params.append(filters["max_duration"])

        where_sql = " AND ".join(where_clauses)

        # Param order must match SQL placeholder order:
        # SELECT %s (score embedding), WHERE %s... (filters),
        # ORDER BY %s (embedding), LIMIT %s
        all_params: list[Any] = [embedding] + params + [embedding, limit]

        cols = ", ".join(f"assets.{c}" for c in self._ASSET_COLS.split(", "))
        sql = (
            f"SELECT {cols}, 1 - (assets.caption_embedding <=> %s) AS score "
            f"FROM assets "
            f"WHERE {where_sql} "
            "ORDER BY assets.caption_embedding <=> %s ASC "
            "LIMIT %s;"
        )

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, all_params)
            results: list[tuple[AssetRecord, float]] = []
            for row in cur.fetchall():
                # row has _ASSET_COLS (21 columns) + score (1 column) = 22 total
                asset = self._row_to_asset(row[:21])
                score = float(row[21])
                results.append((asset, score))
            return results

    def find_assets_without_captions(self) -> list[tuple[uuid.UUID, str]]:
        """Return (asset_id, file_path) for assets that have no caption yet.

        Scans WHERE caption_text IS NULL AND caption_embedding IS NULL.
        Ordered by created_at ascending so backfill runs are stable and
        interruption-safe (resume by starting over; already-filled rows
        are skipped).
        """
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT id, file_path FROM assets "
                "WHERE caption_text IS NULL AND caption_embedding IS NULL "
                "ORDER BY created_at ASC;"
            )
            return [
                (uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0], row[1])
                for row in cur.fetchall()
            ]

    def search_by_style(
        self,
        style_vec: np.ndarray,
        limit: int = 10,
        min_similarity: float = 0.0,
    ) -> list[AssetRecord]:
        """Search assets by style embedding similarity (cosine distance).

        Optionally filter by minimum similarity threshold.
        """
        if min_similarity > 0.0:
            sql = (
                f"SELECT {self._ASSET_COLS} FROM assets "
                "WHERE style_embedding IS NOT NULL "
                "AND 1 - (style_embedding <=> %s) >= %s "
                "ORDER BY style_embedding <=> %s ASC "
                "LIMIT %s;"
            )
            params: list[Any] = [style_vec, min_similarity, style_vec, limit]
        else:
            sql = (
                f"SELECT {self._ASSET_COLS} FROM assets "
                "WHERE style_embedding IS NOT NULL "
                "ORDER BY style_embedding <=> %s ASC "
                "LIMIT %s;"
            )
            params: list[Any] = [style_vec, limit]

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            return [self._row_to_asset(row) for row in cur.fetchall()]

    def search_two_stage(
        self,
        content_emb: np.ndarray,
        style_anchor: np.ndarray | None = None,
        limit: int = 10,
        style_weight: float = 0.4,
        filters: dict[str, Any] | None = None,
        character_id: uuid.UUID | None = None,
        min_character_confidence: float = 0.4,
    ) -> list[AssetRecord]:
        """Two-stage search: content retrieval + keyframe/style re-ranking.

        1. Fetch top limit*3 candidates by content similarity (aggregate embedding).
        2. Fetch keyframes for candidates.
        3. Re-rank with blended score using max-keyframe similarity when available:
           final_score = (1 - style_weight) * content_score + style_weight * style_score

        When ``character_id`` is provided, stage 1 is restricted to that
        character's linked assets (confidence >= ``min_character_confidence``).
        """
        norm = np.linalg.norm(content_emb)
        if norm > 0:
            content_emb = content_emb / norm

        candidates = self.search_by_content(
            content_emb,
            limit=limit * 3,
            filters=filters,
            character_id=character_id,
            min_character_confidence=min_character_confidence,
        )

        if len(candidates) == 0:
            return []

        # Batch-fetch keyframes for re-ranking precision
        candidate_ids = [a.id for a in candidates if a.id is not None]
        keyframes_map = self.get_keyframes_for_assets(candidate_ids)

        if style_anchor is not None:
            style_norm = np.linalg.norm(style_anchor)
            if style_norm > 0:
                style_anchor = style_anchor / style_norm

        scored: list[tuple[float, AssetRecord]] = []
        for asset in candidates:
            kfs = keyframes_map.get(asset.id) if asset.id else None
            content_score = keyframe_content_score([content_emb], kfs, asset.content_embedding)
            style_score = keyframe_style_score(style_anchor, kfs, asset.style_embedding)
            final_score = (1 - style_weight) * content_score + style_weight * style_score
            scored.append((final_score, asset))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [asset for _, asset in scored[:limit]]

    def search_by_text(
        self,
        text: str,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None = None,
        limit: int = 10,
    ) -> list[AssetRecord]:
        """Convenience: embed text then search_two_stage."""
        content_emb = embedding_service.embed_text(text)
        return self.search_two_stage(
            content_emb, style_anchor=style_anchor, limit=limit,
        )

    # -----------------------------------------------------------------------
    # CRUD — generated videos
    # -----------------------------------------------------------------------

    def insert_generated_video(self, record: GeneratedVideoRecord) -> uuid.UUID:
        """Insert a generated video tracking record. Returns the generated UUID."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO generated_videos
                    (status, output_path, external_id, platform, actual_duration,
                     style_coherence, total_cost, hook_asset_ids,
                     settings, segments, costs, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::uuid[], %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    record.status,
                    record.output_path,
                    record.external_id,
                    record.platform,
                    record.actual_duration,
                    record.style_coherence,
                    record.total_cost,
                    [str(h) for h in record.hook_asset_ids] if record.hook_asset_ids else None,
                    json.dumps(record.settings),
                    json.dumps(record.segments),
                    json.dumps(record.costs),
                    json.dumps(record.metadata),
                ),
            )
            row = cur.fetchone()
            return uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0]

    _VALID_GV_STATUSES = {"draft", "approved", "rejected"}

    def update_generated_video_status(self, video_id: uuid.UUID, status: str) -> None:
        """Update the status of a generated video. Also sets updated_at."""
        if status not in self._VALID_GV_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of: {self._VALID_GV_STATUSES}")
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE generated_videos SET status = %s, updated_at = NOW() WHERE id = %s;",
                (status, str(video_id)),
            )
            if cur.rowcount == 0:
                logger.warning("No generated video found with id=%s for status update", video_id)

    def get_generated_video(self, video_id: uuid.UUID) -> GeneratedVideoRecord | None:
        """Retrieve a generated video record by ID."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._GENERATED_VIDEO_COLS} FROM generated_videos WHERE id = %s;",
                (str(video_id),),
            )
            row = cur.fetchone()
            return self._row_to_generated_video(row) if row else None

    def list_generated_videos(
        self,
        status: str | None = None,
        platform: str | None = None,
        limit: int = 50,
    ) -> list[GeneratedVideoRecord]:
        """List generated videos with optional filtering."""
        where_clauses: list[str] = []
        params: list[Any] = []

        if status is not None:
            where_clauses.append("status = %s")
            params.append(status)
        if platform is not None:
            where_clauses.append("platform = %s")
            params.append(platform)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        params.append(limit)

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._GENERATED_VIDEO_COLS} FROM generated_videos "
                f"{where_sql} ORDER BY created_at DESC LIMIT %s;",
                params,
            )
            return [self._row_to_generated_video(row) for row in cur.fetchall()]

    # -----------------------------------------------------------------------
    # CRUD — characters
    # -----------------------------------------------------------------------

    @staticmethod
    def _row_to_character(row: tuple) -> CharacterRecord:
        return CharacterRecord(
            id=uuid.UUID(row[0]) if row[0] and not isinstance(row[0], uuid.UUID) else row[0],
            name=row[1],
            face_embedding=row[2],
            thumbnail_path=row[3],
            source_type=row[4],
            metadata=row[5] or {},
            created_at=row[6],
            updated_at=row[7],
        )

    @staticmethod
    def _row_to_face_sample(row: tuple) -> CharacterFaceSampleRecord:
        return CharacterFaceSampleRecord(
            id=uuid.UUID(row[0]) if row[0] and not isinstance(row[0], uuid.UUID) else row[0],
            character_id=uuid.UUID(row[1]) if row[1] and not isinstance(row[1], uuid.UUID) else row[1],
            face_embedding=row[2],
            source_asset_id=(
                uuid.UUID(row[3]) if row[3] and not isinstance(row[3], uuid.UUID) else row[3]
            ),
            frame_timestamp=row[4],
            created_at=row[5],
        )

    def insert_character(self, record: CharacterRecord) -> uuid.UUID:
        """Insert a character. Returns the generated UUID."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO characters (name, face_embedding, thumbnail_path,
                                        source_type, metadata)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    record.name,
                    record.face_embedding,
                    record.thumbnail_path,
                    record.source_type,
                    json.dumps(record.metadata),
                ),
            )
            row = cur.fetchone()
            return uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0]

    def get_character(self, character_id: uuid.UUID) -> CharacterRecord | None:
        """Fetch a character by ID. Returns None if not found."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._CHARACTER_COLS} FROM characters WHERE id = %s;",
                (str(character_id),),
            )
            row = cur.fetchone()
            return self._row_to_character(row) if row else None

    def list_characters(self) -> list[CharacterRecord]:
        """Return all characters ordered by created_at descending."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._CHARACTER_COLS} FROM characters "
                "ORDER BY created_at DESC;"
            )
            return [self._row_to_character(row) for row in cur.fetchall()]

    _CHARACTER_UPDATABLE = {"name", "source_type", "thumbnail_path", "metadata"}

    def update_character(self, character_id: uuid.UUID, **fields: Any) -> None:
        """Update mutable fields of a character. Sets updated_at to NOW()."""
        unknown = set(fields) - self._CHARACTER_UPDATABLE
        if unknown:
            raise ValueError(f"Unknown character fields: {unknown}")
        if not fields:
            return
        set_parts: list[str] = []
        params: list[Any] = []
        for col, val in fields.items():
            if col == "metadata":
                set_parts.append("metadata = %s")
                params.append(json.dumps(val))
            else:
                set_parts.append(f"{col} = %s")
                params.append(val)
        set_parts.append("updated_at = NOW()")
        params.append(str(character_id))
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"UPDATE characters SET {', '.join(set_parts)} WHERE id = %s;",
                params,
            )

    def delete_character(self, character_id: uuid.UUID) -> None:
        """Delete a character. Cascades to asset_characters and character_face_samples."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM characters WHERE id = %s;", (str(character_id),))

    def merge_characters(
        self, source_id: uuid.UUID, target_id: uuid.UUID,
    ) -> int:
        """Merge ``source_id`` into ``target_id``.

        - Reassigns all asset_characters links from source → target. On asset
          overlap, keeps the higher confidence (does not downgrade).
        - Reassigns all character_face_samples from source → target.
        - Recalculates target's centroid from the combined samples.
        - Deletes the source character.

        Returns the target's new clip count. No-op (does not delete) when
        ``source_id == target_id``.
        """
        if source_id == target_id:
            count_row = self._count_assets_for_character(target_id)
            return count_row
        with self._conn() as conn:
            cur = conn.cursor()
            # Move asset_characters from source to target. ON CONFLICT, keep higher conf.
            cur.execute(
                """
                INSERT INTO asset_characters (asset_id, character_id, confidence, is_primary)
                SELECT asset_id, %s, confidence, is_primary
                FROM asset_characters
                WHERE character_id = %s
                ON CONFLICT (asset_id, character_id) DO UPDATE SET
                    confidence = GREATEST(asset_characters.confidence, EXCLUDED.confidence),
                    is_primary = asset_characters.is_primary OR EXCLUDED.is_primary;
                """,
                (str(target_id), str(source_id)),
            )
            cur.execute(
                "DELETE FROM asset_characters WHERE character_id = %s;",
                (str(source_id),),
            )
            # Move face samples
            cur.execute(
                "UPDATE character_face_samples SET character_id = %s WHERE character_id = %s;",
                (str(target_id), str(source_id)),
            )
            # Recalc target centroid in same transaction
            self._recalculate_character_centroid_cur(cur, target_id)
            # Drop source
            cur.execute("DELETE FROM characters WHERE id = %s;", (str(source_id),))
            # Count target's clips
            cur.execute(
                "SELECT COUNT(*) FROM asset_characters WHERE character_id = %s;",
                (str(target_id),),
            )
            return int(cur.fetchone()[0])

    def _count_assets_for_character(self, character_id: uuid.UUID) -> int:
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM asset_characters WHERE character_id = %s;",
                (str(character_id),),
            )
            return int(cur.fetchone()[0])

    # -----------------------------------------------------------------------
    # Asset-Character links
    # -----------------------------------------------------------------------

    def link_asset_to_character(
        self,
        asset_id: uuid.UUID,
        character_id: uuid.UUID,
        confidence: float,
        is_primary: bool = True,
    ) -> None:
        """Link an asset to a character (upsert — updates confidence if link exists)."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO asset_characters (asset_id, character_id, confidence, is_primary)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (asset_id, character_id) DO UPDATE SET
                    confidence = EXCLUDED.confidence,
                    is_primary = EXCLUDED.is_primary;
                """,
                (str(asset_id), str(character_id), confidence, is_primary),
            )

    def unlink_asset_from_character(
        self, asset_id: uuid.UUID, character_id: uuid.UUID,
    ) -> None:
        """Remove the link between an asset and a character."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "DELETE FROM asset_characters WHERE asset_id = %s AND character_id = %s;",
                (str(asset_id), str(character_id)),
            )

    def get_characters_for_asset(
        self, asset_id: uuid.UUID,
    ) -> list[tuple[CharacterRecord, float]]:
        """Return (character, confidence) pairs linked to an asset, ordered by confidence."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {', '.join('c.' + col for col in self._CHARACTER_COLS.split(', '))}, "
                "ac.confidence "
                "FROM characters c "
                "JOIN asset_characters ac ON ac.character_id = c.id "
                "WHERE ac.asset_id = %s "
                "ORDER BY ac.confidence DESC;",
                (str(asset_id),),
            )
            return [
                (self._row_to_character(row[:8]), float(row[8]))
                for row in cur.fetchall()
            ]

    def get_assets_for_character(
        self,
        character_id: uuid.UUID,
        min_confidence: float = 0.0,
    ) -> list[tuple[AssetRecord, float]]:
        """Return (asset, confidence) pairs linked to a character, ordered by confidence."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {', '.join('a.' + col for col in self._ASSET_COLS.split(', '))}, "
                "ac.confidence "
                "FROM assets a "
                "JOIN asset_characters ac ON ac.asset_id = a.id "
                "WHERE ac.character_id = %s AND ac.confidence >= %s "
                "ORDER BY ac.confidence DESC;",
                (str(character_id), min_confidence),
            )
            return [
                (self._row_to_asset(row[:21]), float(row[21]))
                for row in cur.fetchall()
            ]

    # -----------------------------------------------------------------------
    # Face samples & centroid maintenance
    # -----------------------------------------------------------------------

    def insert_face_sample(self, sample: CharacterFaceSampleRecord) -> uuid.UUID:
        """Insert a face sample and recompute the character's centroid."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO character_face_samples
                    (character_id, face_embedding, source_asset_id, frame_timestamp)
                VALUES (%s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    str(sample.character_id),
                    sample.face_embedding,
                    str(sample.source_asset_id) if sample.source_asset_id else None,
                    sample.frame_timestamp,
                ),
            )
            sample_id = cur.fetchone()[0]
            self._recalculate_character_centroid_cur(cur, sample.character_id)
            return uuid.UUID(sample_id) if not isinstance(sample_id, uuid.UUID) else sample_id

    def delete_face_sample(self, sample_id: uuid.UUID) -> None:
        """Delete a face sample and recompute the owning character's centroid."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "DELETE FROM character_face_samples WHERE id = %s RETURNING character_id;",
                (str(sample_id),),
            )
            row = cur.fetchone()
            if row is None:
                return
            char_id = row[0]
            if not isinstance(char_id, uuid.UUID):
                char_id = uuid.UUID(char_id)
            self._recalculate_character_centroid_cur(cur, char_id)

    def get_face_samples(
        self, character_id: uuid.UUID,
    ) -> list[CharacterFaceSampleRecord]:
        """Return all face samples for a character, ordered by created_at."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT {self._FACE_SAMPLE_COLS} FROM character_face_samples "
                "WHERE character_id = %s ORDER BY created_at;",
                (str(character_id),),
            )
            return [self._row_to_face_sample(row) for row in cur.fetchall()]

    def recalculate_character_centroid(self, character_id: uuid.UUID) -> None:
        """Recompute characters.face_embedding as the mean of its face samples."""
        with self._conn() as conn:
            cur = conn.cursor()
            self._recalculate_character_centroid_cur(cur, character_id)

    def _recalculate_character_centroid_cur(self, cur, character_id: uuid.UUID) -> None:
        """Recalculate centroid using an open cursor (keeps single-transaction semantics)."""
        cur.execute(
            "SELECT face_embedding FROM character_face_samples WHERE character_id = %s;",
            (str(character_id),),
        )
        rows = cur.fetchall()
        if not rows:
            cur.execute(
                "UPDATE characters SET face_embedding = NULL, updated_at = NOW() "
                "WHERE id = %s;",
                (str(character_id),),
            )
            return
        stacked = np.stack([np.asarray(r[0], dtype=np.float32) for r in rows])
        centroid = stacked.mean(axis=0).astype(np.float32)
        cur.execute(
            "UPDATE characters SET face_embedding = %s, updated_at = NOW() WHERE id = %s;",
            (centroid, str(character_id)),
        )
