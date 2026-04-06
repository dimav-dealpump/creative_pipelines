# Multi-Vector Keyframe Embeddings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace single-medoid content embedding with per-keyframe multi-vector storage and search, improving asset selection relevance.

**Architecture:** New `asset_keyframes` table stores 5 per-frame content+style embeddings per asset. The existing `assets.content_embedding`/`style_embedding` columns become L2-normalized means for fast pgvector pre-filtering. Asset selection re-ranks candidates using max-keyframe similarity. Ingest pipeline refactored to extract frames once and reuse across embedding, style, and auto-tag.

**Tech Stack:** PostgreSQL + pgvector, SigLIP 2, NumPy, PIL, ffmpeg, pytest

**Spec:** `docs/superpowers/specs/2026-04-06-keyframe-embeddings-design.md`

---

### Task 1: Database Schema — `asset_keyframes` Table and CRUD

**Files:**
- Modify: `src/assets/database.py:78-105` (add `KeyframeRecord` dataclass after `AssetRecord`)
- Modify: `src/assets/database.py:160-240` (add table creation to `migrate()`)
- Modify: `src/assets/database.py:620-700` (add keyframe CRUD methods after vector search section)
- Create: `migrations/002_keyframe_embeddings.sql`
- Test: `tests/test_database.py`

- [ ] **Step 1: Write failing tests for keyframe CRUD**

Add to `tests/test_database.py`:

```python
from src.assets.database import KeyframeRecord


@requires_db
class TestKeyframeCRUD:
    def test_insert_and_fetch_keyframes(self, db):
        """Insert keyframes for an asset, then batch-fetch them."""
        # Create a source video and asset first
        source = SourceVideoRecord(file_path="/tmp/kf_test.mp4", filename="kf_test.mp4")
        source_id = db.insert_source_video(source)
        asset = _make_asset_with_embeddings("/tmp/kf_scene_000.mp4")
        asset.source_video_id = source_id
        asset_id = db.insert_asset(asset)

        # Create keyframe records
        keyframes = []
        for i in range(5):
            content = np.random.randn(1152).astype(np.float32)
            content = content / np.linalg.norm(content)
            style = np.random.randn(149).astype(np.float32)
            style = style / np.linalg.norm(style)
            keyframes.append(KeyframeRecord(
                id=None,
                asset_id=asset_id,
                frame_index=i,
                timestamp_sec=i * 0.5,
                content_embedding=content,
                style_embedding=style,
            ))

        db.insert_keyframes(keyframes)
        result = db.get_keyframes_for_assets([asset_id])
        assert asset_id in result
        assert len(result[asset_id]) == 5
        assert result[asset_id][0].frame_index == 0
        assert result[asset_id][4].frame_index == 4
        assert result[asset_id][0].content_embedding.shape == (1152,)
        assert result[asset_id][0].style_embedding.shape == (149,)

    def test_fetch_keyframes_empty(self, db):
        """Fetching keyframes for non-existent asset returns empty dict."""
        fake_id = uuid.uuid4()
        result = db.get_keyframes_for_assets([fake_id])
        assert result == {}

    def test_keyframes_cascade_delete(self, db):
        """Deleting an asset cascades to its keyframes."""
        source = SourceVideoRecord(file_path="/tmp/kf_cascade.mp4", filename="kf_cascade.mp4")
        source_id = db.insert_source_video(source)
        asset = _make_asset_with_embeddings("/tmp/kf_cascade_scene.mp4")
        asset.source_video_id = source_id
        asset_id = db.insert_asset(asset)

        content = np.random.randn(1152).astype(np.float32)
        content = content / np.linalg.norm(content)
        style = np.random.randn(149).astype(np.float32)
        style = style / np.linalg.norm(style)
        db.insert_keyframes([KeyframeRecord(
            id=None, asset_id=asset_id, frame_index=0,
            timestamp_sec=0.5, content_embedding=content,
            style_embedding=style,
        )])
        db.delete_asset(asset_id)
        result = db.get_keyframes_for_assets([asset_id])
        assert result == {}

    def test_fetch_keyframes_multiple_assets(self, db):
        """Batch-fetch keyframes for multiple assets at once."""
        source = SourceVideoRecord(file_path="/tmp/kf_multi.mp4", filename="kf_multi.mp4")
        source_id = db.insert_source_video(source)

        asset_ids = []
        for j in range(2):
            asset = _make_asset_with_embeddings(f"/tmp/kf_multi_scene_{j}.mp4")
            asset.source_video_id = source_id
            asset_ids.append(db.insert_asset(asset))

        all_keyframes = []
        for aid in asset_ids:
            for i in range(3):
                content = np.random.randn(1152).astype(np.float32)
                content = content / np.linalg.norm(content)
                style = np.random.randn(149).astype(np.float32)
                style = style / np.linalg.norm(style)
                all_keyframes.append(KeyframeRecord(
                    id=None, asset_id=aid, frame_index=i,
                    timestamp_sec=i * 0.5, content_embedding=content,
                    style_embedding=style,
                ))
        db.insert_keyframes(all_keyframes)

        result = db.get_keyframes_for_assets(asset_ids)
        assert len(result) == 2
        assert len(result[asset_ids[0]]) == 3
        assert len(result[asset_ids[1]]) == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_database.py::TestKeyframeCRUD -v`
Expected: FAIL — `KeyframeRecord` not importable, `insert_keyframes` / `get_keyframes_for_assets` not found.

- [ ] **Step 3: Add `KeyframeRecord` dataclass**

Add after `AssetRecord` in `src/assets/database.py` (after line ~105):

```python
@dataclass
class KeyframeRecord:
    """A single keyframe embedding for a video asset."""
    asset_id: uuid.UUID
    frame_index: int
    timestamp_sec: float
    content_embedding: np.ndarray  # 1152d SigLIP 2
    style_embedding: np.ndarray    # 149d HSV histogram + stats
    id: uuid.UUID | None = None
```

- [ ] **Step 4: Add `asset_keyframes` table to `migrate()`**

In `src/assets/database.py`, inside the `migrate()` method, after the `idx_file_hash` index creation (around line 244) and before the Drive columns migration, add:

```python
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
```

- [ ] **Step 5: Add `insert_keyframes()` method**

Add after the `list_assets()` method (around line 618) in `src/assets/database.py`:

```python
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
```

- [ ] **Step 6: Add `get_keyframes_for_assets()` method**

Add right after `insert_keyframes()`:

```python
    def get_keyframes_for_assets(
        self, asset_ids: list[uuid.UUID],
    ) -> dict[uuid.UUID, list[KeyframeRecord]]:
        """Batch-fetch keyframe embeddings for a set of assets.

        Returns dict mapping asset_id -> list of KeyframeRecord, ordered by frame_index.
        Empty dict for IDs with no keyframes.
        """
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
```

- [ ] **Step 7: Add cleanup to test fixture**

In `tests/test_database.py`, update the `db` fixture cleanup to also delete keyframes:

```python
    with database._conn() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM asset_keyframes;")
        cur.execute("DELETE FROM generated_videos;")
        cur.execute("DELETE FROM assets;")
        cur.execute("DELETE FROM source_videos;")
```

- [ ] **Step 8: Create standalone SQL migration file**

Create `migrations/002_keyframe_embeddings.sql`:

```sql
-- Migration 002: Add asset_keyframes table for multi-vector search
-- Safe to run multiple times (idempotent)
-- Requires: pgvector extension already enabled

CREATE TABLE IF NOT EXISTS asset_keyframes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    asset_id UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    frame_index INT NOT NULL,
    timestamp_sec FLOAT NOT NULL,
    content_embedding vector(1152) NOT NULL,
    style_embedding vector(149) NOT NULL,
    UNIQUE (asset_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_kf_asset
    ON asset_keyframes (asset_id);

-- IVFFlat index: run after backfill when table has >= 1000 rows
-- Uncomment and execute manually:
-- CREATE INDEX IF NOT EXISTS idx_kf_content_emb
--     ON asset_keyframes USING ivfflat (content_embedding vector_cosine_ops)
--     WITH (lists = 30);
```

- [ ] **Step 9: Run tests to verify they pass**

Run: `pytest tests/test_database.py::TestKeyframeCRUD -v`
Expected: All 4 tests PASS.

- [ ] **Step 10: Commit**

```bash
git add src/assets/database.py tests/test_database.py migrations/002_keyframe_embeddings.sql
git commit -m "feat: add asset_keyframes table with CRUD and migration"
```

---

### Task 2: Embedding Pipeline — `embed_asset_full()` and Per-Frame Style

**Files:**
- Modify: `src/assets/embeddings.py:55-62` (update `AssetEmbeddings` dataclass)
- Modify: `src/assets/embeddings.py:345-367` (add `embed_asset_full()` method)
- Modify: `src/assets/embeddings.py:304-343` (add `compute_style_from_frames()`)
- Test: `tests/test_embeddings.py`

- [ ] **Step 1: Write failing tests for `embed_asset_full()` and per-frame style**

Add to `tests/test_embeddings.py`:

```python
@requires_ffmpeg
@requires_ml
class TestEmbedAssetFull:
    def test_returns_five_keyframe_content_embeddings(self, tmp_path):
        """embed_asset_full returns 5 content keyframe embeddings."""
        video = _make_test_video(tmp_path / "full.mp4", duration=5.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        assert len(result.keyframe_embeddings) == 5
        for kf in result.keyframe_embeddings:
            assert kf.shape == (1152,)
            assert abs(np.linalg.norm(kf) - 1.0) < 1e-4

    def test_returns_five_keyframe_style_embeddings(self, tmp_path):
        """embed_asset_full returns 5 style keyframe embeddings."""
        video = _make_test_video(tmp_path / "full_style.mp4", duration=5.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        assert len(result.keyframe_style_embeddings) == 5
        for sv in result.keyframe_style_embeddings:
            assert sv.shape == (149,)
            assert abs(np.linalg.norm(sv) - 1.0) < 1e-4

    def test_aggregate_is_normalized_mean(self, tmp_path):
        """Aggregate content_embedding is the L2-normalized mean of keyframes."""
        video = _make_test_video(tmp_path / "full_mean.mp4", duration=5.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        expected_mean = np.mean(result.keyframe_embeddings, axis=0)
        expected_mean = expected_mean / np.linalg.norm(expected_mean)
        np.testing.assert_allclose(result.content_embedding, expected_mean, atol=1e-5)

    def test_timestamps_are_correct(self, tmp_path):
        """Keyframe timestamps are evenly spaced across clip duration."""
        video = _make_test_video(tmp_path / "full_ts.mp4", duration=6.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        assert len(result.keyframe_timestamps) == 5
        # For a 6s clip with 5 frames: 1.0, 2.0, 3.0, 4.0, 5.0
        for i, ts in enumerate(result.keyframe_timestamps):
            expected = 6.0 * (i + 1) / 6
            assert abs(ts - expected) < 0.1


@requires_ffmpeg
@requires_ml
class TestComputeStyleFromFrame:
    def test_single_frame_style_vector(self, tmp_path):
        """compute_style_from_frame returns 149d normalized vector."""
        video = _make_test_video(tmp_path / "style_frame.mp4", duration=2.0, color="blue")
        from src.assets.embeddings import EmbeddingService, extract_frames
        frames = extract_frames(video, num_frames=1)
        service = EmbeddingService()
        style_vec = service.compute_style_from_frame(frames[0])
        assert style_vec.shape == (149,)
        assert abs(np.linalg.norm(style_vec) - 1.0) < 1e-4
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_embeddings.py::TestEmbedAssetFull tests/test_embeddings.py::TestComputeStyleFromFrame -v`
Expected: FAIL — `embed_asset_full`, `keyframe_style_embeddings`, `keyframe_timestamps`, `compute_style_from_frame` not found.

- [ ] **Step 3: Update `AssetEmbeddings` dataclass**

In `src/assets/embeddings.py`, update the dataclass (around line 55):

```python
@dataclass
class AssetEmbeddings:
    """Combined embeddings for a single video asset."""

    content_embedding: np.ndarray  # 1152d SigLIP 2 (mean of keyframes)
    style_embedding: np.ndarray  # 149d HSV histogram + stats (mean of keyframes)
    keyframe_embeddings: list[np.ndarray]  # per-frame SigLIP embeddings
    keyframe_style_embeddings: list[np.ndarray] = field(default_factory=list)  # per-frame 149d style
    keyframe_timestamps: list[float] = field(default_factory=list)  # per-frame timestamps in seconds
```

Add `from dataclasses import dataclass, field` to imports if `field` is not already imported.

- [ ] **Step 4: Add `compute_style_from_frame()` method**

Add to the `EmbeddingService` class, after `compute_style_vector()` (around line 343):

```python
    def compute_style_from_frame(self, frame: Image.Image) -> np.ndarray:
        """Compute a 149d style embedding from a single PIL Image frame.

        Same formula as compute_style_vector but for one frame instead of
        averaging across multiple frames.
        """
        pixels_hsv = np.array(frame.convert("HSV")).reshape(-1, 3).astype(np.float32)
        histogram = self._hsv_histogram(pixels_hsv)
        stats = self._frame_stats(pixels_hsv, frame)

        hist_norm = np.linalg.norm(histogram)
        stats_norm = np.linalg.norm(stats)
        if hist_norm > 0:
            histogram = histogram / hist_norm
        if stats_norm > 0:
            stats = stats / stats_norm

        vec = np.concatenate([histogram, stats])
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
```

- [ ] **Step 5: Add `embed_asset_full()` method**

Add to `EmbeddingService` class, after `embed_asset()`:

```python
    def embed_asset_full(
        self, video_path: Path, num_frames: int = 5,
    ) -> AssetEmbeddings:
        """Extract frames once, compute all embeddings in a single pass.

        Returns AssetEmbeddings with:
        - content_embedding: L2-normalized mean of keyframe content vectors
        - style_embedding: L2-normalized mean of keyframe style vectors
        - keyframe_embeddings: list of per-frame content vectors (1152d each)
        - keyframe_style_embeddings: list of per-frame style vectors (149d each)
        - keyframe_timestamps: list of per-frame timestamps in seconds
        """
        # Step 1: Extract frames once
        duration = _probe_duration(video_path)
        timestamps = [
            duration * (i + 1) / (num_frames + 1)
            for i in range(num_frames)
        ]
        frames = extract_frames(video_path, num_frames=num_frames)

        # Step 2: Content embeddings (SigLIP) for each frame
        keyframe_embeddings = [self.embed_image(frame) for frame in frames]

        # Step 3: Style embeddings (HSV) for each frame
        keyframe_style_embeddings = [
            self.compute_style_from_frame(frame) for frame in frames
        ]

        # Step 4: Aggregate content = L2-normalized mean
        mean_content = np.mean(keyframe_embeddings, axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_content)
        if norm > 0:
            mean_content = mean_content / norm

        # Step 5: Aggregate style = L2-normalized mean
        mean_style = np.mean(keyframe_style_embeddings, axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_style)
        if norm > 0:
            mean_style = mean_style / norm

        return AssetEmbeddings(
            content_embedding=mean_content,
            style_embedding=mean_style,
            keyframe_embeddings=keyframe_embeddings,
            keyframe_style_embeddings=keyframe_style_embeddings,
            keyframe_timestamps=timestamps,
        )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_embeddings.py::TestEmbedAssetFull tests/test_embeddings.py::TestComputeStyleFromFrame -v`
Expected: All 5 tests PASS.

- [ ] **Step 7: Commit**

```bash
git add src/assets/embeddings.py tests/test_embeddings.py
git commit -m "feat: add embed_asset_full() with per-frame content and style embeddings"
```

---

### Task 3: Refactor `auto_tag()` to Accept Pre-Computed Embeddings

**Files:**
- Modify: `src/assets/ingest.py:223-248` (update `auto_tag()` signature and logic)
- Test: `tests/test_embeddings.py` (or a new test in `tests/test_ingest.py` if it exists)

- [ ] **Step 1: Write failing test for auto_tag with pre-computed embeddings**

Add to `tests/test_embeddings.py`:

```python
@requires_ffmpeg
@requires_ml
class TestAutoTagPrecomputed:
    def test_auto_tag_with_precomputed_matches_fresh(self, tmp_path):
        """auto_tag with pre-computed embeddings returns same tags as fresh extraction."""
        video = _make_test_video(tmp_path / "autotag.mp4", duration=3.0, color="green")
        from src.assets.database import AssetDatabase
        from src.assets.embeddings import EmbeddingService, extract_frames
        from src.assets.ingest import AssetIngestor

        # We need a minimal ingestor to call auto_tag — mock the DB
        from unittest.mock import MagicMock
        mock_db = MagicMock(spec=AssetDatabase)
        service = EmbeddingService()
        ingestor = AssetIngestor(mock_db, service, tmp_path)

        # Fresh tags (extracts frames internally)
        tags_fresh = ingestor.auto_tag(video_path=video)

        # Pre-computed embeddings
        frames = extract_frames(video, num_frames=3)
        frame_embeddings = [service.embed_image(f) for f in frames]
        tags_precomputed = ingestor.auto_tag(frame_embeddings=frame_embeddings)

        assert tags_fresh == tags_precomputed

    def test_auto_tag_precomputed_skips_frame_extraction(self, tmp_path):
        """When frame_embeddings is provided, no ffmpeg calls are made."""
        from src.assets.database import AssetDatabase
        from src.assets.embeddings import EmbeddingService
        from src.assets.ingest import AssetIngestor
        from unittest.mock import MagicMock, patch

        mock_db = MagicMock(spec=AssetDatabase)
        service = EmbeddingService()
        ingestor = AssetIngestor(mock_db, service, tmp_path)

        fake_embeddings = [np.random.randn(1152).astype(np.float32) for _ in range(3)]
        for i in range(len(fake_embeddings)):
            fake_embeddings[i] = fake_embeddings[i] / np.linalg.norm(fake_embeddings[i])

        with patch("src.assets.ingest.extract_frames") as mock_extract:
            ingestor.auto_tag(frame_embeddings=fake_embeddings)
            mock_extract.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_embeddings.py::TestAutoTagPrecomputed -v`
Expected: FAIL — `auto_tag()` does not accept `frame_embeddings` parameter.

- [ ] **Step 3: Update `auto_tag()` in `src/assets/ingest.py`**

Replace the `auto_tag` method (lines 223-248):

```python
    def auto_tag(
        self,
        video_path: Path | None = None,
        frame_embeddings: list[np.ndarray] | None = None,
    ) -> list[str]:
        """Auto-tag a video by matching frames against predefined scene descriptions.

        If frame_embeddings are provided, uses them directly (no frame extraction).
        Otherwise, samples 3 frames from video_path, embeds each with SigLIP.
        Returns top-3 tags with avg similarity > 0.15.
        """
        if frame_embeddings is None:
            if video_path is None:
                raise ValueError("Either video_path or frame_embeddings must be provided")
            from src.assets.embeddings import extract_frames
            frames = extract_frames(video_path, num_frames=3)
            frame_embeddings = [self.embedding_service.embed_image(f) for f in frames]

        desc_embeddings = self._get_desc_embeddings()

        scores: dict[str, float] = {}
        for desc, desc_vec in desc_embeddings.items():
            sims = [float(np.dot(fv, desc_vec)) for fv in frame_embeddings]
            scores[desc] = sum(sims) / len(sims)

        filtered = [(desc, score) for desc, score in scores.items() if score > 0.15]
        filtered.sort(key=lambda x: x[1], reverse=True)
        return [desc for desc, _ in filtered[:3]]
```

Also add the import at the top of `ingest.py` if not present:

```python
from src.assets.embeddings import extract_frames
```

And remove the inline `from src.assets.embeddings import extract_frames` in the old `auto_tag` method body (line 229).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_embeddings.py::TestAutoTagPrecomputed -v`
Expected: Both tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/assets/ingest.py tests/test_embeddings.py
git commit -m "refactor: auto_tag accepts pre-computed embeddings, skipping frame extraction"
```

---

### Task 4: Refactor Ingest Pipeline to Single-Pass Embedding + Store Keyframes

**Files:**
- Modify: `src/assets/ingest.py:250-370` (`ingest_file()` — main ingest path)
- Modify: `src/assets/ingest.py:408-485` (`_process_drive_download()` — Drive ingest path)
- Modify: `src/assets/ingest.py:585-679` (`ingest_precut_clips()` — precut path)

- [ ] **Step 1: Refactor `ingest_file()` scene processing loop**

In `src/assets/ingest.py`, replace the scene processing loop inside `ingest_file()` (the `for i, (start_sec, end_sec) in enumerate(scenes):` block, lines ~322-361):

```python
        # Step 6-7: Split and process each scene
        asset_ids: list[uuid.UUID] = []
        for i, (start_sec, end_sec) in enumerate(scenes):
            scene_filename = f"{source_video_id}_scene_{i:03d}.mp4"
            scene_path = self.scenes_dir / scene_filename

            # Split and re-encode
            _split_and_reencode(video_path, scene_path, start_sec, end_sec)

            # Extract scene metadata
            scene_meta = _ffprobe_metadata(scene_path)

            # Single-pass embedding: content + style + keyframes
            embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

            # Auto-tag using pre-computed content embeddings (no extra frame extraction)
            auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings)
            all_tags = list(set((tags or []) + auto_tags))

            # Create asset record with aggregate embeddings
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
                content_embedding=embeddings.content_embedding,
                style_embedding=embeddings.style_embedding,
                scene_type=scene_type,
                tags=all_tags,
                source=source,
            )
            asset_id = self.db.insert_asset(asset_record)

            # Store per-keyframe embeddings
            keyframes = [
                KeyframeRecord(
                    id=None,
                    asset_id=asset_id,
                    frame_index=fi,
                    timestamp_sec=embeddings.keyframe_timestamps[fi],
                    content_embedding=embeddings.keyframe_embeddings[fi],
                    style_embedding=embeddings.keyframe_style_embeddings[fi],
                )
                for fi in range(len(embeddings.keyframe_embeddings))
            ]
            self.db.insert_keyframes(keyframes)

            asset_ids.append(asset_id)
            logger.info("Inserted asset %s (scene %d/%d)", asset_id, i + 1, len(scenes))
```

Add the import at the top of `ingest.py`:

```python
from src.assets.database import AssetDatabase, AssetRecord, SourceVideoRecord, KeyframeRecord
```

- [ ] **Step 2: Refactor `_process_drive_download()` scene loop**

Apply the same pattern to the Drive ingest loop (lines ~451-474). Replace:

```python
            asset_ids: list[uuid.UUID] = []
            for i, (start_sec, end_sec) in enumerate(scenes):
                scene_filename = f"{source_video_id}_scene_{i:03d}.mp4"
                scene_path = self.scenes_dir / scene_filename
                _split_and_reencode(temp_path, scene_path, start_sec, end_sec)
                scene_meta = _ffprobe_metadata(scene_path)

                # Single-pass embedding
                embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

                # Auto-tag using pre-computed embeddings
                auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings)
                all_tags = list(set((tags or []) + auto_tags))

                asset_record = AssetRecord(
                    file_path=str(scene_path), filename=scene_filename,
                    source_video_id=source_video_id, scene_index=i,
                    start_sec=start_sec, end_sec=end_sec,
                    duration_seconds=scene_meta["duration_seconds"],
                    resolution_w=scene_meta["resolution_w"], resolution_h=scene_meta["resolution_h"],
                    fps=scene_meta["fps"], file_size_bytes=scene_meta["file_size_bytes"],
                    content_embedding=embeddings.content_embedding,
                    style_embedding=embeddings.style_embedding,
                    scene_type=scene_type, tags=all_tags, source=source,
                )
                asset_id = self.db.insert_asset(asset_record)

                # Store keyframes
                keyframes = [
                    KeyframeRecord(
                        id=None, asset_id=asset_id, frame_index=fi,
                        timestamp_sec=embeddings.keyframe_timestamps[fi],
                        content_embedding=embeddings.keyframe_embeddings[fi],
                        style_embedding=embeddings.keyframe_style_embeddings[fi],
                    )
                    for fi in range(len(embeddings.keyframe_embeddings))
                ]
                self.db.insert_keyframes(keyframes)

                asset_ids.append(asset_id)
                logger.info("Inserted asset %s (scene %d/%d)", asset_id, i + 1, len(scenes))
```

- [ ] **Step 3: Refactor `ingest_precut_clips()` embedding section**

In the precut clips loop (around lines 649-674), replace the embedding + auto_tag section:

```python
            # Single-pass embedding
            embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

            # Auto-tag using pre-computed embeddings
            auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings)
            all_tags = list(set((tags or []) + auto_tags))

            # Insert asset with aggregate embeddings
            asset_record = AssetRecord(
                file_path=str(scene_path),
                filename=scene_filename,
                source_video_id=source_video_id,
                scene_index=0,
                start_sec=0.0,
                end_sec=meta["duration_seconds"],
                duration_seconds=scene_meta["duration_seconds"],
                resolution_w=scene_meta["resolution_w"],
                resolution_h=scene_meta["resolution_h"],
                fps=scene_meta["fps"],
                file_size_bytes=scene_meta["file_size_bytes"],
                content_embedding=embeddings.content_embedding,
                style_embedding=embeddings.style_embedding,
                tags=all_tags,
                source=source,
            )
            asset_id = self.db.insert_asset(asset_record)

            # Store keyframes
            keyframes = [
                KeyframeRecord(
                    id=None, asset_id=asset_id, frame_index=fi,
                    timestamp_sec=embeddings.keyframe_timestamps[fi],
                    content_embedding=embeddings.keyframe_embeddings[fi],
                    style_embedding=embeddings.keyframe_style_embeddings[fi],
                )
                for fi in range(len(embeddings.keyframe_embeddings))
            ]
            self.db.insert_keyframes(keyframes)

            asset_ids.append(asset_id)
            logger.info("Ingested precut clip %s -> asset %s", clip_path.name, asset_id)
```

- [ ] **Step 4: Run existing ingest tests to verify nothing is broken**

Run: `pytest tests/ -k "ingest" -v`
Expected: All existing tests PASS (some may be skipped if they require DB/ffmpeg).

- [ ] **Step 5: Commit**

```bash
git add src/assets/ingest.py
git commit -m "refactor: ingest pipeline uses single-pass embedding and stores keyframes"
```

---

### Task 5: Asset Selector — Keyframe-Based Scoring

**Files:**
- Modify: `src/pipeline/asset_selector.py:82-124` (`_score_candidate()`)
- Modify: `src/pipeline/asset_selector.py:161-210` (`_select_for_segment()`)
- Modify: `src/pipeline/asset_selector.py:212-255` (`_fill_duration()`)
- Test: `tests/test_asset_selector.py`

- [ ] **Step 1: Write failing tests for keyframe-based scoring**

Add to `tests/test_asset_selector.py`:

```python
from src.assets.database import KeyframeRecord


def _make_keyframe(asset_id, frame_index, content_dir=0.0, style_dir=0.0):
    """Create a KeyframeRecord with deterministic embeddings."""
    content = np.random.randn(1152).astype(np.float32)
    content[0] += content_dir
    content = content / np.linalg.norm(content)
    style = np.random.randn(149).astype(np.float32)
    style[0] += style_dir
    style = style / np.linalg.norm(style)
    return KeyframeRecord(
        id=None,
        asset_id=asset_id,
        frame_index=frame_index,
        timestamp_sec=frame_index * 0.5,
        content_embedding=content,
        style_embedding=style,
    )


class TestKeyframeScoring:
    def test_keyframe_score_uses_max_across_frames(self):
        """With keyframes, content score is max(dot(q, kf)) across all keyframes."""
        selector = AssetSelector()

        # Create an asset whose aggregate embedding is mediocre
        asset = _make_asset_record()

        # Create keyframes where frame 2 is a much better match
        query_vec = np.random.randn(1152).astype(np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        keyframes = [_make_keyframe(asset.id, i) for i in range(3)]
        # Make frame 2 highly similar to query
        keyframes[2] = KeyframeRecord(
            id=None, asset_id=asset.id, frame_index=2,
            timestamp_sec=1.0,
            content_embedding=query_vec.copy(),  # perfect match
            style_embedding=keyframes[2].style_embedding,
        )

        score_with_kf = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=keyframes,
        )
        score_without_kf = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=None,
        )
        # Keyframe score should be higher because frame 2 is a perfect match
        assert score_with_kf > score_without_kf

    def test_keyframe_style_uses_max(self):
        """With keyframes and style_anchor, style score is max across keyframe styles."""
        selector = AssetSelector()
        asset = _make_asset_record()

        style_anchor = np.random.randn(149).astype(np.float32)
        style_anchor = style_anchor / np.linalg.norm(style_anchor)

        keyframes = [_make_keyframe(asset.id, i) for i in range(3)]
        # Make frame 1 style identical to anchor
        keyframes[1] = KeyframeRecord(
            id=None, asset_id=asset.id, frame_index=1,
            timestamp_sec=0.5,
            content_embedding=keyframes[1].content_embedding,
            style_embedding=style_anchor.copy(),
        )

        query_vec = np.random.randn(1152).astype(np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        score = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=style_anchor, style_consistency=0.5,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=keyframes,
        )
        # Style component should be high since one keyframe perfectly matches
        # With style_consistency=0.5, style_weight = 0.5 * 0.8 = 0.4
        # Style score = 1.0 (perfect match)
        assert score > 0.3  # sanity: score is meaningfully positive

    def test_fallback_when_no_keyframes(self):
        """Without keyframes, scoring falls back to aggregate embedding."""
        selector = AssetSelector()
        asset = _make_asset_record()
        query_vec = np.random.randn(1152).astype(np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        score_none = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=None,
        )
        score_empty = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=[],
        )
        # Both should produce the same score (aggregate fallback)
        assert abs(score_none - score_empty) < 1e-6
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_asset_selector.py::TestKeyframeScoring -v`
Expected: FAIL — `_score_candidate()` does not accept `keyframes` parameter.

- [ ] **Step 3: Update `_score_candidate()` to use keyframes**

In `src/pipeline/asset_selector.py`, update the method signature and body (lines 82-124):

```python
    def _score_candidate(
        self,
        asset: AssetRecord,
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        style_consistency: float,
        segment_target_duration: float,
        selected_asset_ids: set[UUID],
        keyframes: list[KeyframeRecord] | None = None,
    ) -> float:
        """Score a candidate asset with composite formula.

        When keyframes are provided, uses max-keyframe similarity for content
        and style scores. Falls back to aggregate embeddings otherwise.
        """
        if asset.content_embedding is None:
            return 0.0
        if not query_embeddings:
            return 0.0

        content_weight = (1 - style_consistency) * self.content_style_budget
        style_weight = style_consistency * self.content_style_budget

        # Content score: max across keyframes (or aggregate fallback)
        if keyframes:
            content_score = max(
                float(np.dot(q, kf.content_embedding))
                for q in query_embeddings
                for kf in keyframes
            )
        else:
            content_score = max(
                float(np.dot(q, asset.content_embedding)) for q in query_embeddings
            )

        # Style score: max across keyframes (or aggregate fallback)
        if style_anchor is not None:
            if keyframes:
                style_score = max(
                    float(np.dot(style_anchor, kf.style_embedding))
                    for kf in keyframes
                )
            elif asset.style_embedding is not None:
                style_score = float(np.dot(style_anchor, asset.style_embedding))
            else:
                style_score = 0.0
        else:
            style_score = 0.0

        dur = asset.duration_seconds or 0.0
        if segment_target_duration > 0:
            duration_fit = max(
                0.0, 1.0 - abs(dur - segment_target_duration) / segment_target_duration
            )
        else:
            duration_fit = 0.0

        variety_score = -0.7 if asset.id in selected_asset_ids else 0.0

        return (
            content_weight * content_score
            + style_weight * style_score
            + self.duration_weight * duration_fit
            + self.variety_weight * variety_score
        )
```

Add the import at the top of `asset_selector.py`:

```python
from src.assets.database import AssetDatabase, AssetRecord, KeyframeRecord
```

(Replace the existing `from src.assets.database import AssetDatabase, AssetRecord` line.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_asset_selector.py::TestKeyframeScoring -v`
Expected: All 3 tests PASS.

- [ ] **Step 5: Run all existing asset_selector tests to check for regressions**

Run: `pytest tests/test_asset_selector.py -v`
Expected: All existing tests PASS (the new `keyframes` param defaults to `None`, so existing callers are unaffected).

- [ ] **Step 6: Update `_select_for_segment()` to batch-fetch and pass keyframes**

In `src/pipeline/asset_selector.py`, update `_select_for_segment()` (lines ~161-210). Add `database` parameter usage to fetch keyframes and pass them through:

After the `candidates = self._fetch_candidates(...)` call and the `valid` list filtering, add keyframe fetching and pass keyframes to scoring:

```python
        # Batch-fetch keyframes for candidates
        candidate_ids = [a.id for a in valid if a.id is not None]
        keyframes_map = database.get_keyframes_for_assets(candidate_ids)

        scored = [
            (self._score_candidate(
                asset=a, query_embeddings=query_embeddings, style_anchor=style_anchor,
                style_consistency=style_consistency,
                segment_target_duration=segment.target_duration,
                selected_asset_ids=selected_asset_ids,
                keyframes=keyframes_map.get(a.id),
            ), a)
            for a in valid
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
```

- [ ] **Step 7: Update `_fill_duration()` score reporting to use keyframes**

In `_fill_duration()` (lines ~212-255), the per-asset content/style scores are recalculated for reporting. Update to also use keyframes:

After the `for _, asset in picked:` loop, add keyframes_map fetching and pass keyframes when computing reported scores. The method needs to accept `keyframes_map` as an optional parameter:

Update signature:
```python
    def _fill_duration(
        self,
        segment: ScriptSegment,
        scored: list[tuple[float, AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
    ) -> SegmentAssets:
```

Update the score reporting loop:
```python
        content_scores: list[float] = []
        style_scores: list[float] = []
        for _, asset in picked:
            kfs = keyframes_map.get(asset.id) if keyframes_map else None
            if kfs:
                cs = max(
                    float(np.dot(q, kf.content_embedding))
                    for q in query_embeddings
                    for kf in kfs
                )
            elif asset.content_embedding is not None and query_embeddings:
                cs = max(float(np.dot(q, asset.content_embedding)) for q in query_embeddings)
            else:
                cs = 0.0
            content_scores.append(cs)

            if style_anchor is not None:
                if kfs:
                    style_scores.append(max(
                        float(np.dot(style_anchor, kf.style_embedding)) for kf in kfs
                    ))
                elif asset.style_embedding is not None:
                    style_scores.append(float(np.dot(style_anchor, asset.style_embedding)))
                else:
                    style_scores.append(0.0)
            else:
                style_scores.append(0.0)
```

Update all callers of `_fill_duration` to pass `keyframes_map`:
- In `_select_for_segment()`: `self._fill_duration(segment, scored, query_embeddings, style_anchor, keyframes_map=keyframes_map)`
- In `_select_average()` second pass: `self._fill_duration(seg, scored, query_embeddings, mean_style, keyframes_map=keyframes_map)`

- [ ] **Step 8: Update `_select_average()` second pass to fetch and use keyframes**

In the `_select_average()` method (lines ~450-516), the second pass re-ranks cached candidates. Update to fetch keyframes:

After `per_segment_candidates` is built, fetch keyframes for all candidates:

```python
        # Batch-fetch all keyframes for all candidates across segments
        all_candidate_ids = set()
        for _, _, valid in per_segment_candidates:
            for a in valid:
                if a.id is not None:
                    all_candidate_ids.add(a.id)
        keyframes_map = database.get_keyframes_for_assets(list(all_candidate_ids))
```

Update the second-pass scoring to pass keyframes:
```python
            scored = [(self._score_candidate(a, query_embeddings, mean_style,
                                            style_config.consistency, seg.target_duration,
                                            selected_asset_ids,
                                            keyframes=keyframes_map.get(a.id)), a) for a in valid]
```

And pass keyframes_map to `_fill_duration`:
```python
            sa = self._fill_duration(seg, scored, query_embeddings, mean_style, keyframes_map=keyframes_map)
```

- [ ] **Step 9: Run all asset selector tests**

Run: `pytest tests/test_asset_selector.py -v`
Expected: All tests PASS (existing tests pass `database` as a mock — `get_keyframes_for_assets` returns `{}` by default from MagicMock, which triggers fallback path).

- [ ] **Step 10: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py
git commit -m "feat: asset selector uses keyframe-level scoring with aggregate fallback"
```

---

### Task 6: Update `search_two_stage()` with Keyframe Re-Ranking

**Files:**
- Modify: `src/assets/database.py:703-749` (`search_two_stage()`)
- Test: `tests/test_database.py`

- [ ] **Step 1: Write failing test for keyframe-enhanced two-stage search**

Add to `tests/test_database.py`:

```python
@requires_db
class TestTwoStageKeyframes:
    def test_two_stage_uses_keyframes_for_reranking(self, db):
        """search_two_stage re-ranks using keyframe embeddings when available."""
        # Create source + 2 assets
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
        # Asset A should rank first due to keyframe precision
        assert results[0].id == aid_a
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_database.py::TestTwoStageKeyframes -v`
Expected: FAIL or unexpected ranking (no keyframe re-ranking yet).

- [ ] **Step 3: Update `search_two_stage()` to use keyframe re-ranking**

In `src/assets/database.py`, replace the re-ranking section of `search_two_stage()` (lines ~732-749):

```python
    def search_two_stage(
        self,
        content_emb: np.ndarray,
        style_anchor: np.ndarray | None = None,
        limit: int = 10,
        style_weight: float = 0.4,
        filters: dict[str, Any] | None = None,
    ) -> list[AssetRecord]:
        """Two-stage search: content retrieval + keyframe/style re-ranking.

        1. Fetch top limit*3 candidates by content similarity (aggregate embedding).
        2. Fetch keyframes for candidates.
        3. Re-rank with blended score using max-keyframe similarity when available:
           final_score = (1 - style_weight) * content_score + style_weight * style_score
        """
        norm = np.linalg.norm(content_emb)
        if norm > 0:
            content_emb = content_emb / norm

        candidates = self.search_by_content(content_emb, limit=limit * 3, filters=filters)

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

            # Content score: max across keyframes or aggregate fallback
            if kfs:
                content_score = max(
                    float(np.dot(content_emb, kf.content_embedding)) for kf in kfs
                )
            elif asset.content_embedding is not None:
                content_score = float(np.dot(content_emb, asset.content_embedding))
            else:
                content_score = 0.0

            # Style score: max across keyframes or aggregate fallback
            if style_anchor is not None:
                if kfs:
                    style_score = max(
                        float(np.dot(style_anchor, kf.style_embedding)) for kf in kfs
                    )
                elif asset.style_embedding is not None:
                    style_score = float(np.dot(style_anchor, asset.style_embedding))
                else:
                    style_score = 0.0
            else:
                style_score = 0.0

            final_score = (1 - style_weight) * content_score + style_weight * style_score
            scored.append((final_score, asset))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [asset for _, asset in scored[:limit]]
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_database.py::TestTwoStageKeyframes -v`
Expected: PASS.

Run: `pytest tests/test_database.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "feat: search_two_stage re-ranks using keyframe embeddings"
```

---

### Task 7: Backfill CLI Command

**Files:**
- Modify: `src/cli.py` (add `backfill-keyframes` subcommand)
- Modify: `src/assets/ingest.py` (add `backfill_keyframes()` method to `AssetIngestor`)

- [ ] **Step 1: Add `backfill_keyframes()` method to `AssetIngestor`**

In `src/assets/ingest.py`, add after `get_storage_stats()` (around line 703):

```python
    def backfill_keyframes(
        self,
        batch_size: int = 50,
        num_frames: int = 5,
    ) -> int:
        """Backfill keyframe embeddings for assets that don't have them.

        Also updates aggregate embeddings (content_embedding, style_embedding)
        to be the L2-normalized mean of keyframes.

        Returns the number of assets backfilled.
        """
        from tqdm import tqdm

        # Find assets without keyframes
        with self.db._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT a.id, a.file_path FROM assets a "
                "LEFT JOIN asset_keyframes ak ON a.id = ak.asset_id "
                "WHERE ak.id IS NULL AND a.content_embedding IS NOT NULL "
                "ORDER BY a.created_at;"
            )
            assets_to_backfill = cur.fetchall()

        if not assets_to_backfill:
            logger.info("No assets need keyframe backfill")
            return 0

        logger.info("Backfilling keyframes for %d assets", len(assets_to_backfill))
        count = 0
        for asset_id_raw, file_path in tqdm(assets_to_backfill, desc="Backfilling keyframes"):
            asset_id = uuid.UUID(asset_id_raw) if not isinstance(asset_id_raw, uuid.UUID) else asset_id_raw
            scene_path = Path(file_path)
            if not scene_path.exists():
                logger.warning("Skipping asset %s: file not found at %s", asset_id, file_path)
                continue

            try:
                embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=num_frames)

                # Insert keyframes
                keyframes = [
                    KeyframeRecord(
                        id=None, asset_id=asset_id, frame_index=fi,
                        timestamp_sec=embeddings.keyframe_timestamps[fi],
                        content_embedding=embeddings.keyframe_embeddings[fi],
                        style_embedding=embeddings.keyframe_style_embeddings[fi],
                    )
                    for fi in range(len(embeddings.keyframe_embeddings))
                ]
                self.db.insert_keyframes(keyframes)

                # Update aggregate embeddings on asset
                with self.db._conn() as conn:
                    cur = conn.cursor()
                    cur.execute(
                        "UPDATE assets SET content_embedding = %s, style_embedding = %s "
                        "WHERE id = %s;",
                        (embeddings.content_embedding, embeddings.style_embedding, str(asset_id)),
                    )

                count += 1
            except Exception:
                logger.exception("Failed to backfill asset %s", asset_id)

        logger.info("Backfilled %d/%d assets", count, len(assets_to_backfill))
        return count
```

- [ ] **Step 2: Add CLI subcommand**

In `src/cli.py`, add the subparser inside `build_parser()` (after the last existing subparser):

```python
    # -- backfill-keyframes subcommand -----------------------------------------
    backfill_parser = subparsers.add_parser(
        "backfill-keyframes",
        help="Backfill keyframe embeddings for existing assets.",
    )
    backfill_parser.add_argument(
        "--batch-size", type=int, default=50,
        help="Number of assets per batch (default: %(default)s).",
    )
    backfill_parser.add_argument(
        "--num-frames", type=int, default=5,
        help="Number of keyframes per asset (default: %(default)s).",
    )
    backfill_parser.add_argument("-v", "--verbose", action="store_true")
    backfill_parser.set_defaults(func=cmd_backfill_keyframes)
```

Add the command function:

```python
def cmd_backfill_keyframes(args: argparse.Namespace) -> None:
    """Backfill keyframe embeddings for existing assets."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)
        count = ingestor.backfill_keyframes(
            batch_size=args.batch_size,
            num_frames=args.num_frames,
        )
        print(f"Backfilled keyframes for {count} assets.")
    finally:
        try:
            database.close()
        except Exception:
            pass
```

- [ ] **Step 3: Commit**

```bash
git add src/cli.py src/assets/ingest.py
git commit -m "feat: add backfill-keyframes CLI command for existing assets"
```

---

### Task 8: Update LLM Prompts for Static Frame Descriptions

**Files:**
- Modify: `prompts/brief_processor.md`
- Modify: `prompts/brief_processor_v3.md`

- [ ] **Step 1: Update `prompts/brief_processor.md`**

Replace the `visual_search_queries` instruction (line 39):

Old:
```
- visual_search_queries: 2-3 per segment. These must be CONCRETE visual descriptions suitable for video clip search (e.g. "close-up of hands scrolling through outfit options on phone", "woman smiling while checking herself in mirror wearing new outfit"). NOT abstract concepts.
```

New:
```
- visual_search_queries: 2-3 per segment. Each query describes what a SINGLE VIDEO FRAME would look like — a frozen moment, not an action sequence. Use present-tense static descriptions: "woman holding phone, looking at screen" instead of "woman picks up phone and starts scrolling". Focus on visible objects, poses, and compositions rather than actions or transitions. Examples: "close-up of hands holding smartphone with outfit grid on screen", "woman in mirror, smiling, wearing casual outfit", "app store download button on phone screen". NOT abstract concepts or temporal sequences.
```

- [ ] **Step 2: Update `prompts/brief_processor_v3.md`**

Apply the same replacement to the v3 prompt file. Find and replace the identical `visual_search_queries` instruction.

- [ ] **Step 3: Commit**

```bash
git add prompts/brief_processor.md prompts/brief_processor_v3.md
git commit -m "docs: update visual_search_queries prompt for static frame descriptions"
```

---

### Task 9: Documentation — ADR-009 and ARCHITECTURE.md Updates

**Files:**
- Create: `docs/adr/009-multi-vector-keyframe-embeddings.md`
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Create ADR-009**

Create `docs/adr/009-multi-vector-keyframe-embeddings.md`:

```markdown
# ADR-009: Multi-Vector Keyframe Embeddings

**Status:** Accepted  
**Date:** 2026-04-06

## Context

Each video asset was represented by a single "medoid" content embedding — the keyframe closest to the mean of 3 sampled frames. This discarded 2/3 of visual content, causing asset selection to return mediocre matches. Style embeddings averaged 5 frames into one vector, losing intra-clip variation. The ingest pipeline extracted frames 3 separate times (11 ffmpeg calls per scene).

## Decision

1. Store per-keyframe embeddings (both content and style) in a new `asset_keyframes` table with 5 frames per asset.
2. Replace medoid with L2-normalized mean as the aggregate embedding on `assets` (used for fast pgvector pre-filtering).
3. Re-rank search results using max-keyframe similarity for precision.
4. Extract frames once during ingest and reuse across content embedding, style embedding, and auto-tagging.
5. Update LLM prompts to generate static frame descriptions instead of temporal narratives.

## Consequences

- Search relevance improves: a clip matching on any single frame now ranks correctly.
- Storage increases ~5x for embeddings (5 keyframe rows per asset row).
- Ingest speed improves: 5 ffmpeg calls per scene instead of 11.
- Backward compatible: assets without keyframes fall back to aggregate scoring.
- Requires backfill of existing assets via `backfill-keyframes` CLI command.
```

- [ ] **Step 2: Update ARCHITECTURE.md**

Update the EmbeddingService section to document:
- `embed_asset_full()` as the primary embedding method
- Per-keyframe storage in `asset_keyframes` table
- Mean aggregates replacing medoid
- Single-pass frame extraction

Update the AssetDatabase section to document:
- `asset_keyframes` table and its relationship to `assets`
- `get_keyframes_for_assets()` for batch keyframe retrieval
- Keyframe-enhanced re-ranking in `search_two_stage()`

Update the AssetSelector section to document:
- Keyframe-based `_score_candidate()` with aggregate fallback
- Batch keyframe fetching in `_select_for_segment()`

- [ ] **Step 3: Commit**

```bash
git add docs/adr/009-multi-vector-keyframe-embeddings.md docs/ARCHITECTURE.md
git commit -m "docs: add ADR-009 and update ARCHITECTURE.md for keyframe embeddings"
```

---

### Task 10: Final Integration Verification

- [ ] **Step 1: Run the full test suite**

Run: `pytest tests/ -v`
Expected: All tests pass. Note any skipped tests (DB/ML dependencies).

- [ ] **Step 2: Verify migration is idempotent**

Run: `python -c "from src.assets.database import AssetDatabase; from src.config import settings; db = AssetDatabase(settings.database_url); db.migrate(); db.migrate(); print('Migration idempotent: OK')"`
Expected: No errors on double migrate.

- [ ] **Step 3: Verify imports are clean**

Run: `python -c "from src.assets.database import KeyframeRecord; from src.assets.embeddings import AssetEmbeddings; from src.pipeline.asset_selector import AssetSelector; print('Imports OK')"`
Expected: No import errors.

- [ ] **Step 4: Commit any final fixes**

```bash
git add -A
git commit -m "chore: final integration fixes for keyframe embeddings"
```
