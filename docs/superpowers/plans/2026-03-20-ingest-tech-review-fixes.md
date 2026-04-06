# Ingest Tech Review Fixes Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix 5 issues found in the ingest module tech review: audio-less video handling, broken dedup, private API coupling, missing precut dedup, and unclosed video handles.

**Architecture:** Each fix is independent. We add two public methods to `AssetDatabase` to eliminate private `_conn()` usage, switch dedup from filename to file hash, handle no-audio videos in ffmpeg re-encode, add dedup to `ingest_precut_clips`, and release PySceneDetect video handles.

**Tech Stack:** Python 3.11+, ffmpeg (subprocess), psycopg2, PySceneDetect

---

## File Structure

| Action | File | Responsibility |
|--------|------|---------------|
| Modify | `src/assets/database.py` | Add `find_source_by_hash()` and `update_scene_count()` public methods |
| Modify | `src/assets/ingest.py` | Fix all 5 tech review issues |
| Modify | `tests/test_ingest.py` | Update tests for new behavior |
| Modify | `tests/test_database.py` | Add tests for new database methods |

---

### Task 1: Add `find_source_by_hash` and `update_scene_count` to AssetDatabase

These two public methods replace the private `_conn()` calls in the ingestor.

**Files:**
- Modify: `src/assets/database.py`
- Modify: `tests/test_database.py`

- [ ] **Step 1: Write failing tests for the new database methods**

Add to `tests/test_database.py`, in the "Source video CRUD" section (after `test_get_source_video_not_found`):

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_database.py::test_find_source_by_hash tests/test_database.py::test_update_scene_count -v`
Expected: FAIL (or SKIP if no DB) — methods don't exist yet.

- [ ] **Step 3: Implement both methods**

Add to `AssetDatabase` class in `src/assets/database.py`, in the "CRUD — source videos" section, after `get_source_video`:

```python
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
                (scene_count, video_id),
            )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_database.py -v`
Expected: 2 non-DB tests pass, DB tests pass if DATABASE_URL set or skip otherwise.

- [ ] **Step 5: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "feat(db): add find_source_by_hash and update_scene_count methods"
```

---

### Task 2: Fix dedup — switch from filename to file hash, use public API

Replaces the broken filename-based dedup with hash-based dedup, and replaces both `db._conn()` calls in `ingest_file` with the new public methods.

**Files:**
- Modify: `src/assets/ingest.py:231-251,327-333`
- Modify: `tests/test_ingest.py`

- [ ] **Step 1: Update the dedup test to use hash-based dedup**

Replace `test_ingest_file_skips_duplicate` in `tests/test_ingest.py` with:

```python
def test_ingest_file_skips_duplicate(tmp_path):
    """ingest_file returns skipped=True if file hash already exists in source_videos."""
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    existing_id = uuid.uuid4()
    existing_source = SourceVideoRecord(
        file_path="/old/path.mp4",
        filename="path.mp4",
    )
    existing_source.id = existing_id

    # find_source_by_hash returns a match → duplicate
    mock_db.find_source_by_hash.return_value = existing_source

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    video_path = tmp_path / "already_ingested.mp4"
    video_path.write_bytes(b"duplicate content")

    result = ingestor.ingest_file(video_path)

    assert result.skipped is True
    assert result.source_video_id == existing_id
    assert result.asset_ids == []
    assert result.scene_count == 0

    # Should NOT have tried to insert anything
    mock_db.insert_source_video.assert_not_called()
    mock_db.insert_asset.assert_not_called()
```

- [ ] **Step 2: Update the ingest_file and multi-scene tests to mock find_source_by_hash**

In `test_ingest_file_single_scene`, replace the line:
```python
    mock_db._conn.return_value.__enter__.return_value.cursor.return_value.fetchone.return_value = None
```
with:
```python
    mock_db.find_source_by_hash.return_value = None
```

Do the same replacement in `test_ingest_file_multi_scene` and `test_reingest_source_cleans_up_old_scenes`.

- [ ] **Step 3: Fix ingest_file — replace _conn() with public API**

In `src/assets/ingest.py`, replace the dedup check block (lines 238-251):

```python
        # Check for duplicate by filename
        with self.db._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT id FROM source_videos WHERE filename = %s;",
                (filename,),
            )
            existing = cur.fetchone()
            if existing:
                logger.info("Skipping already-ingested file: %s", filename)
                return IngestResult(
                    source_video_id=existing[0],
                    skipped=True,
                )
```

with:

```python
        # Check for duplicate by file hash
        existing = self.db.find_source_by_hash(file_hash)
        if existing:
            logger.info("Skipping already-ingested file: %s (hash %s)", filename, file_hash)
            return IngestResult(
                source_video_id=existing.id,
                skipped=True,
            )
```

And replace the scene_count update block (lines 327-333):

```python
        # Step 8: Update scene_count
        with self.db._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE source_videos SET scene_count = %s WHERE id = %s;",
                (len(scenes), source_video_id),
            )
```

with:

```python
        # Step 8: Update scene_count
        self.db.update_scene_count(source_video_id, len(scenes))
```

- [ ] **Step 4: Run all ingest tests**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_ingest.py -v`
Expected: All 13 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/assets/ingest.py tests/test_ingest.py
git commit -m "fix(ingest): switch dedup from filename to file hash, use public DB API"
```

---

### Task 3: Fix `_split_and_reencode` to handle videos without audio

**Files:**
- Modify: `src/assets/ingest.py:113-141`
- Modify: `tests/test_ingest.py`

- [ ] **Step 1: Write a failing test for no-audio video**

Add to `tests/test_ingest.py`:

```python
@requires_ffmpeg
def test_split_and_reencode_no_audio(tmp_path):
    """_split_and_reencode handles videos without an audio stream."""
    from src.assets.ingest import _split_and_reencode

    # Create a video WITHOUT audio
    source = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=red:s=320x240:d=2:r=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-an",  # no audio
            str(source),
        ],
        capture_output=True, text=True, check=True,
    )

    output = tmp_path / "scene_no_audio.mp4"
    _split_and_reencode(source, output, start_sec=0.0, end_sec=1.5)

    assert output.exists()
    assert output.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_ingest.py::test_split_and_reencode_no_audio -v`
Expected: FAIL — ffmpeg errors trying to encode non-existent audio with `-c:a aac`.

- [ ] **Step 3: Fix _split_and_reencode to probe for audio first**

Replace the entire `_split_and_reencode` function in `src/assets/ingest.py`:

```python
def _has_audio_stream(path: Path) -> bool:
    """Check if a video file has an audio stream via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            str(path),
        ],
        capture_output=True, text=True,
    )
    return bool(result.stdout.strip())


def _split_and_reencode(
    input_path: Path,
    output_path: Path,
    start_sec: float,
    end_sec: float,
) -> None:
    """Split a segment from input and re-encode to uniform format.

    Output: 1080x1920 (vertical), 30fps, libx264, aac.
    Videos without audio get a silent audio track injected.
    """
    duration = end_sec - start_sec
    has_audio = _has_audio_stream(input_path)

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(input_path),
    ]

    # Inject silent audio if input has none
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]

    cmd += [
        "-t", f"{duration:.3f}",
        "-vf", "scale=1080:1920:force_original_aspect_ratio=decrease,"
               "pad=1080:1920:(ow-iw)/2:(oh-ih)/2",
        "-r", "30",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]

    if not has_audio:
        cmd += ["-shortest"]

    cmd.append(str(output_path))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg re-encode failed: {result.stderr}")
```

- [ ] **Step 4: Run tests to verify both split tests pass**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_ingest.py::test_split_and_reencode tests/test_ingest.py::test_split_and_reencode_no_audio -v`
Expected: Both PASS.

- [ ] **Step 5: Commit**

```bash
git add src/assets/ingest.py tests/test_ingest.py
git commit -m "fix(ingest): handle videos without audio in _split_and_reencode"
```

---

### Task 4: Add dedup to `ingest_precut_clips`

**Files:**
- Modify: `src/assets/ingest.py:387-469`
- Modify: `tests/test_ingest.py`

- [ ] **Step 1: Write failing test for precut dedup**

Add to `tests/test_ingest.py`:

```python
def test_ingest_precut_clips_skips_duplicates(tmp_path):
    """ingest_precut_clips skips clips that are already ingested (by hash)."""
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    source_id = uuid.uuid4()
    asset_id = uuid.uuid4()
    mock_db.insert_source_video.return_value = source_id
    mock_db.insert_asset.return_value = asset_id

    content_emb = np.random.randn(1152).astype(np.float32)
    content_emb /= np.linalg.norm(content_emb)
    style_emb = np.random.randn(149).astype(np.float32)
    style_emb /= np.linalg.norm(style_emb)
    mock_embed.embed_video_representative.return_value = content_emb
    mock_embed.compute_style_vector.return_value = style_emb

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    clips_dir = tmp_path / "precut"
    clips_dir.mkdir()
    (clips_dir / "new_clip.mp4").write_bytes(b"new content")
    (clips_dir / "old_clip.mp4").write_bytes(b"already ingested")

    # First clip: not found → ingest. Second clip: found → skip.
    existing_source = SourceVideoRecord(file_path="/old.mp4", filename="old.mp4")
    existing_source.id = uuid.uuid4()
    mock_db.find_source_by_hash.side_effect = [None, existing_source]

    with (
        patch("src.assets.ingest._ffprobe_metadata") as mock_probe,
        patch("src.assets.ingest._split_and_reencode"),
        patch.object(ingestor, "auto_tag", return_value=[]),
    ):
        mock_probe.return_value = {
            "duration_seconds": 3.0,
            "resolution_w": 1080,
            "resolution_h": 1920,
            "fps": 30.0,
            "file_size_bytes": 500000,
        }

        result_ids = ingestor.ingest_precut_clips(clips_dir, tags=["broll"])

    # Only 1 new asset (the other was skipped)
    assert len(result_ids) == 1
    assert mock_db.insert_source_video.call_count == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_ingest.py::test_ingest_precut_clips_skips_duplicates -v`
Expected: FAIL — precut currently ingests everything.

- [ ] **Step 3: Add dedup to ingest_precut_clips**

In `src/assets/ingest.py`, in the `ingest_precut_clips` method, add a hash check at the start of the `for clip_path in clip_files:` loop. Replace the loop body starting from `for clip_path in clip_files:` with:

```python
        asset_ids: list[uuid.UUID] = []
        for clip_path in clip_files:
            # Dedup by file hash
            h = hashlib.sha256()
            with open(clip_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            file_hash = h.hexdigest()[:16]

            existing = self.db.find_source_by_hash(file_hash)
            if existing:
                logger.info("Skipping already-ingested clip: %s", clip_path.name)
                continue

            # Copy original
            original_id = uuid.uuid4()
            original_dest = self.originals_dir / f"{original_id}_{clip_path.name}"
            shutil.copy2(clip_path, original_dest)

            # Extract metadata
            meta = _ffprobe_metadata(clip_path)

            # Insert source_video (each clip is its own source)
            source_record = SourceVideoRecord(
                file_path=str(original_dest),
                filename=clip_path.name,
                duration_seconds=meta["duration_seconds"],
                resolution_w=meta["resolution_w"],
                resolution_h=meta["resolution_h"],
                fps=meta["fps"],
                file_size_bytes=meta["file_size_bytes"],
                scene_count=1,
                metadata={"original_path": str(clip_path), "precut": True, "file_hash": file_hash},
            )
            source_video_id = self.db.insert_source_video(source_record)

            # Re-encode to uniform format
            scene_filename = f"{source_video_id}_scene_000.mp4"
            scene_path = self.scenes_dir / scene_filename
            _split_and_reencode(clip_path, scene_path, 0.0, meta["duration_seconds"])

            # Get scene metadata
            scene_meta = _ffprobe_metadata(scene_path)

            # Embed
            content_embedding = self.embedding_service.embed_video_representative(scene_path)
            style_embedding = self.embedding_service.compute_style_vector(scene_path)

            # Auto-tag
            auto_tags = self.auto_tag(scene_path)
            all_tags = list(set((tags or []) + auto_tags))

            # Insert asset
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
                content_embedding=content_embedding,
                style_embedding=style_embedding,
                tags=all_tags,
                source=source,
            )
            asset_id = self.db.insert_asset(asset_record)
            asset_ids.append(asset_id)
            logger.info("Ingested precut clip %s → asset %s", clip_path.name, asset_id)

        return asset_ids
```

- [ ] **Step 4: Also update existing precut test to mock find_source_by_hash**

In `test_ingest_precut_clips_skips_scene_detection`, add after the mock_db setup:

```python
    mock_db.find_source_by_hash.return_value = None
```

- [ ] **Step 5: Run all ingest tests**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_ingest.py -v`
Expected: All 15 tests pass (13 original + 1 no-audio + 1 precut dedup).

- [ ] **Step 6: Commit**

```bash
git add src/assets/ingest.py tests/test_ingest.py
git commit -m "fix(ingest): add hash-based dedup to ingest_precut_clips"
```

---

### Task 5: Release PySceneDetect video handle in `_detect_scenes`

**Files:**
- Modify: `src/assets/ingest.py:90-110`

- [ ] **Step 1: Fix _detect_scenes to release video handle**

Replace `_detect_scenes` in `src/assets/ingest.py`:

```python
def _detect_scenes(video_path: Path, threshold: float = 27.0) -> list[tuple[float, float]]:
    """Detect scene boundaries using PySceneDetect ContentDetector.

    Returns list of (start_sec, end_sec) tuples. If no cuts detected,
    returns a single scene spanning the whole video.
    """
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(str(video_path))
    try:
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=threshold))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            duration = video.duration.get_seconds()
            return [(0.0, duration)]

        return [(s[0].get_seconds(), s[1].get_seconds()) for s in scene_list]
    finally:
        if hasattr(video, 'release'):
            video.release()
```

- [ ] **Step 2: Run existing scene detection test to verify no regression**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/test_ingest.py::test_detect_scenes_single_scene -v`
Expected: PASS.

- [ ] **Step 3: Run full test suite**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/ -v`
Expected: All tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/assets/ingest.py
git commit -m "fix(ingest): release PySceneDetect video handle after scene detection"
```

---

### Task 6: Run ruff, full test suite, update ARCHITECTURE.md

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Run ruff**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m ruff check src/assets/ingest.py src/assets/database.py tests/test_ingest.py tests/test_database.py`
Expected: All checks pass.

- [ ] **Step 2: Run full test suite**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && python -m pytest tests/ -v`
Expected: All tests pass.

- [ ] **Step 3: Update ARCHITECTURE.md**

In the `### assets/database` section, add `find_source_by_hash` and `update_scene_count` to the CRUD method list.

In the `### assets/ingest` section, update:
- Change "Deduplicates by filename" to "Deduplicates by file content hash (SHA-256)"
- Add note: "Videos without audio get a silent track injected during re-encoding"

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: update ARCHITECTURE.md with tech review fixes"
```
