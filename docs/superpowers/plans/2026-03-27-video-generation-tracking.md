# Video Generation Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Track the DNA of every generated video (clips, settings, scores, costs) in a `generated_videos` table for future correlation with ad performance stats.

**Architecture:** New `generated_videos` table with stable columns for filtering + JSONB for flexible data. `PipelineRunner.build_tracking_record()` assembles the record from existing pipeline result objects. UI inserts on render (draft), updates on approve/reject.

**Tech Stack:** PostgreSQL (JSONB, UUID[], CHECK constraints), existing pipeline dataclasses

**Spec:** `docs/superpowers/specs/2026-03-27-video-generation-tracking-design.md`

---

## File Structure

| Action | Path | Responsibility |
|--------|------|----------------|
| Modify | `src/assets/database.py` | GeneratedVideoRecord dataclass, CREATE TABLE, CRUD methods |
| Modify | `src/ui/pipeline_runner.py` | build_tracking_record() method |
| Modify | `src/ui/views/generate.py` | Insert on render, update on approve/reject |
| Modify | `src/ui/state.py` | Add generated_video_id to session state |
| Modify | `src/cli.py` | `assets generations` listing command |
| Modify | `tests/test_database.py` | DB CRUD tests for generated_videos |
| Modify | `tests/test_pipeline_runner.py` | build_tracking_record tests |
| Modify | `tests/test_ui_state.py` | generated_video_id in state defaults/reset |

---

### Task 1: Database Schema and CRUD

**Files:**
- Modify: `src/assets/database.py`
- Modify: `tests/test_database.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_database.py`:

```python
from src.assets.database import GeneratedVideoRecord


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_database.py::TestGeneratedVideoDataclass tests/test_database.py::TestGeneratedVideoCRUD -v`
Expected: FAIL (GeneratedVideoRecord not importable)

- [ ] **Step 3: Add GeneratedVideoRecord dataclass**

In `src/assets/database.py`, add after `AssetRecord` dataclass (after the `source_video: SourceVideoRecord | None = None` line):

```python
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
```

- [ ] **Step 4: Add CREATE TABLE to migrate()**

In `migrate()`, add after the Drive columns migration block (before `logger.info("Database migration complete")`):

```python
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
                CREATE INDEX IF NOT EXISTS idx_gv_status
                ON generated_videos (status);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_gv_platform
                ON generated_videos (platform);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_gv_created
                ON generated_videos (created_at DESC);
            """)
```

- [ ] **Step 5: Add _GENERATED_VIDEO_COLS and row mapper**

Add to `AssetDatabase` class:

```python
    _GENERATED_VIDEO_COLS = (
        "id, created_at, status, updated_at, output_path, external_id, "
        "platform, actual_duration, style_coherence, total_cost, hook_asset_ids, "
        "settings, segments, costs, metadata"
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
```

- [ ] **Step 6: Add CRUD methods**

Add to `AssetDatabase` class (after the vector search methods, at the end):

```python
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
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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

    def update_generated_video_status(self, video_id: uuid.UUID, status: str) -> None:
        """Update the status of a generated video. Also sets updated_at."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE generated_videos SET status = %s, updated_at = NOW() WHERE id = %s;",
                (status, str(video_id)),
            )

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
```

- [ ] **Step 7: Update db fixture cleanup**

In `tests/test_database.py`, update the `db` fixture to also clean up `generated_videos`:

```python
    with database._conn() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM assets;")
        cur.execute("DELETE FROM source_videos;")
        cur.execute("DELETE FROM generated_videos;")
```

- [ ] **Step 8: Run tests**

Run: `DATABASE_URL=postgresql://localhost:5432/creative_pipeline poetry run pytest tests/test_database.py::TestGeneratedVideoDataclass tests/test_database.py::TestGeneratedVideoCRUD -v`
Expected: all tests PASS

- [ ] **Step 9: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "feat(db): add generated_videos table with CRUD for video tracking"
```

---

### Task 2: Session State — generated_video_id

**Files:**
- Modify: `src/ui/state.py`
- Modify: `tests/test_ui_state.py`

- [ ] **Step 1: Write failing test**

Add to `tests/test_ui_state.py`:

```python
    def test_generated_video_id_default(self):
        state = {}
        init_state(state)
        assert state["generated_video_id"] is None

    def test_reset_clears_generated_video_id(self):
        state = {}
        init_state(state)
        state["generated_video_id"] = "some-uuid"
        reset_to_step(state, 1)
        assert state["generated_video_id"] is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_ui_state.py -v -k "generated"`
Expected: FAIL

- [ ] **Step 3: Implement**

In `src/ui/state.py`, add `"generated_video_id": None` to `_DEFAULTS` dict.

Add `"generated_video_id"` to the `_CLEAR_FROM_STEP` lists for steps 1, 2, and 3 (it should be cleared on any re-render/reset).

- [ ] **Step 4: Run tests**

Run: `poetry run pytest tests/test_ui_state.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/ui/state.py tests/test_ui_state.py
git commit -m "feat(ui): add generated_video_id to session state defaults and reset"
```

---

### Task 3: PipelineRunner — build_tracking_record

**Files:**
- Modify: `src/ui/pipeline_runner.py`
- Modify: `tests/test_pipeline_runner.py`

- [ ] **Step 1: Write failing tests**

Add `import uuid` to the imports at the top of `tests/test_pipeline_runner.py` (the existing file does NOT import uuid). Then add:

```python
class TestBuildTrackingRecord:
    """Tests for PipelineRunner.build_tracking_record()."""

    def _make_brief(self):
        from src.ui.pipeline_runner import CreativeBrief
        return CreativeBrief(
            hook_text="Stop scrolling!",
            body_text="Our app saves time",
            cta_text="Download now",
            platform="meta",
            duration_target=30,
            style_consistency=0.4,
            style_anchor_mode="first_clip",
            caption_style="bold_white",
            voice_id="test_voice",
            transition="dissolve",
            transition_duration=0.5,
            tags=["fitness", "urban"],
        )

    def _make_selection(self):
        from src.ui.pipeline_runner import SelectionResult
        from src.pipeline.asset_selector import SegmentAssets
        from src.pipeline.brief_processor import ScriptSegment

        hook_asset = MagicMock()
        hook_asset.id = uuid.uuid4()
        hook_asset.source_video_id = uuid.uuid4()
        hook_asset.scene_index = 0
        hook_asset.duration_seconds = 5.0
        hook_asset.tags = ["fitness"]
        hook_asset.drive_file_id = None
        hook_asset.source_video = None

        body_asset = MagicMock()
        body_asset.id = uuid.uuid4()
        body_asset.source_video_id = uuid.uuid4()
        body_asset.scene_index = 1
        body_asset.duration_seconds = 15.0
        body_asset.tags = ["urban"]
        body_asset.drive_file_id = None
        body_asset.source_video = None

        hook_seg = SegmentAssets(
            segment=ScriptSegment(
                segment_text="Stop scrolling!", segment_type="hook",
                target_duration=5.0,
                visual_search_queries=["energetic opener", "bright"],
                visual_style_hint="fast cuts",
            ),
            assets=[hook_asset],
            total_duration=5.0,
            needs_trimming=False,
            avg_content_score=0.8,
            avg_style_score=0.7,
            per_asset_content_scores=[0.8],
            per_asset_style_scores=[0.7],
        )
        body_seg = SegmentAssets(
            segment=ScriptSegment(
                segment_text="Our app saves time", segment_type="body",
                target_duration=20.0,
                visual_search_queries=["productivity app"],
                visual_style_hint="clean",
            ),
            assets=[body_asset],
            total_duration=15.0,
            needs_trimming=False,
            avg_content_score=0.6,
            avg_style_score=0.5,
            per_asset_content_scores=[0.6],
            per_asset_style_scores=[0.5],
        )

        return SelectionResult(
            segment_assets=[hook_seg, body_seg],
            style_anchor_asset_id=hook_asset.id,
            style_coherence_score=0.75,
            anchor_mode="first_clip",
        )

    def _make_render_result(self):
        from src.ui.pipeline_runner import RenderResult
        return RenderResult(
            output_path=Path("output/ad_test.mp4"),
            duration=29.5,
            voiceover_cost=0.015,
            render_time_seconds=8.1,
        )

    def test_build_tracking_record_fields(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        assert record.platform == "meta"
        assert record.status == "draft"
        assert record.output_path == "output/ad_test.mp4"
        assert record.actual_duration == 29.5
        assert record.style_coherence == 0.75
        assert record.total_cost == 0.015  # voiceover only (brief cost not on RenderResult)
        assert record.settings["caption_style"] == "bold_white"
        assert record.settings["duration_target"] == 30
        assert record.settings["tags"] == ["fitness", "urban"]

    def test_hook_asset_ids_extracted(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        # Hook segment has 1 asset
        assert len(record.hook_asset_ids) == 1
        hook_seg = [s for s in record.segments if s["type"] == "hook"][0]
        assert hook_seg["asset_count"] == 1
        assert len(hook_seg["assets"]) == 1

    def test_segments_structure(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        assert len(record.segments) == 2
        hook = record.segments[0]
        assert hook["type"] == "hook"
        assert hook["search_queries"] == ["energetic opener", "bright"]
        assert hook["style_hint"] == "fast cuts"
        assert hook["avg_content_score"] == 0.8
        body = record.segments[1]
        assert body["type"] == "body"

    def test_costs_structure(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        assert record.costs["voiceover"] == 0.015
        assert record.costs["render_time_seconds"] == 8.1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_pipeline_runner.py::TestBuildTrackingRecord -v`
Expected: FAIL

- [ ] **Step 3: Implement build_tracking_record**

In `src/ui/pipeline_runner.py`, add the import for `GeneratedVideoRecord` at the top (line 17):

```python
from src.assets.database import AssetDatabase, AssetRecord, GeneratedVideoRecord, SourceVideoRecord
```

Add `GeneratedVideoRecord` to `__all__`.

Add the method to `PipelineRunner` class (after `prepare_and_render`):

```python
    def build_tracking_record(
        self,
        brief: CreativeBrief,
        selection: SelectionResult,
        render_result: RenderResult,
    ) -> GeneratedVideoRecord:
        """Assemble a GeneratedVideoRecord from pipeline results.

        Extracts structural/compositional data — no text bodies.
        """
        # Build settings snapshot from brief
        settings = {
            "caption_style": brief.caption_style,
            "voice_id": brief.voice_id,
            "duration_target": brief.duration_target,
            "style_consistency": brief.style_consistency,
            "anchor_mode": brief.style_anchor_mode,
            "transition": brief.transition,
            "transition_duration": brief.transition_duration,
            "tags": brief.tags,
        }

        # Build per-segment breakdown
        segments = []
        hook_asset_ids: list[UUID] = []
        for sa in selection.segment_assets:
            seg_type = sa.segment.segment_type
            if isinstance(seg_type, str):
                seg_type_str = seg_type
            else:
                seg_type_str = seg_type.value if hasattr(seg_type, "value") else str(seg_type)

            asset_details = []
            for i, asset in enumerate(sa.assets):
                content_score = (
                    sa.per_asset_content_scores[i]
                    if i < len(sa.per_asset_content_scores)
                    else 0.0
                )
                style_score = (
                    sa.per_asset_style_scores[i]
                    if i < len(sa.per_asset_style_scores)
                    else 0.0
                )
                asset_details.append({
                    "asset_id": str(asset.id),
                    "source_video_id": str(asset.source_video_id) if asset.source_video_id else None,
                    "scene_index": asset.scene_index,
                    "content_score": round(content_score, 4),
                    "style_score": round(style_score, 4),
                    "duration": asset.duration_seconds,
                    "tags": asset.tags or [],
                    "drive_file_id": getattr(asset, "drive_file_id", None),
                })

                # Collect hook asset IDs
                if seg_type_str == "hook" and asset.id:
                    hook_asset_ids.append(asset.id)

            segments.append({
                "type": seg_type_str,
                "search_queries": sa.segment.visual_search_queries,
                "style_hint": sa.segment.visual_style_hint,
                "target_duration": sa.segment.target_duration,
                "actual_duration": sa.total_duration,
                "asset_count": len(sa.assets),
                "avg_content_score": round(sa.avg_content_score, 4),
                "avg_style_score": round(sa.avg_style_score, 4),
                "needs_trimming": sa.needs_trimming,
                "assets": asset_details,
            })

        # Build costs
        # Note: brief_processing cost is on ProcessedBrief, not RenderResult.
        # We only capture voiceover cost here. brief_processing can be added
        # later by passing ProcessedBrief to this method if needed.
        costs = {
            "voiceover": render_result.voiceover_cost,
            "render_time_seconds": render_result.render_time_seconds,
        }

        return GeneratedVideoRecord(
            platform=brief.platform,
            output_path=str(render_result.output_path),
            actual_duration=render_result.duration,
            style_coherence=selection.style_coherence_score,
            total_cost=render_result.voiceover_cost,
            hook_asset_ids=hook_asset_ids,
            settings=settings,
            segments=segments,
            costs=costs,
        )
```

- [ ] **Step 4: Run tests**

Run: `poetry run pytest tests/test_pipeline_runner.py::TestBuildTrackingRecord -v`
Expected: all PASS

Run: `poetry run pytest tests/test_pipeline_runner.py -v`
Expected: all existing tests still PASS

- [ ] **Step 5: Commit**

```bash
git add src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat(ui): add build_tracking_record to PipelineRunner"
```

---

### Task 4: UI Integration — Insert on Render, Update on Approve/Reject

**Files:**
- Modify: `src/ui/views/generate.py`

- [ ] **Step 1: Insert tracking record after render**

In `src/ui/views/generate.py`, in the render block (around line 505-511), after `st.session_state["render_result"] = result`, add:

```python
                # Track the generated video
                try:
                    brief = st.session_state["creative_brief"]
                    selection = st.session_state["selection_result"]
                    tracking = runner.build_tracking_record(brief, selection, result)
                    gv_id = runner.database.insert_generated_video(tracking)
                    st.session_state["generated_video_id"] = gv_id
                    logger.info("Tracked generated video: %s", gv_id)
                except Exception:
                    logger.exception("Failed to track generated video")
```

Note: This is wrapped in try/except so tracking failures don't break the render flow.

- [ ] **Step 2: Update status on Approve**

In `_render_step4()`, in the Approve button handler (around line 565-568), after the existing approve logic, add:

```python
            gv_id = st.session_state.get("generated_video_id")
            if gv_id:
                try:
                    runner.database.update_generated_video_status(gv_id, "approved")
                except Exception:
                    logger.exception("Failed to update tracking status")
```

- [ ] **Step 3: Update status on Reject**

In the Reject button handler (around line 570-577), before or after the existing reject logic, add:

```python
            gv_id = st.session_state.get("generated_video_id")
            if gv_id:
                try:
                    runner.database.update_generated_video_status(gv_id, "rejected")
                except Exception:
                    logger.exception("Failed to update tracking status")
```

- [ ] **Step 4: Verify manually**

Run: `make ui`
- Generate an ad → check logs for "Tracked generated video: {uuid}"
- Approve → check DB: `SELECT status FROM generated_videos ORDER BY created_at DESC LIMIT 1;`
- Reject → check DB shows "rejected"

- [ ] **Step 5: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat(ui): track generated videos on render, approve, reject"
```

---

### Task 5: CLI — List Generations Command

**Files:**
- Modify: `src/cli.py`

- [ ] **Step 1: Add `generations` subcommand to assets parser**

In `src/cli.py`, after the `assets_sub.add_parser("stats", ...)` line (around line 250), add:

```python
    # assets generations
    gen_parser = assets_sub.add_parser("generations", help="List tracked video generations.")
    gen_parser.add_argument("--status", default=None, help="Filter by status (draft/approved/rejected).")
    gen_parser.add_argument("--platform", default=None, help="Filter by platform.")
    gen_parser.add_argument("--limit", type=int, default=20, help="Max results (default: %(default)s).")
```

- [ ] **Step 2: Add handler**

Add before `main()`:

```python
def cmd_assets_generations(args: argparse.Namespace) -> None:
    """List tracked video generations."""
    from src.assets.database import AssetDatabase
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        videos = database.list_generated_videos(
            status=args.status, platform=args.platform, limit=args.limit,
        )
        if not videos:
            print("No generations found.")
            return

        print(f"{'ID':<36}  {'Status':<10}  {'Platform':<10}  {'Duration':>8}  "
              f"{'Coherence':>9}  {'Cost':>6}  {'Created'}")
        print("-" * 110)
        for v in videos:
            dur = f"{v.actual_duration:.1f}s" if v.actual_duration else "—"
            coh = f"{v.style_coherence:.2f}" if v.style_coherence else "—"
            cost = f"${v.total_cost:.3f}" if v.total_cost else "—"
            created = v.created_at.strftime("%Y-%m-%d %H:%M") if v.created_at else "—"
            print(f"{v.id}  {v.status:<10}  {v.platform:<10}  {dur:>8}  "
                  f"{coh:>9}  {cost:>6}  {created}")

        print(f"\nTotal: {len(videos)} generation(s)")
    finally:
        try:
            database.close()
        except Exception:
            pass
```

- [ ] **Step 3: Add dispatch in main()**

In the `main()` function, in the `elif args.command == "assets"` block, add:

```python
        elif args.assets_command == "generations":
            cmd_assets_generations(args)
```

- [ ] **Step 4: Verify**

Run: `poetry run python -m src assets generations --help`
Expected: shows --status, --platform, --limit flags

- [ ] **Step 5: Commit**

```bash
git add src/cli.py
git commit -m "feat(cli): add 'assets generations' command for listing tracked videos"
```

---

### Task 6: Documentation

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Add generated_videos to database section**

In the `assets/database` section of ARCHITECTURE.md, add a note about the new table.

- [ ] **Step 2: Add to Key Files if needed**

No new files created — just modifications.

- [ ] **Step 3: Add test coverage entry**

Add a note about generated_videos tests to the test coverage section.

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: add generated_videos tracking to ARCHITECTURE.md"
```

---

### Task 7: Full Test Suite Verification

- [ ] **Step 1: Run full test suite**

Run: `poetry run pytest -v`
Expected: all tests pass, no regressions

- [ ] **Step 2: Run linter**

Run: `poetry run ruff check src tests`
Expected: no new errors in modified files

- [ ] **Step 3: Fix any issues and commit**
