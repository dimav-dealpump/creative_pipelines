# Dense-Caption Hybrid Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a per-asset LLM-generated caption + text-embedding column to the DB, fuse SigLIP visual and caption-text candidates via Reciprocal Rank Fusion (RRF) at `AssetSelector._fetch_candidates`, and backfill existing assets via a new idempotent CLI.

**Architecture:** Strictly additive DB change (two nullable columns, new IVFFlat index). At ingest, Gemini 2.5 Flash generates a 1–2 sentence caption from 3 keyframes; SigLIP 2's shared text tower embeds it into the same 1152d space. At retrieval, the same text-query embedding is cosine-searched against both columns, and RRF (k=60) fuses the two ranked lists before downstream scoring/judging. Kill-switch in settings (`enable_caption_retrieval`). Visual-only fallback when caption search fails or returns empty. Zero regressions on pre-backfill state.

**Tech Stack:** Python 3.14 · PostgreSQL + pgvector · Gemini 2.5 Flash (via existing `gemini_retry.call_with_retry`) · SigLIP 2 (existing `EmbeddingService.embed_text`) · pytest on host venv · tqdm.

**Spec:** [`docs/superpowers/specs/2026-04-17-dense-caption-hybrid-retrieval-design.md`](../specs/2026-04-17-dense-caption-hybrid-retrieval-design.md)

**Invariants (pin every commit):**
1. DB changes strictly additive — no drops, no renames, no overwrites. Backfill UPDATEs only rows where `caption_text IS NULL`.
2. Visual-only fallback always available.
3. Zero-regression floor when all captions are NULL (caption search returns [], RRF = visual ranking).
4. `enable_caption_retrieval=False` short-circuits to visual-only, no redeploy needed.

**Baseline before start:** `PYTHONPATH=. .venv/bin/python -m pytest tests/ -q` → 777 passing, 48 skipped on `main` at commit `e28d857`.

---

## File Structure

**Create:**
- `src/pipeline/hybrid_retrieval.py` — pure RRF helper
- `src/assets/captioner.py` — `AssetCaptioner` class (Gemini 2.5 Flash)
- `prompts/asset_captioner.md` — caption prompt text
- `docs/adr/012-caption-hybrid-retrieval.md` — architecture decision record
- `tests/test_hybrid_retrieval.py`
- `tests/test_asset_captioner.py`
- `tests/test_ingest_backfill_captions.py`

**Modify:**
- `src/config.py` — two new `Settings` fields
- `src/assets/database.py` — `AssetRecord` + `_ASSET_COLS` + `_row_to_asset` + `insert_asset` + migration + `search_by_caption_text` + `search_by_caption_text_with_scores` + `find_assets_without_captions`
- `src/assets/ingest.py` — caption splice in `ingest_file` / `ingest_from_drive` / `ingest_precut_clips`; new `backfill_captions` method
- `src/pipeline/asset_selector.py` — `_fetch_candidates` wraps existing visual call with RRF of a new caption call
- `src/cli.py` — new `assets backfill-captions` subcommand
- `docs/ARCHITECTURE.md` — append caption feature to the asset-flow sections
- `tests/test_database.py` — caption column migration + search tests
- `tests/test_asset_selector.py` — RRF integration tests
- `tests/pipeline/test_asset_selector_per_shot.py` — aligned-tier integration tests

---

## Task 1: RRF helper module + unit tests

**Why first:** Pure function with zero dependencies. Easiest to land, unlocks Tasks 8 and 10. TDD is cleanest on pure functions.

**Files:**
- Create: `src/pipeline/hybrid_retrieval.py`
- Test: `tests/test_hybrid_retrieval.py`

- [ ] **Step 1.1: Write the failing test file**

Create `tests/test_hybrid_retrieval.py`:

```python
"""Unit tests for reciprocal rank fusion helper."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _FakeAsset:
    id: uuid.UUID
    file_path: str = ""
    filename: str = ""
    tags: list[str] = field(default_factory=list)


def _make(n: int) -> list[_FakeAsset]:
    return [_FakeAsset(id=uuid.uuid4()) for _ in range(n)]


def test_rrf_empty_both_returns_empty():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    assert reciprocal_rank_fusion([], [], k=60) == []


def test_rrf_empty_caption_list_reduces_to_visual_ranking():
    # Invariant #3: caption NULL across library → behavior is visual-only.
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    visual = _make(3)
    fused = reciprocal_rank_fusion(visual, [], k=60)
    assert fused == visual


def test_rrf_empty_visual_list_returns_caption_ranking():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    caption = _make(3)
    fused = reciprocal_rank_fusion([], caption, k=60)
    assert fused == caption


def test_rrf_union_includes_assets_from_both_lists():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    a, b, c, d = _make(4)
    fused = reciprocal_rank_fusion([a, b], [c, d], k=60)
    fused_ids = {x.id for x in fused}
    assert fused_ids == {a.id, b.id, c.id, d.id}
    assert len(fused) == 4


def test_rrf_overlap_boosts_shared_asset_above_either_alone():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    shared, only_visual, only_caption = _make(3)
    # shared is rank 2 in each list; only_visual rank 1 visual; only_caption rank 1 caption.
    # shared's score = 1/62 + 1/62 ≈ 0.03226
    # only_visual's score = 1/61 ≈ 0.01639
    # only_caption's score = 1/61 ≈ 0.01639
    # → shared wins.
    visual = [only_visual, shared]
    caption = [only_caption, shared]
    fused = reciprocal_rank_fusion(visual, caption, k=60)
    assert fused[0].id == shared.id


def test_rrf_preserves_single_list_order_on_identical_scores():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    a, b, c = _make(3)
    # All three only in visual → ranks 1/61, 1/62, 1/63 → stable desc order.
    fused = reciprocal_rank_fusion([a, b, c], [], k=60)
    assert [x.id for x in fused] == [a.id, b.id, c.id]


def test_rrf_k_larger_compresses_rank_differences():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    a, b = _make(2)
    # With k=0 the score differences are large; with k=1_000_000 they collapse.
    fused_small = reciprocal_rank_fusion([a, b], [], k=0)
    fused_large = reciprocal_rank_fusion([a, b], [], k=1_000_000)
    # Order preserved either way, but we're just asserting both compute.
    assert [x.id for x in fused_small] == [a.id, b.id]
    assert [x.id for x in fused_large] == [a.id, b.id]


def test_rrf_returns_new_list_not_input():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    visual = _make(2)
    fused = reciprocal_rank_fusion(visual, [], k=60)
    assert fused is not visual
```

- [ ] **Step 1.2: Run tests and verify they fail with ModuleNotFoundError**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_hybrid_retrieval.py -v
```
Expected: all 8 tests FAIL with `ModuleNotFoundError: No module named 'src.pipeline.hybrid_retrieval'`.

- [ ] **Step 1.3: Write the implementation**

Create `src/pipeline/hybrid_retrieval.py`:

```python
"""Reciprocal Rank Fusion of two ranked candidate lists.

Used by AssetSelector._fetch_candidates to merge SigLIP visual search
results with caption-text search results before downstream scoring.
"""
from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def reciprocal_rank_fusion(
    visual_results: list[T],
    caption_results: list[T],
    k: int = 60,
) -> list[T]:
    """Fuse two ranked lists via Reciprocal Rank Fusion.

    For each asset appearing in either list at 1-indexed rank ``r``, its
    contribution from that list is ``1 / (k + r)``. An asset's total RRF
    score is the sum of its contributions across both lists. Assets in
    only one list still receive that list's contribution; assets in both
    are naturally boosted.

    The returned list is sorted by total RRF score, descending. Ties fall
    back to first-seen order (visual_results first, then caption_results).

    Identity is established via ``.id`` (UUID-like). Both inputs must
    carry this attribute; AssetRecord and the test fake both satisfy it.

    ``k=60`` is the IR-literature default (Cormack et al., 2009).
    """
    # Use a list of (seen_order, id_key) tuples as the tiebreaker so stable
    # sort preserves first-seen order across identical scores.
    scores: dict = {}
    order: dict = {}
    first_seen: dict = {}
    seq = 0
    for rank, asset in enumerate(visual_results, start=1):
        key = asset.id
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        if key not in first_seen:
            first_seen[key] = asset
            order[key] = seq
            seq += 1
    for rank, asset in enumerate(caption_results, start=1):
        key = asset.id
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        if key not in first_seen:
            first_seen[key] = asset
            order[key] = seq
            seq += 1

    # Sort by (-score, first_seen_order) so stable desc by score, stable asc by order.
    sorted_keys = sorted(scores.keys(), key=lambda kk: (-scores[kk], order[kk]))
    return [first_seen[kk] for kk in sorted_keys]
```

- [ ] **Step 1.4: Run tests and verify they pass**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_hybrid_retrieval.py -v
```
Expected: all 8 tests PASS.

- [ ] **Step 1.5: Commit**

```bash
git add src/pipeline/hybrid_retrieval.py tests/test_hybrid_retrieval.py
git commit -m "$(cat <<'EOF'
feat(retrieval): add reciprocal_rank_fusion helper

Pure function for Task 8/10 (AssetSelector integration). Fuses two
ranked candidate lists via standard RRF with k=60 default.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Settings — kill-switch and RRF constant

**Why second:** Tiny, unblocks Task 8. Adds `enable_caption_retrieval` and `caption_retrieval_k` to the Pydantic Settings class.

**Files:**
- Modify: `src/config.py:62-66`
- Test: inline config import smoke test (no new test file — existing Settings usage covers it)

- [ ] **Step 2.1: Read the current Settings tail**

Confirm `src/config.py` lines 62-66 currently end with:

```python
    rewrite_soft_threshold: float | None = None  # None = disabled; soft-failure rewrite gate
    # Character consistency: when True, ingest runs InsightFace face detection
    # per scene and populates characters/asset_characters/character_face_samples.
    # First run downloads ~280MB of ONNX models to ~/.insightface/models/.
    face_detection_enabled: bool = True
```

- [ ] **Step 2.2: Insert the two new fields before `face_detection_enabled`**

Use Edit on `src/config.py`:

Old:
```python
    rewrite_soft_threshold: float | None = None  # None = disabled; soft-failure rewrite gate
    # Character consistency: when True, ingest runs InsightFace face detection
```

New:
```python
    rewrite_soft_threshold: float | None = None  # None = disabled; soft-failure rewrite gate
    # Dense-caption hybrid retrieval (see docs/adr/012-caption-hybrid-retrieval.md)
    enable_caption_retrieval: bool = True  # kill-switch; False → visual-only fallback
    caption_retrieval_k: int = 60  # RRF constant (Cormack et al. 2009 default)
    asset_captioner_model: str = "gemini-2.5-flash"  # model name for AssetCaptioner
    # Character consistency: when True, ingest runs InsightFace face detection
```

- [ ] **Step 2.3: Smoke-test the settings load**

Run:
```bash
PYTHONPATH=. .venv/bin/python -c "from src.config import settings; print(settings.enable_caption_retrieval, settings.caption_retrieval_k, settings.asset_captioner_model)"
```
Expected output: `True 60 gemini-2.5-flash`

- [ ] **Step 2.4: Run the full test suite to confirm no Settings regression**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```
Expected: 777 passing, 48 skipped, 0 failures (baseline unchanged).

- [ ] **Step 2.5: Commit**

```bash
git add src/config.py
git commit -m "$(cat <<'EOF'
feat(config): add enable_caption_retrieval, caption_retrieval_k, asset_captioner_model

Kill-switch and tuning knobs for the hybrid caption retrieval feature.
All three default to production-safe values.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: DB migration — add caption_text and caption_embedding columns

**Why next:** No code path depends on the columns yet; migration is strictly additive and idempotent. Safe to merge standalone.

**Files:**
- Modify: `src/assets/database.py::AssetDatabase.migrate()` (around line 366, after the `asset_keyframes` block and before the Drive columns block at line 401)
- Test: `tests/test_database.py` (extend)

- [ ] **Step 3.1: Write the failing test**

Add to `tests/test_database.py` (at the end of the file, adapting to the file's existing fixture conventions — assume a `db` fixture that yields a fresh AssetDatabase on a migrated test Postgres):

```python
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


def test_migrate_preserves_existing_caption_rows(db):
    """Invariant #1: migrate() never overwrites non-NULL captions."""
    # Seed one asset with a caption.
    import uuid as _uuid
    from src.assets.database import AssetRecord
    import numpy as np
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
```

- [ ] **Step 3.2: Run the tests and verify they fail**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_database.py::test_migrate_adds_caption_columns_idempotent tests/test_database.py::test_migrate_preserves_existing_caption_rows -v
```
Expected: FAIL — first test says columns don't exist; second fails at `AssetRecord(caption_text=...)` with `TypeError` (field not yet added).

Note: the second test depends on Task 4 (AssetRecord field addition + insert_asset SQL). Leave it failing for now; it passes after Task 4.

- [ ] **Step 3.3: Add the additive migration block**

In `src/assets/database.py`, locate the existing Drive-columns additive block that starts at line 401 with `# Additive migration: add Drive columns if they don't exist`. Insert the caption-columns block **immediately before** that comment. Use Edit:

Old:
```python
            # Additive migration: add Drive columns if they don't exist
            _drive_columns = [
```

New:
```python
            # Additive migration: caption columns (docs/adr/012-caption-hybrid-retrieval.md)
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
```

(The 200-row threshold matches the existing `content_embedding` index policy at line 352.)

- [ ] **Step 3.4: Run first migration test — passes. Second still fails pending Task 4.**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_database.py::test_migrate_adds_caption_columns_idempotent -v
```
Expected: PASS.

Do **not** commit yet — Task 4 is tightly coupled (AssetRecord / row slicing change landing mid-chain would break other tests). Combine Task 3 + Task 4 into one commit at the end of Task 4.

---

## Task 4: AssetRecord fields + _ASSET_COLS + _row_to_asset + insert_asset + row-slice updates

**Why bundled with Task 3:** Adding columns without updating the ORM read/write path would leave insert_asset unable to write the new columns and existing `row[:19]` slices misaligned if anyone queried via the new cols. All wire-up changes ship together.

**Files:**
- Modify: `src/assets/database.py`:
  - `AssetRecord` dataclass (lines 80-105)
  - `_ASSET_COLS` class constant (line 241)
  - `_row_to_asset` (lines 568-592)
  - `insert_asset` (lines 720-754)
  - `search_by_content_with_scores` row slicing (lines 1101-1102)
  - `search_by_caption_text_with_scores` — added in Task 5, but `row[:19]` in the character-filter variant at line 1538 needs updating now
- Test: `tests/test_database.py` (extend)

- [ ] **Step 4.1: Write the failing test**

Add to `tests/test_database.py`:

```python
def test_insert_asset_stores_nullable_caption_fields(db):
    import numpy as np
    from src.assets.database import AssetRecord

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
```

Also ensure `uuid` is imported at the top of the test file (likely already is).

- [ ] **Step 4.2: Run the tests — expect failures**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_database.py::test_insert_asset_stores_nullable_caption_fields tests/test_database.py::test_migrate_preserves_existing_caption_rows -v
```
Expected: FAIL — `AssetRecord` has no `caption_text` field.

- [ ] **Step 4.3: Extend AssetRecord dataclass**

Use Edit on `src/assets/database.py`:

Old (lines 99-104):
```python
    tags: list[str] = field(default_factory=list)
    source: str | None = None
    created_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Joined data (populated by queries that join source_videos)
    source_video: SourceVideoRecord | None = None
```

New:
```python
    tags: list[str] = field(default_factory=list)
    source: str | None = None
    created_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    caption_text: str | None = None
    caption_embedding: np.ndarray | None = None
    # Joined data (populated by queries that join source_videos)
    source_video: SourceVideoRecord | None = None
```

- [ ] **Step 4.4: Extend _ASSET_COLS**

Old (around line 241):
```python
    _ASSET_COLS = (
        "id, file_path, filename, source_video_id, scene_index, start_sec, end_sec, "
        "duration_seconds, resolution_w, resolution_h, fps, file_size_bytes, "
        "content_embedding, style_embedding, scene_type, tags, source, created_at, metadata"
    )
```

New:
```python
    _ASSET_COLS = (
        "id, file_path, filename, source_video_id, scene_index, start_sec, end_sec, "
        "duration_seconds, resolution_w, resolution_h, fps, file_size_bytes, "
        "content_embedding, style_embedding, scene_type, tags, source, created_at, metadata, "
        "caption_text, caption_embedding"
    )
```

Column count goes from 19 → 21. Every place that slices `row[:19]` or reads `row[19]` needs updating.

- [ ] **Step 4.5: Update _row_to_asset to read the two new columns**

Old (lines 568-592):
```python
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
        )
```

New (add caption fields at the end — indices 19 and 20):
```python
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
```

- [ ] **Step 4.6: Update insert_asset SQL to write the new columns**

Old (lines 720-754):
```python
    def insert_asset(self, asset: AssetRecord) -> uuid.UUID:
        """Insert an asset record. Returns the generated UUID."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO assets
                    (file_path, filename, source_video_id, scene_index, start_sec, end_sec,
                     duration_seconds, resolution_w, resolution_h, fps, file_size_bytes,
                     content_embedding, style_embedding, scene_type, tags, source, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
                ),
            )
            row = cur.fetchone()
            return uuid.UUID(row[0]) if not isinstance(row[0], uuid.UUID) else row[0]
```

New:
```python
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
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s)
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
```

- [ ] **Step 4.7: Update row[:19] slices to row[:21] in search_by_content_with_scores**

Old (lines 1101-1102):
```python
                asset = self._row_to_asset(row[:19])
                score = float(row[19])
```

New:
```python
                asset = self._row_to_asset(row[:21])
                score = float(row[21])
```

- [ ] **Step 4.8: Update the second row[:19] slice at line 1538 (character-filtered search helper)**

Open `src/assets/database.py` and find the other `row[:19]` usage near line 1538:

Old:
```python
                (self._row_to_asset(row[:19]), float(row[19]))
```

New:
```python
                (self._row_to_asset(row[:21]), float(row[21]))
```

Verify no other `[:19]` slices remain:
```bash
grep -n "row\[:19\]\|row\[19\]" src/assets/database.py
```
Expected: empty output.

- [ ] **Step 4.9: Run the Task 3 + Task 4 tests**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_database.py -v
```
Expected: both new tests PASS; existing database tests remain PASS.

- [ ] **Step 4.10: Run the full test suite to prove no downstream regression**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```
Expected: 777 baseline + 3 new (2 migration + 1 insert) = 780 passing, 48 skipped, 0 failures.

- [ ] **Step 4.11: Commit Task 3 + Task 4 together**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "$(cat <<'EOF'
feat(db): additive caption_text + caption_embedding columns on assets

Migration adds two nullable columns idempotently (pattern matches
Drive columns block). AssetRecord dataclass extended; _ASSET_COLS,
_row_to_asset, insert_asset, and both row[:19] slices updated
(now row[:21]) so the ORM round-trips the new columns.

Invariant: strictly additive, nullable, never overwrites existing
caption values. IVFFlat index deferred until 200+ captioned rows.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: DB search methods — search_by_caption_text + _with_scores + find_assets_without_captions

**Files:**
- Modify: `src/assets/database.py` (add 3 methods near the existing `search_by_content` at line 975)
- Test: `tests/test_database.py` (extend)

- [ ] **Step 5.1: Write the failing tests**

Add to `tests/test_database.py`:

```python
def test_search_by_caption_text_skips_null_caption_rows(db):
    """Invariant #3: rows with NULL caption_embedding are invisible to caption search."""
    import numpy as np
    from src.assets.database import AssetRecord

    # One row with a caption, one without.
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


def test_search_by_caption_text_respects_tag_filter(db):
    import numpy as np
    from src.assets.database import AssetRecord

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


def test_search_by_caption_text_with_scores_returns_cosine(db):
    import numpy as np
    from src.assets.database import AssetRecord

    # Embed with a vector that yields a non-trivial cosine similarity.
    v = np.zeros(1152, dtype=np.float32); v[0] = 1.0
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


def test_find_assets_without_captions_returns_only_null_rows(db):
    import numpy as np
    from src.assets.database import AssetRecord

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
```

- [ ] **Step 5.2: Run tests to confirm they fail**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_database.py::test_search_by_caption_text_skips_null_caption_rows tests/test_database.py::test_search_by_caption_text_respects_tag_filter tests/test_database.py::test_search_by_caption_text_with_scores_returns_cosine tests/test_database.py::test_find_assets_without_captions_returns_only_null_rows -v
```
Expected: 4 FAIL — methods don't exist.

- [ ] **Step 5.3: Implement the three methods**

Add after the existing `search_by_content_with_scores` (around line 1104) in `src/assets/database.py`:

```python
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
```

- [ ] **Step 5.4: Run the new tests and verify they pass**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_database.py -v
```
Expected: all new tests PASS, existing tests still PASS.

- [ ] **Step 5.5: Run the full suite**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```
Expected: 784 passing, 48 skipped, 0 failures.

- [ ] **Step 5.6: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "$(cat <<'EOF'
feat(db): caption-text search methods + backfill scan helper

search_by_caption_text / _with_scores mirror search_by_content but
query the caption_embedding column with a hard IS NOT NULL filter so
pre-backfill rows stay invisible. find_assets_without_captions
supplies the backfill scan order for the upcoming backfill loop.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Caption prompt + AssetCaptioner class

**Files:**
- Create: `prompts/asset_captioner.md`
- Create: `src/assets/captioner.py`
- Test: `tests/test_asset_captioner.py`

- [ ] **Step 6.1: Write the caption prompt file**

Create `prompts/asset_captioner.md`:

```markdown
You are indexing a stock video clip for a retrieval system.

Given 3 keyframes from a single short clip (start, middle, end) and its
metadata (scene_type, tags, duration), write a ONE-to-TWO sentence caption
that describes what the clip depicts.

Focus on:
- SUBJECT: who/what is in frame (e.g. "a young woman", "hands", "a phone")
- ACTION: what motion is happening (use verbs: scrolls, tosses, walks, pours)
- SETTING / MOOD: brief (e.g. "in a bright kitchen", "in soft warm light")

Do NOT invent brand names, specific products, or text that isn't in the frame.
Do NOT describe camera moves ("tracking shot", "zoom"). Describe what is depicted.

Output strict JSON:
{"caption": "A young woman scrolls on her phone at a café table, smiling softly."}
```

- [ ] **Step 6.2: Write the failing tests**

Create `tests/test_asset_captioner.py`:

```python
"""Unit tests for AssetCaptioner (Gemini 2.5 Flash). All Gemini calls mocked."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


def _make_image() -> Image.Image:
    return Image.new("RGB", (32, 32), color=(128, 128, 128))


def _make_client(text_response: str):
    """Build a mock genai client whose generate_content returns text_response."""
    resp = SimpleNamespace(text=text_response, usage_metadata=SimpleNamespace(
        prompt_token_count=100, candidates_token_count=20,
    ))
    models = MagicMock()
    models.generate_content.return_value = resp
    return SimpleNamespace(models=models)


def test_caption_asset_parses_valid_json(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "a young woman scrolls on her phone"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    out = captioner.caption_asset(
        keyframes=[_make_image(), _make_image(), _make_image()],
        metadata={"scene_type": "hook", "tags": ["fashion"], "duration_sec": 2.4},
    )
    assert out == "a young woman scrolls on her phone"


def test_caption_asset_raises_on_malformed_json(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client("not json")
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    with pytest.raises(json.JSONDecodeError):
        captioner.caption_asset(
            keyframes=[_make_image()], metadata={"scene_type": None, "tags": [], "duration_sec": 1.0},
        )


def test_caption_asset_accumulates_cost(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "x"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    assert captioner.total_cost_usd == 0.0
    for _ in range(3):
        captioner.caption_asset(
            keyframes=[_make_image()], metadata={"scene_type": None, "tags": [], "duration_sec": 1.0},
        )
    assert captioner.total_cost_usd > 0.0


def test_caption_asset_sends_all_keyframes_as_parts(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "x"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    captioner.caption_asset(
        keyframes=[_make_image(), _make_image(), _make_image()],
        metadata={"scene_type": "hook", "tags": ["fashion"], "duration_sec": 2.4},
    )
    call_args, call_kwargs = client.models.generate_content.call_args
    # One Content block whose parts include at least 3 image parts.
    contents = call_kwargs["contents"] if "contents" in call_kwargs else call_args[0]
    parts = contents[0].parts if hasattr(contents[0], "parts") else contents[0]["parts"]
    # Count image parts by mime_type.
    image_parts = [p for p in parts if getattr(getattr(p, "inline_data", None), "mime_type", None) == "image/jpeg"
                   or getattr(p, "mime_type", None) == "image/jpeg"]
    assert len(image_parts) >= 3


def test_caption_asset_uses_model_and_temperature_zero(tmp_path):
    from src.assets.captioner import AssetCaptioner

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("caption please")

    client = _make_client('{"caption": "x"}')
    captioner = AssetCaptioner(
        genai_client=client, prompt_path=str(prompt_path), model="gemini-2.5-flash",
    )

    captioner.caption_asset(
        keyframes=[_make_image()], metadata={"scene_type": None, "tags": [], "duration_sec": 1.0},
    )
    _, call_kwargs = client.models.generate_content.call_args
    assert call_kwargs["model"] == "gemini-2.5-flash"
    cfg = call_kwargs["config"]
    assert cfg.temperature == 0.0
```

- [ ] **Step 6.3: Run the tests and verify they fail**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_asset_captioner.py -v
```
Expected: all 5 FAIL with `ModuleNotFoundError`.

- [ ] **Step 6.4: Implement AssetCaptioner**

Create `src/assets/captioner.py`:

```python
"""LLM-driven captioning of video assets for dense-caption hybrid retrieval.

Runs once per asset at ingest (or via `assets backfill-captions` for the
historical library). Produces a 1–2 sentence natural-language caption
describing subject + action + mood. The caption is then embedded with the
SigLIP 2 text tower and stored alongside the existing content_embedding.

See docs/adr/012-caption-hybrid-retrieval.md.
"""
from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from src.pipeline.gemini_retry import call_with_retry

logger = logging.getLogger(__name__)

# Gemini 2.5 Flash published pricing (USD per 1M tokens).
_INPUT_COST_PER_M = 0.30
_OUTPUT_COST_PER_M = 2.50


class AssetCaptioner:
    """Generate a 1–2 sentence caption from 3 asset keyframes via Gemini 2.5 Flash."""

    def __init__(
        self,
        genai_client: Any,
        prompt_path: str = "prompts/asset_captioner.md",
        model: str = "gemini-2.5-flash",
    ) -> None:
        self._client = genai_client
        self._system_prompt = Path(prompt_path).read_text(encoding="utf-8")
        self._model = model
        self.total_cost_usd = 0.0
        self._cost_lock = threading.Lock()

    def caption_asset(
        self,
        keyframes: list[Image.Image],
        metadata: dict[str, Any],
    ) -> str:
        """Generate and return a caption string.

        Args:
            keyframes: 1..N PIL Images; callers typically pass 3 (start/mid/end).
            metadata: dict with scene_type, tags, duration_sec (other keys ignored).

        Returns:
            Caption string.

        Raises:
            json.JSONDecodeError: response was not valid JSON or missed "caption" key.
            Any exception raised by call_with_retry after retries exhausted.
        """
        if not keyframes:
            raise ValueError("caption_asset: keyframes must not be empty")

        # Deferred import so unit tests can mock without google-genai installed.
        from google.genai import types as gtypes

        # Text part carrying the metadata hints.
        meta_text = json.dumps({
            "scene_type": metadata.get("scene_type"),
            "tags": metadata.get("tags") or [],
            "duration_sec": metadata.get("duration_sec"),
        })
        parts = [gtypes.Part.from_text(text=meta_text)]

        # Image parts, JPEG-encoded in-memory.
        for img in keyframes:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            parts.append(gtypes.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

        def _do_call():
            return self._client.models.generate_content(
                model=self._model,
                contents=[gtypes.Content(role="user", parts=parts)],
                config=gtypes.GenerateContentConfig(
                    system_instruction=self._system_prompt,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )

        resp = call_with_retry(_do_call, label="asset_captioner")

        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            in_toks = getattr(usage, "prompt_token_count", 0) or 0
            out_toks = getattr(usage, "candidates_token_count", 0) or 0
            cost = (in_toks * _INPUT_COST_PER_M + out_toks * _OUTPUT_COST_PER_M) / 1_000_000
            with self._cost_lock:
                self.total_cost_usd += cost

        data = json.loads(resp.text)
        caption = data.get("caption") if isinstance(data, dict) else None
        if not caption or not isinstance(caption, str):
            raise json.JSONDecodeError(
                "response missing 'caption' string field", resp.text or "", 0,
            )
        return caption.strip()
```

- [ ] **Step 6.5: Run the captioner tests and verify they pass**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_asset_captioner.py -v
```
Expected: all 5 PASS.

- [ ] **Step 6.6: Full suite regression check**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```
Expected: 789 passing, 48 skipped, 0 failures.

- [ ] **Step 6.7: Commit**

```bash
git add prompts/asset_captioner.md src/assets/captioner.py tests/test_asset_captioner.py
git commit -m "$(cat <<'EOF'
feat(assets): AssetCaptioner — Gemini 2.5 Flash caption generator

Reads 3 keyframes + metadata, returns 1-2 sentence caption via
gemini-2.5-flash at temperature=0.0. Wraps the shared gemini_retry
helper. Thread-safe cost accumulation. Used by ingest splice (Task 7)
and the backfill CLI (Task 9).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Ingest splice — populate captions for new assets

**Files:**
- Modify: `src/assets/ingest.py`:
  - `AssetIngestor.__init__` / constructor dependencies (add optional `captioner`)
  - `ingest_file` — insert the caption step around the existing scene loop at line 502
  - `ingest_from_drive` and `ingest_precut_clips` — same splice shape
- Test: extend `tests/test_ingest.py` (or existing equivalent; grep for the file) with a captioner-injection test

- [ ] **Step 7.1: Locate the current AssetIngestor constructor and caller sites**

Run:
```bash
grep -n "class AssetIngestor\|def __init__" src/assets/ingest.py | head -10
```

Expected: one class definition and one `__init__`.

Run:
```bash
grep -rn "AssetIngestor(" src/ --include="*.py" | head -20
```

Expected: callers include `src/cli.py` and `src/ui/pipeline_runner.py`. They'll need updating to inject the captioner when available.

- [ ] **Step 7.2: Write the failing test for the ingest-path caption call**

Add to `tests/test_ingest.py` (create a new test that exercises the scene loop via a stubbed captioner; the existing test file already mocks ffprobe/scene detection — reuse those fixtures):

```python
def test_ingest_file_calls_captioner_for_each_scene(
    tmp_path, mock_ffprobe, mock_detect_scenes, stub_embedding_service, db,
):
    """When a captioner is injected, each scene's AssetRecord carries caption_text + caption_embedding."""
    from unittest.mock import MagicMock
    import numpy as np

    captioner = MagicMock()
    captioner.caption_asset.return_value = "a person walks in a park"
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=db,
        embedding_service=stub_embedding_service,
        originals_dir=tmp_path / "originals",
        scenes_dir=tmp_path / "scenes",
        captioner=captioner,
    )

    video = tmp_path / "t.mp4"
    video.write_bytes(b"fake")
    result = ingestor.ingest_file(video)

    assert captioner.caption_asset.call_count == len(result.asset_ids)
    # Each inserted asset should have caption_text set.
    for aid in result.asset_ids:
        rec = db.get_by_id(aid)
        assert rec.caption_text == "a person walks in a park"
        assert rec.caption_embedding is not None


def test_ingest_file_leaves_captions_null_when_no_captioner(
    tmp_path, mock_ffprobe, mock_detect_scenes, stub_embedding_service, db,
):
    """Invariant #2: missing captioner is graceful; assets insert with NULL captions."""
    ingestor = AssetIngestor(
        db=db,
        embedding_service=stub_embedding_service,
        originals_dir=tmp_path / "originals",
        scenes_dir=tmp_path / "scenes",
        captioner=None,
    )

    video = tmp_path / "t.mp4"
    video.write_bytes(b"fake")
    result = ingestor.ingest_file(video)

    for aid in result.asset_ids:
        rec = db.get_by_id(aid)
        assert rec.caption_text is None
        assert rec.caption_embedding is None


def test_ingest_file_continues_when_captioner_raises(
    tmp_path, mock_ffprobe, mock_detect_scenes, stub_embedding_service, db, caplog,
):
    """Invariant #2: a captioner failure does NOT abort ingest; row inserts with NULL captions."""
    from unittest.mock import MagicMock

    captioner = MagicMock()
    captioner.caption_asset.side_effect = RuntimeError("gemini down")
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=db,
        embedding_service=stub_embedding_service,
        originals_dir=tmp_path / "originals",
        scenes_dir=tmp_path / "scenes",
        captioner=captioner,
    )

    video = tmp_path / "t.mp4"
    video.write_bytes(b"fake")
    result = ingestor.ingest_file(video)

    assert len(result.asset_ids) > 0
    for aid in result.asset_ids:
        rec = db.get_by_id(aid)
        assert rec.caption_text is None
    assert any("captioner failed" in rec.message.lower() for rec in caplog.records)
```

(If the existing test file uses different fixture names, adapt the fixture names to match but keep the test bodies equivalent.)

- [ ] **Step 7.3: Run the tests to confirm they fail**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_ingest.py -v -k "captioner or captions"
```
Expected: FAIL — `AssetIngestor.__init__` doesn't accept `captioner=`.

- [ ] **Step 7.4: Extend AssetIngestor constructor**

In `src/assets/ingest.py`, find the `AssetIngestor.__init__` and add a `captioner=None` parameter (default None preserves backward compatibility):

Old (representative):
```python
    def __init__(
        self,
        db: AssetDatabase,
        embedding_service: EmbeddingService,
        originals_dir: Path,
        scenes_dir: Path,
        face_detector: FaceDetector | None = None,
    ) -> None:
        ...
        self.db = db
        self.embedding_service = embedding_service
        ...
        self.face_detector = face_detector
```

New:
```python
    def __init__(
        self,
        db: AssetDatabase,
        embedding_service: EmbeddingService,
        originals_dir: Path,
        scenes_dir: Path,
        face_detector: FaceDetector | None = None,
        captioner: "AssetCaptioner | None" = None,
    ) -> None:
        ...
        self.db = db
        self.embedding_service = embedding_service
        ...
        self.face_detector = face_detector
        self.captioner = captioner
```

Add an import at top of the file:
```python
from src.assets.captioner import AssetCaptioner
```

- [ ] **Step 7.5: Implement a private helper `_caption_and_embed` on AssetIngestor**

Add inside `AssetIngestor`, next to the existing `auto_tag` method:

```python
    def _caption_and_embed(
        self,
        keyframes_pil: list["Image.Image"],
        metadata: dict,
    ) -> tuple[str | None, "np.ndarray | None"]:
        """Run captioner + embed_text on the resulting caption.

        Returns (None, None) if captioner is unset OR if the captioner
        raises OR if embed_text raises. Failures are logged, not raised,
        so ingest never aborts over a caption miss (Invariant #2).
        """
        if self.captioner is None:
            return None, None
        try:
            caption_text = self.captioner.caption_asset(keyframes_pil, metadata)
        except Exception:
            logger.exception("captioner failed for asset at metadata=%s", metadata)
            return None, None
        try:
            caption_embedding = self.embedding_service.embed_text(caption_text)
        except Exception:
            logger.exception("embed_text failed for caption %r", caption_text)
            return None, None
        return caption_text, caption_embedding
```

Ensure `PIL.Image` and `numpy` are imported at the top of the file (they likely are).

- [ ] **Step 7.6: Splice the caption step into the scene loop in `ingest_file`**

Locate the scene loop (around lines 484-520 per current code). The block that builds `AssetRecord` at line 502 is the splice point. Modify to call `_caption_and_embed` just before the `AssetRecord` construction, and pass the result through:

Find the scene-loop block that currently looks like:
```python
            # Single-pass embedding: content + style + keyframes
            embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

            # Auto-tag using pre-computed content embeddings (no extra frame extraction)
            auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings[:3])
            all_tags = list(set((tags or []) + auto_tags))

            # Create asset record with aggregate embeddings
            asset_record = AssetRecord(
```

Replace with:
```python
            # Single-pass embedding: content + style + keyframes
            embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

            # Auto-tag using pre-computed content embeddings (no extra frame extraction)
            auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings[:3])
            all_tags = list(set((tags or []) + auto_tags))

            # Dense-caption generation (opt-in via injected captioner; no-op when None).
            caption_text, caption_embedding = None, None
            if self.captioner is not None:
                from src.assets.embeddings import extract_frames
                cap_frames = extract_frames(scene_path, num_frames=3)  # PIL Images
                caption_text, caption_embedding = self._caption_and_embed(
                    cap_frames,
                    metadata={
                        "scene_type": scene_type,
                        "tags": all_tags,
                        "duration_sec": scene_meta["duration_seconds"],
                    },
                )

            # Create asset record with aggregate embeddings
            asset_record = AssetRecord(
```

Then update the AssetRecord construction a few lines below to pass `caption_text` and `caption_embedding`:

Old:
```python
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
```

New:
```python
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
                caption_text=caption_text,
                caption_embedding=caption_embedding,
            )
```

- [ ] **Step 7.7: Repeat the splice in `ingest_from_drive` and `ingest_precut_clips`**

Open those two methods in `src/assets/ingest.py` and apply the identical splice (same 3-line block before `AssetRecord(...)` construction, same two kwargs added to `AssetRecord(...)`). The shape is structurally identical; keep the metadata fields consistent.

- [ ] **Step 7.8: Update CLI and pipeline_runner callers to inject the captioner when configured**

In `src/cli.py`, find every `AssetIngestor(...)` call. Before the call, instantiate a captioner if settings and API key allow:

```python
    captioner = None
    if settings.enable_caption_retrieval and settings.gemini_api_key:
        from src.assets.captioner import AssetCaptioner
        from google import genai
        client = genai.Client(api_key=settings.gemini_api_key)
        captioner = AssetCaptioner(
            genai_client=client,
            prompt_path="prompts/asset_captioner.md",
            model=settings.asset_captioner_model,
        )

    ingestor = AssetIngestor(
        db=db,
        embedding_service=embedding_service,
        originals_dir=originals_dir,
        scenes_dir=scenes_dir,
        face_detector=face_detector,
        captioner=captioner,
    )
```

Repeat identical pattern in `src/ui/pipeline_runner.py` at each ingestor construction site.

- [ ] **Step 7.9: Run the ingest tests and verify they pass**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_ingest.py -v -k "captioner or captions or ingest"
```
Expected: all new tests PASS; existing ingest tests still PASS.

- [ ] **Step 7.10: Full-suite regression check**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```
Expected: 792 passing, 48 skipped, 0 failures.

- [ ] **Step 7.11: Commit**

```bash
git add src/assets/ingest.py src/cli.py src/ui/pipeline_runner.py tests/test_ingest.py
git commit -m "$(cat <<'EOF'
feat(ingest): populate caption_text + caption_embedding at scene time

AssetIngestor gains an optional captioner= dependency. When provided,
each scene runs Gemini captioning + SigLIP text embedding before asset
insertion. Captioner failures are logged and treated as NULL captions —
ingest never aborts over a caption miss. ingest_file, ingest_from_drive,
ingest_precut_clips all share the same splice.

CLI and pipeline_runner instantiate the captioner when enable_caption
_retrieval and gemini_api_key are both set; otherwise pass None and the
ingest path is byte-identical to pre-feature behavior.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: AssetSelector._fetch_candidates — RRF wrap around caption search

**Files:**
- Modify: `src/pipeline/asset_selector.py::_fetch_candidates` (lines 210-300)
- Test: `tests/test_asset_selector.py` (extend)
- Test: `tests/pipeline/test_asset_selector_per_shot.py` (extend)

- [ ] **Step 8.1: Write the failing tests**

Add to `tests/test_asset_selector.py` (adapt to the file's existing fixture conventions — assume an `in_memory_db` fixture or similar that gives a testable AssetDatabase):

```python
def test_fetch_candidates_unchanged_when_all_captions_null(stub_db_with_visual_only):
    """Invariant #3: zero-regression floor when no asset has a caption."""
    import numpy as np
    from src.pipeline.asset_selector import AssetSelector

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates_hybrid, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_with_visual_only, limit=5,
    )

    # Compare with what a visual-only path would have returned.
    visual_only_results = stub_db_with_visual_only.search_by_content(q, limit=5)
    assert list(candidates_hybrid.keys()) == [a.id for a in visual_only_results]


def test_fetch_candidates_uses_rrf_when_captions_present(stub_db_hybrid):
    """An asset that ranks #2 in visual and #1 in caption should be boosted to #1 overall."""
    import numpy as np
    from src.pipeline.asset_selector import AssetSelector

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_hybrid, limit=5,
    )

    # fixture stub_db_hybrid sets the boosted asset id to stub_db_hybrid.boosted_id
    first_id = next(iter(candidates))
    assert first_id == stub_db_hybrid.boosted_id


def test_fetch_candidates_falls_back_to_visual_when_caption_search_raises(
    stub_db_caption_raises, caplog,
):
    """Invariant #2: caption-search exceptions never break retrieval."""
    import numpy as np
    from src.pipeline.asset_selector import AssetSelector

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_caption_raises, limit=5,
    )
    assert len(candidates) > 0
    assert any("caption retrieval failed" in rec.message.lower() for rec in caplog.records)


def test_fetch_candidates_respects_kill_switch(stub_db_hybrid, monkeypatch):
    """enable_caption_retrieval=False short-circuits — behaves like visual-only."""
    import numpy as np
    from src.config import settings
    from src.pipeline.asset_selector import AssetSelector

    monkeypatch.setattr(settings, "enable_caption_retrieval", False)

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_hybrid, limit=5,
    )
    # First candidate should match what a visual-only search returns, not the
    # RRF-boosted asset.
    visual_only = stub_db_hybrid.search_by_content(q, limit=5)
    assert next(iter(candidates)) == visual_only[0].id
```

Stub fixture sketch to add to the test file (or the conftest.py) — a minimal in-memory DB that satisfies the AssetSelector contract:

```python
@pytest.fixture
def stub_db_with_visual_only():
    """DB where all assets have caption_embedding=None → caption search returns []."""
    from src.assets.database import AssetRecord
    import numpy as np, uuid

    class _Stub:
        def __init__(self):
            self._assets = [
                AssetRecord(
                    file_path=f"/p{i}", filename=f"f{i}", id=uuid.uuid4(),
                    duration_seconds=2.0,
                    content_embedding=np.ones(1152, dtype=np.float32) * (1.0 - i * 0.1),
                    style_embedding=np.zeros(149, dtype=np.float32),
                )
                for i in range(5)
            ]
        def search_by_content(self, embedding, limit, filters=None, character_id=None,
                              min_character_confidence=0.4):
            return self._assets[:limit]
        def search_by_caption_text(self, embedding, limit, filters=None):
            return []  # pre-backfill world
        def get_keyframes_for_assets(self, asset_ids):
            return {}

    return _Stub()


@pytest.fixture
def stub_db_hybrid():
    """DB where caption search promotes a specific asset."""
    from src.assets.database import AssetRecord
    import numpy as np, uuid

    class _Stub:
        def __init__(self):
            self._visual = [
                AssetRecord(file_path=f"/v{i}", filename=f"v{i}", id=uuid.uuid4(),
                            duration_seconds=2.0,
                            content_embedding=np.ones(1152, dtype=np.float32),
                            style_embedding=np.zeros(149, dtype=np.float32))
                for i in range(3)
            ]
            # caption search lifts visual rank-2 to caption rank-1 → should win RRF.
            self.boosted_id = self._visual[1].id
            self._caption = [self._visual[1], self._visual[0], self._visual[2]]
        def search_by_content(self, embedding, limit, filters=None, character_id=None,
                              min_character_confidence=0.4):
            return self._visual[:limit]
        def search_by_caption_text(self, embedding, limit, filters=None):
            return self._caption[:limit]
        def get_keyframes_for_assets(self, asset_ids):
            return {}

    return _Stub()


@pytest.fixture
def stub_db_caption_raises():
    """DB whose caption search raises — visual-only fallback must engage."""
    from src.assets.database import AssetRecord
    import numpy as np, uuid

    class _Stub:
        def __init__(self):
            self._visual = [
                AssetRecord(file_path=f"/v{i}", filename=f"v{i}", id=uuid.uuid4(),
                            duration_seconds=2.0,
                            content_embedding=np.ones(1152, dtype=np.float32),
                            style_embedding=np.zeros(149, dtype=np.float32))
                for i in range(3)
            ]
        def search_by_content(self, embedding, limit, filters=None, character_id=None,
                              min_character_confidence=0.4):
            return self._visual[:limit]
        def search_by_caption_text(self, embedding, limit, filters=None):
            raise RuntimeError("caption search broken")
        def get_keyframes_for_assets(self, asset_ids):
            return {}

    return _Stub()
```

- [ ] **Step 8.2: Run the tests — verify they fail**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_asset_selector.py -v -k "caption or kill_switch or falls_back"
```
Expected: FAIL — current `_fetch_candidates` only calls `search_by_content`.

- [ ] **Step 8.3: Modify `_fetch_candidates` to wrap the existing visual block with RRF**

Open `src/pipeline/asset_selector.py` at `_fetch_candidates` (line 210). The function is ~90 lines; it already contains the character/tag fallback logic. Wrap the inner `_query` helper so it consults both visual and caption searches, fused via RRF.

Replace the `_query` inner function (lines ~240-254) and its single call site (~line 256) with this updated block. The character-fallback and tag-fallback logic that follows remains intact, still operating on `candidates` (a `dict[UUID, AssetRecord]`).

Old:
```python
        def _query(use_character_id: UUID | None) -> dict[UUID, AssetRecord]:
            acc: dict[UUID, AssetRecord] = {}
            for q_emb in query_embeddings:
                kwargs: dict = {
                    "embedding": q_emb,
                    "limit": effective_limit,
                    "filters": filters,
                }
                if use_character_id is not None:
                    kwargs["character_id"] = use_character_id
                results = database.search_by_content(**kwargs)
                for asset in results:
                    if asset.id is not None and asset.id not in acc:
                        acc[asset.id] = asset
            return acc

        candidates = _query(character_id)
```

New:
```python
        def _query(use_character_id: UUID | None) -> dict[UUID, AssetRecord]:
            from src.config import settings
            from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion

            acc: dict[UUID, AssetRecord] = {}
            for q_emb in query_embeddings:
                visual_kwargs: dict = {
                    "embedding": q_emb,
                    "limit": effective_limit,
                    "filters": filters,
                }
                if use_character_id is not None:
                    visual_kwargs["character_id"] = use_character_id
                visual = database.search_by_content(**visual_kwargs)

                # Hybrid branch: only when enabled, and only when caption search is
                # available. Character filter NOT applied to caption search for this
                # iteration (spec §8.1 deliberate scope limit).
                caption: list = []
                if settings.enable_caption_retrieval and use_character_id is None:
                    try:
                        caption = database.search_by_caption_text(
                            embedding=q_emb, limit=effective_limit, filters=filters,
                        )
                    except Exception as e:
                        logger.warning(
                            "caption retrieval failed, falling back to visual-only: %s",
                            e,
                        )
                        caption = []

                fused = reciprocal_rank_fusion(
                    visual, caption, k=settings.caption_retrieval_k,
                )[:effective_limit]

                for asset in fused:
                    if asset.id is not None and asset.id not in acc:
                        acc[asset.id] = asset
            return acc

        candidates = _query(character_id)
```

(All surrounding character/tag fallback code below this point stays unchanged. The RRF is purely an upgrade of `_query`.)

- [ ] **Step 8.4: Mirror-test the ALIGNED per-shot path**

Since `_fetch_candidates` is the single funnel used by both FAST and ALIGNED paths, the FAST tests in step 8.1 already exercise the hybrid branch. To explicitly lock the ALIGNED invariant, add one more test to `tests/pipeline/test_asset_selector_per_shot.py` using whichever `prepare_shot_data`-style fixture already exists there:

```python
def test_prepare_shot_data_uses_fetch_candidates_with_caption_search_available(
    monkeypatch,
):
    """ALIGNED tier calls _fetch_candidates, which goes through the hybrid path.

    Pin this by asserting database.search_by_caption_text is invoked
    during _prepare_shot_data (once per shot query) when
    enable_caption_retrieval=True.
    """
    from unittest.mock import MagicMock
    from src.pipeline.asset_selector import AssetSelector
    from src.config import settings

    monkeypatch.setattr(settings, "enable_caption_retrieval", True)

    db = MagicMock()
    db.search_by_content.return_value = []
    db.search_by_caption_text.return_value = []
    db.get_keyframes_for_assets.return_value = {}

    selector = AssetSelector()
    # Drive a tiny shot-plan loop through the existing _prepare_shot_data fixture
    # or directly call _fetch_candidates with a minimal shot query. Reuse the
    # helper already in this test file if present; otherwise fall back to the
    # direct call below.
    import numpy as np
    q = np.ones(1152, dtype=np.float32)
    selector._fetch_candidates(
        query_embeddings=[q], database=db, limit=5,
    )
    assert db.search_by_caption_text.call_count >= 1
```

The assertion is minimal on purpose: the actual RRF correctness is covered by the FAST-tier tests in step 8.1. This test's job is only to verify the ALIGNED codepath still enters the hybrid branch (no regression via a missed call site).

- [ ] **Step 8.5: Run the tests**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_asset_selector.py tests/pipeline/test_asset_selector_per_shot.py -v
```
Expected: all new and existing tests PASS.

- [ ] **Step 8.6: Full-suite regression check**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```
Expected: 797 passing, 48 skipped, 0 failures.

- [ ] **Step 8.7: Commit**

```bash
git add src/pipeline/asset_selector.py tests/test_asset_selector.py tests/pipeline/test_asset_selector_per_shot.py
git commit -m "$(cat <<'EOF'
feat(retrieval): RRF-fuse SigLIP visual with caption-text search

AssetSelector._fetch_candidates now unions visual and caption results
via reciprocal_rank_fusion. Applies to both FAST and ALIGNED tiers via
the shared funnel. Visual-only fallback engages on caption-search
exceptions OR when enable_caption_retrieval=False. Character-filtered
queries keep visual-only semantics (explicit scope limit).

Zero behavior change when caption column is NULL across the library
(caption search returns empty → RRF reduces to visual ranking).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Backfill method + CLI subcommand

**Files:**
- Modify: `src/assets/ingest.py` — add `backfill_captions` method
- Modify: `src/cli.py` — add `assets backfill-captions` subcommand
- Test: `tests/test_ingest_backfill_captions.py` (new)

- [ ] **Step 9.1: Write the failing tests**

Create `tests/test_ingest_backfill_captions.py`:

```python
"""Tests for AssetIngestor.backfill_captions + the assets backfill-captions CLI."""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.assets.database import AssetRecord


def _seed(db, caption_text=None, caption_embedding=None):
    rec = AssetRecord(
        file_path=f"/tmp/seed_{uuid.uuid4().hex}.mp4",
        filename="seed.mp4",
        duration_seconds=2.0,
        content_embedding=np.zeros(1152, dtype=np.float32),
        style_embedding=np.zeros(149, dtype=np.float32),
        caption_text=caption_text,
        caption_embedding=caption_embedding,
    )
    return db.insert_asset(rec)


def test_backfill_captions_only_touches_null_rows(db, tmp_path, stub_embedding_service):
    """Invariant #1: backfill UPDATE never overwrites an existing caption."""
    from src.assets.ingest import AssetIngestor

    with_cap_id = _seed(db, caption_text="already here", caption_embedding=np.ones(1152, dtype=np.float32))
    without_cap_id = _seed(db)

    captioner = MagicMock()
    captioner.caption_asset.return_value = "new caption"
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=db, embedding_service=stub_embedding_service,
        originals_dir=tmp_path, scenes_dir=tmp_path,
        captioner=captioner,
    )
    # Stub out keyframe extraction: return a dummy PIL image for each asset.
    from PIL import Image as _Image
    ingestor._backfill_extract_frames = lambda asset_id, file_path, n=3: [
        _Image.new("RGB", (32, 32)) for _ in range(n)
    ]

    n = ingestor.backfill_captions()

    assert n == 1  # only the NULL one filled
    rec_with = db.get_by_id(with_cap_id)
    rec_without = db.get_by_id(without_cap_id)
    assert rec_with.caption_text == "already here"
    assert rec_without.caption_text == "new caption"


def test_backfill_captions_is_idempotent(db, tmp_path, stub_embedding_service):
    from src.assets.ingest import AssetIngestor
    from PIL import Image as _Image

    aid = _seed(db)
    captioner = MagicMock()
    captioner.caption_asset.return_value = "c"
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=db, embedding_service=stub_embedding_service,
        originals_dir=tmp_path, scenes_dir=tmp_path, captioner=captioner,
    )
    ingestor._backfill_extract_frames = lambda asset_id, file_path, n=3: [
        _Image.new("RGB", (32, 32)) for _ in range(n)
    ]

    first = ingestor.backfill_captions()
    second = ingestor.backfill_captions()
    assert first == 1
    assert second == 0  # already filled → skipped


def test_backfill_captions_continues_on_per_asset_failure(
    db, tmp_path, stub_embedding_service, caplog,
):
    from src.assets.ingest import AssetIngestor
    from PIL import Image as _Image

    a1 = _seed(db)
    a2 = _seed(db)

    captioner = MagicMock()
    # First asset succeeds, second raises.
    captioner.caption_asset.side_effect = ["ok", RuntimeError("boom")]
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=db, embedding_service=stub_embedding_service,
        originals_dir=tmp_path, scenes_dir=tmp_path, captioner=captioner,
    )
    ingestor._backfill_extract_frames = lambda asset_id, file_path, n=3: [
        _Image.new("RGB", (32, 32)) for _ in range(n)
    ]

    n = ingestor.backfill_captions()
    assert n == 1  # one success, one skip
    assert any("backfill failed" in rec.message.lower() for rec in caplog.records)


def test_backfill_captions_dry_run_writes_nothing(db, tmp_path, stub_embedding_service):
    from src.assets.ingest import AssetIngestor
    from PIL import Image as _Image

    aid = _seed(db)
    captioner = MagicMock()
    captioner.caption_asset.return_value = "would be written"
    captioner.total_cost_usd = 0.0

    ingestor = AssetIngestor(
        db=db, embedding_service=stub_embedding_service,
        originals_dir=tmp_path, scenes_dir=tmp_path, captioner=captioner,
    )
    ingestor._backfill_extract_frames = lambda asset_id, file_path, n=3: [
        _Image.new("RGB", (32, 32)) for _ in range(n)
    ]

    n = ingestor.backfill_captions(dry_run=True)
    assert n == 0
    assert captioner.caption_asset.call_count == 0
    assert db.get_by_id(aid).caption_text is None
```

- [ ] **Step 9.2: Run the tests and verify they fail**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_ingest_backfill_captions.py -v
```
Expected: all 4 FAIL — `backfill_captions` doesn't exist.

- [ ] **Step 9.3: Add `update_asset_captions` to AssetDatabase**

In `src/assets/database.py`, add a small UPDATE helper near other asset update methods:

```python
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
```

- [ ] **Step 9.4: Implement `backfill_captions` in AssetIngestor**

Add at the end of `AssetIngestor` (near `backfill_keyframes` and `backfill_faces`):

```python
    def _backfill_extract_frames(
        self,
        asset_id: "uuid.UUID",
        file_path: str,
        n: int = 3,
    ) -> list["Image.Image"]:
        """Extract n PIL keyframes from an asset's clip for captioning.

        Uses the existing extract_frames helper from embeddings.py so behavior
        matches ingest-time captioning. Tests override this method to avoid
        hitting ffmpeg.
        """
        from src.assets.embeddings import extract_frames
        return extract_frames(Path(file_path), num_frames=n)

    def backfill_captions(
        self,
        limit: int | None = None,
        batch_size: int = 50,
        dry_run: bool = False,
    ) -> int:
        """Backfill captions for assets where both caption fields are NULL.

        Args:
            limit: if set, only process the first N candidate assets.
            batch_size: progress-bar granularity; no transactional meaning.
            dry_run: print count + estimated cost, do not call the LLM, do not UPDATE.

        Returns:
            Number of assets successfully filled.

        Contract:
            Never overwrites an existing caption (Invariant #1). The underlying
            UPDATE is guarded by `WHERE caption_text IS NULL`.
        """
        from tqdm import tqdm

        if self.captioner is None:
            raise RuntimeError(
                "backfill_captions requires a captioner on the AssetIngestor; "
                "ensure enable_caption_retrieval + gemini_api_key are set."
            )

        candidates = self.db.find_assets_without_captions()
        if limit is not None:
            candidates = candidates[:limit]

        if not candidates:
            logger.info("No assets need caption backfill")
            return 0

        if dry_run:
            logger.info(
                "[dry-run] Would caption %d assets (est. cost ~$%.3f at $0.0002/asset)",
                len(candidates), len(candidates) * 0.0002,
            )
            return 0

        logger.info("Backfilling captions for %d assets", len(candidates))
        filled = 0
        for batch_start in range(0, len(candidates), batch_size):
            batch = candidates[batch_start:batch_start + batch_size]
            for asset_id, file_path in tqdm(batch, desc=f"Captions {batch_start}+"):
                try:
                    # Load scene metadata via db to pass to the captioner.
                    rec = self.db.get_by_id(asset_id)
                    if rec is None:
                        continue
                    frames = self._backfill_extract_frames(asset_id, file_path, n=3)
                    caption_text = self.captioner.caption_asset(
                        frames,
                        metadata={
                            "scene_type": rec.scene_type,
                            "tags": rec.tags or [],
                            "duration_sec": rec.duration_seconds,
                        },
                    )
                    caption_embedding = self.embedding_service.embed_text(caption_text)
                    updated = self.db.update_asset_captions(
                        asset_id, caption_text, caption_embedding,
                    )
                    if updated:
                        filled += 1
                except Exception:
                    logger.exception("Caption backfill failed for asset %s", asset_id)

            logger.info(
                "Backfill batch done; filled=%d total so far; captioner cost=$%.4f",
                filled, self.captioner.total_cost_usd,
            )

        logger.info(
            "Caption backfill complete: %d/%d filled. Total captioner cost=$%.4f",
            filled, len(candidates), self.captioner.total_cost_usd,
        )
        return filled
```

- [ ] **Step 9.5: Add the CLI subcommand**

In `src/cli.py`, find the `assets` subparser (near the ingest / stats / generations commands). Add a new subcommand:

```python
    backfill_cap = assets_sub.add_parser(
        "backfill-captions",
        help="Backfill LLM captions for assets that have none",
    )
    backfill_cap.add_argument("--limit", type=int, default=None, help="Cap the number of assets processed")
    backfill_cap.add_argument("--batch-size", type=int, default=50)
    backfill_cap.add_argument("--dry-run", action="store_true", help="Report count + est. cost, no LLM calls")
    backfill_cap.set_defaults(func=_cmd_assets_backfill_captions)
```

And implement the handler (near other asset handlers):

```python
def _cmd_assets_backfill_captions(args) -> int:
    from google import genai

    from src.assets.captioner import AssetCaptioner
    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    if not settings.gemini_api_key:
        print("ERROR: GEMINI_API_KEY is required for caption backfill.")
        return 2

    db = AssetDatabase(settings.database_url)
    db.migrate()
    embedding_service = EmbeddingService()
    client = genai.Client(api_key=settings.gemini_api_key)
    captioner = AssetCaptioner(
        genai_client=client,
        prompt_path="prompts/asset_captioner.md",
        model=settings.asset_captioner_model,
    )

    ingestor = AssetIngestor(
        db=db,
        embedding_service=embedding_service,
        originals_dir=Path(settings.assets_dir) / "originals",
        scenes_dir=Path(settings.assets_dir) / "scenes",
        captioner=captioner,
    )
    filled = ingestor.backfill_captions(
        limit=args.limit, batch_size=args.batch_size, dry_run=args.dry_run,
    )
    print(f"Filled {filled} assets; total captioner cost = ${captioner.total_cost_usd:.4f}")
    return 0
```

- [ ] **Step 9.6: Run the backfill tests and verify they pass**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_ingest_backfill_captions.py -v
```
Expected: all 4 PASS.

- [ ] **Step 9.7: Dry-run smoke test against a live dev DB**

If a local dev DB is available:
```bash
PYTHONPATH=. .venv/bin/python -m src.cli assets backfill-captions --dry-run
```
Expected output: `[dry-run] Would caption N assets (est. cost ~$X)`. No writes, no Gemini calls.

- [ ] **Step 9.8: Full-suite regression check**

Run:
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```
Expected: 801 passing, 48 skipped, 0 failures.

- [ ] **Step 9.9: Commit**

```bash
git add src/assets/database.py src/assets/ingest.py src/cli.py tests/test_ingest_backfill_captions.py
git commit -m "$(cat <<'EOF'
feat(cli): assets backfill-captions — idempotent NULL-only caption fill

Adds AssetIngestor.backfill_captions + AssetDatabase.update_asset_captions
+ the CLI entry point. Processes assets in created_at order, skips rows
that already have a caption, tolerates per-asset failures, supports
--dry-run for cost estimation, and UPDATEs guard `WHERE caption_text IS
NULL` for defense-in-depth.

Invariant #1 honored end-to-end: never overwrites an existing caption,
never mutates any other column.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: Documentation — ADR + ARCHITECTURE.md

**Files:**
- Create: `docs/adr/012-caption-hybrid-retrieval.md`
- Modify: `docs/ARCHITECTURE.md` — extend three sections
- Modify: `docs/adr/README.md` — add ADR-012 line

- [ ] **Step 10.1: Write the ADR**

Create `docs/adr/012-caption-hybrid-retrieval.md`:

```markdown
# ADR-012: Dense-Caption Hybrid Retrieval

**Status:** Accepted
**Date:** 2026-04-17

## Context

Alignment quality on unprepared briefs lags prepared briefs by ~18 L2 points
(Amazon UGC 82.0 vs Findies TryOn 63.7, 2026-04-15) because SigLIP retrieves
by visual similarity — when narration concepts don't match the clip's pixels,
retrieval fails and the library appears empty of the concept. Action-axis
grader scores (~72 prepared, ~58 unprepared) confirm the gap.

## Decision

Add a per-asset natural-language caption (1–2 sentences, generated by
Gemini 2.5 Flash at ingest time) plus a text embedding of that caption,
stored in two new nullable columns on `assets`. At retrieval time,
SigLIP visual search and caption-text search run in parallel and are
fused via Reciprocal Rank Fusion (k=60) inside `AssetSelector._fetch_candidates`.
Downstream scoring and judging are unchanged.

A new CLI `assets backfill-captions` backfills historical assets
idempotently. Two Settings fields (`enable_caption_retrieval`,
`caption_retrieval_k`) and `asset_captioner_model` are kill-switch /
tunables. All DB changes are strictly additive.

## Consequences

- New DB columns: `assets.caption_text TEXT`, `assets.caption_embedding vector(1152)` (both nullable).
- New IVFFlat index `idx_caption_emb` created once ≥200 rows carry a caption.
- Ingest gains ~2 s / asset (Gemini call); cost ~$0.0002 / asset.
- Backfill: ~$0.10 for ~500 assets, ~4 min with 5-thread pool.
- Retrieval: zero latency change when captions NULL; when populated, one extra pgvector cosine query per shot.
- Visual-only fallback on caption-search exceptions OR `enable_caption_retrieval=False`.

## Outcomes (to be filled in post-eval)

- Amazon UGC (prepared, L2=82 baseline): TBD (target: within ±1 pt)
- Findies TryOn (unprepared, L2=63.7 baseline): TBD (target: mid-70s)
- Judge per-axis deltas: TBD

## Alternatives Considered

- **Simple union, let VisionJudge rerank.** Doubles judge token cost; harder to observe. Rejected in favor of rank-fusion.
- **Weighted score fusion `α·visual + (1-α)·caption`.** Requires per-retriever score normalization and an α knob. Rejected as more tuning surface.
- **Video/clip embeddings (VideoPrism, V-JEPA).** Larger infra change (new model host, new column, full re-embed). Deferred; revisit only if captions under-deliver.

## References

- Spec: `docs/superpowers/specs/2026-04-17-dense-caption-hybrid-retrieval-design.md`
- Plan: `docs/superpowers/plans/2026-04-17-dense-caption-hybrid-retrieval.md`
- Related: [ADR-009](009-multi-vector-keyframe-embeddings.md), [ADR-010](010-shot-list-vision-judge-alignment.md)
```

- [ ] **Step 10.2: Update `docs/adr/README.md` to list ADR-012**

Find the table or list of ADRs and add a row for 012.

- [ ] **Step 10.3: Update `docs/ARCHITECTURE.md`**

Edit three sections:

1. **`### assets` or `### assets/database`**: add a line noting the new `caption_text TEXT` and `caption_embedding vector(1152)` columns and the `idx_caption_emb` IVFFlat index (≥200 rows gate).

2. **`### assets/ingest`**: add a bullet `Caption generation (opt-in via AssetCaptioner): 3 keyframes → Gemini 2.5 Flash → 1–2 sentence caption → SigLIP text embed → stored alongside content/style embeddings. Failure is logged and leaves caption NULL (ingest never aborts).`

3. **`### pipeline/asset_selector`**: add a paragraph `Hybrid caption retrieval (see ADR-012): when enable_caption_retrieval is True and the asset's caption columns are populated, _fetch_candidates runs a second search via database.search_by_caption_text and fuses the two ranked lists via reciprocal_rank_fusion(k=60). Visual-only fallback on exception or kill-switch. Zero behavior change when captions are NULL across the library.`

4. **New subsection `### assets/captioner (dense-caption retrieval)`**: path `src/assets/captioner.py`, status `Implemented (opt-in via enable_caption_retrieval)`, purpose description, cost, dependencies.

- [ ] **Step 10.4: Commit documentation**

```bash
git add docs/adr/012-caption-hybrid-retrieval.md docs/adr/README.md docs/ARCHITECTURE.md
git commit -m "$(cat <<'EOF'
docs: ADR-012 + ARCHITECTURE.md for dense-caption hybrid retrieval

Captures the decision, rationale, alternatives considered, and the
three AssetSelector / ingest / DB extensions. Outcomes section left
as TBD for post-eval fill-in.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Eval-harness validation (manual — outside automated CI)

This task is not a code change. It gates merge-to-production with empirical evidence.

- [ ] **Step 11.1: Run the migration and ingest a fresh asset to verify live ingest path**

```bash
PYTHONPATH=. .venv/bin/python -m src.cli assets ingest file assets/test_clips/sample.mp4
```
Expected: ingest succeeds, new asset row has non-NULL `caption_text`.

Verify:
```bash
psql "$DATABASE_URL" -c "SELECT id, caption_text FROM assets ORDER BY created_at DESC LIMIT 1;"
```

- [ ] **Step 11.2: Run backfill dry-run against the production library**

```bash
PYTHONPATH=. .venv/bin/python -m src.cli assets backfill-captions --dry-run
```
Expected: "Would caption N assets (est. cost ~$X)". Sanity-check N and X.

- [ ] **Step 11.3: Run the real backfill**

```bash
PYTHONPATH=. .venv/bin/python -m src.cli assets backfill-captions
```
Expected: ~4 min for ~500 assets. Cost matches dry-run estimate within 20%.

Verify:
```bash
psql "$DATABASE_URL" -c "SELECT COUNT(*) FILTER (WHERE caption_text IS NOT NULL) AS with_cap, COUNT(*) AS total FROM assets;"
```

- [ ] **Step 11.4: Re-run migrate() to create the caption IVFFlat index (now that rows are populated)**

```bash
PYTHONPATH=. .venv/bin/python -c "from src.assets.database import AssetDatabase; from src.config import settings; db = AssetDatabase(settings.database_url); db.migrate()"
```
Verify:
```bash
psql "$DATABASE_URL" -c "\\di idx_caption_emb"
```
Expected: index exists.

- [ ] **Step 11.5: Run the alignment eval harness against Amazon UGC brief**

```bash
PYTHONPATH=. .venv/bin/python -m eval.alignment.runner --brief amazon_ugc --tier aligned
```
Expected: L2 within ±1 pt of 82.0 baseline. Record the number.

- [ ] **Step 11.6: Run the alignment eval harness against Findies TryOn brief**

```bash
PYTHONPATH=. .venv/bin/python -m eval.alignment.runner --brief findies_tryon --tier aligned
```
Expected: L2 lifts from 63.7 baseline toward the mid-70s. Record the number and the per-axis (semantic/action/beat) breakdown.

- [ ] **Step 11.7: Fill in the Outcomes section of ADR-012**

Update `docs/adr/012-caption-hybrid-retrieval.md` Outcomes section with the two measured numbers and per-axis deltas. Commit:

```bash
git add docs/adr/012-caption-hybrid-retrieval.md
git commit -m "docs(adr-012): record Amazon UGC and Findies TryOn L2 deltas post-merge

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

- [ ] **Step 11.8: Go/no-go decision**

- If Amazon UGC moved more than 1 pt in either direction: **STOP.** Flip `enable_caption_retrieval=False`, investigate regression. Kill-switch makes this a settings change, no redeploy.
- If Findies TryOn did NOT move at least +5 pts: record observation, merge anyway (downside is zero — kill-switch protects production), open a follow-up task to investigate caption quality (prompt, keyframe selection, embedding choice).
- If both look good: this work is done. Open follow-up experiments per §13 of the spec (HyDE, multi-frame judge, video embeddings) under separate plans.

---

## Final verification checklist

After Task 10 (code + docs complete, Task 11 is empirical and done post-deploy):

- [ ] `PYTHONPATH=. .venv/bin/python -m pytest tests/ -q` → all green, ≥801 passing
- [ ] `git log --oneline main..HEAD` shows ~9 commits (one per task) with clear messages
- [ ] `grep -rn "row\[:19\]\|row\[19\]" src/assets/database.py` → empty (no stale slices)
- [ ] `grep -rn "TODO\|TBD\|FIXME" src/pipeline/hybrid_retrieval.py src/assets/captioner.py` → empty
- [ ] `docs/adr/012-caption-hybrid-retrieval.md` exists and referenced from `docs/adr/README.md`
- [ ] `docs/ARCHITECTURE.md` updated in the 3 sections + new captioner subsection

---

## Out-of-scope reminders (do NOT implement in this plan)

- HyDE-style hypothetical caption generation for shot queries
- Multi-frame VisionJudge input (3 keyframes per candidate)
- Video/clip embeddings (VideoPrism, V-JEPA) as a third retrieval column
- Re-captioning logic for model-version bumps
- Character-filtered caption search (caption path currently visual-only for character-filtered queries; see Task 8.3 explicit scope limit)

Each is listed in spec §13 as a future experiment, separately planned.
