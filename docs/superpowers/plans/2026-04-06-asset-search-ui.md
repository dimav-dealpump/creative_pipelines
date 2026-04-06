# Asset Search UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dedicated Asset Search page to the Streamlit UI with score-returning semantic search, and upgrade the library tab with video previews.

**Architecture:** New `search_by_content_with_scores()` DB method returns `(AssetRecord, float)` tuples. New `search.py` view renders results as video + score cards. Existing library tab gets `st.video()` in search result expanders.

**Tech Stack:** Streamlit, pgvector (cosine distance `<=>`), PostgreSQL, pytest

---

## File Structure

| File | Responsibility |
|------|---------------|
| `src/assets/database.py` | Add `search_by_content_with_scores()` — score-returning variant of existing search |
| `src/ui/pipeline_runner.py` | Add `search_assets_with_scores()` — wraps DB method for UI |
| `src/ui/views/search.py` | **New** — dedicated search page with score display and video players |
| `src/ui/views/library.py` | Add `st.video()` to search result expanders |
| `src/ui/app.py` | Add "Asset Search" to sidebar navigation |
| `tests/test_database.py` | Test `search_by_content_with_scores()` |

---

### Task 1: Score-Returning Database Search

**Files:**
- Modify: `src/assets/database.py:800-844`
- Test: `tests/test_database.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_database.py` after the existing `test_search_by_content_duration_filter` test (around line 456):

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_database.py::test_search_by_content_with_scores -v`
Expected: FAIL with `AttributeError: 'AssetDatabase' object has no attribute 'search_by_content_with_scores'`

- [ ] **Step 3: Implement `search_by_content_with_scores()`**

Add this method to `AssetDatabase` in `src/assets/database.py`, right after `search_by_content()` (after line 844):

```python
    def search_by_content_with_scores(
        self,
        embedding: np.ndarray,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[AssetRecord, float]]:
        """Search assets by content embedding, returning (asset, similarity_score) pairs.

        Score is ``1 - cosine_distance``, range [0, 1].  Results ordered
        descending by score (best match first).
        """
        where_clauses = ["content_embedding IS NOT NULL"]
        params: list[Any] = []

        if filters:
            if "scene_type" in filters:
                where_clauses.append("scene_type = %s")
                params.append(filters["scene_type"])
            if "tags" in filters:
                where_clauses.append("tags && %s")
                params.append(filters["tags"])
            if "min_duration" in filters:
                where_clauses.append("duration_seconds >= %s")
                params.append(filters["min_duration"])
            if "max_duration" in filters:
                where_clauses.append("duration_seconds <= %s")
                params.append(filters["max_duration"])

        where_sql = " AND ".join(where_clauses)
        # Pass embedding three times: score computation, ORDER BY, and LIMIT
        params.extend([embedding, embedding, limit])

        sql = (
            f"SELECT {self._ASSET_COLS}, 1 - (content_embedding <=> %s) AS score "
            f"FROM assets "
            f"WHERE {where_sql} "
            "ORDER BY content_embedding <=> %s ASC "
            "LIMIT %s;"
        )

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            results = []
            for row in cur.fetchall():
                # row has _ASSET_COLS (19 columns) + score (1 column) = 20 total
                asset = self._row_to_asset(row[:19])
                score = float(row[19])
                results.append((asset, score))
            return results
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_database.py::test_search_by_content_with_scores -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/assets/database.py tests/test_database.py
git commit -m "feat: add search_by_content_with_scores to AssetDatabase"
```

---

### Task 2: PipelineRunner Wrapper

**Files:**
- Modify: `src/ui/pipeline_runner.py:469-478`

- [ ] **Step 1: Add `search_assets_with_scores()` to `PipelineRunner`**

Add this method right after `search_assets()` (after line 478) in `src/ui/pipeline_runner.py`:

```python
    def search_assets_with_scores(
        self,
        query: str,
        tags: list[str] | None = None,
        limit: int = 30,
    ) -> list[tuple[AssetRecord, float]]:
        """Semantic search returning (asset, content_score) pairs."""
        embedding = self.embedding_service.embed_text(query)
        filters = {"tags": tags} if tags else None
        return self.database.search_by_content_with_scores(
            embedding, limit=limit, filters=filters,
        )
```

- [ ] **Step 2: Run existing tests to verify nothing breaks**

Run: `pytest tests/ -v --timeout=30 -x`
Expected: All existing tests PASS

- [ ] **Step 3: Commit**

```bash
git add src/ui/pipeline_runner.py
git commit -m "feat: add search_assets_with_scores to PipelineRunner"
```

---

### Task 3: Dedicated Asset Search Page

**Files:**
- Create: `src/ui/views/search.py`
- Modify: `src/ui/app.py:76-78` and `127-132`

- [ ] **Step 1: Create `src/ui/views/search.py`**

```python
"""Asset Search page — semantic search with scores and video previews."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.pipeline_runner import PipelineRunner


def _get_runner() -> PipelineRunner:
    return st.session_state["pipeline_runner"]


def _score_color(score: float) -> str:
    """Return a color string based on similarity score thresholds."""
    if score >= 0.7:
        return "green"
    if score >= 0.4:
        return "orange"
    return "red"


def render_search_page() -> None:
    """Main entry point for the Asset Search page."""
    st.title("Asset Search")
    st.caption("Search ingested assets by text query. Results ranked by content similarity.")

    runner = _get_runner()

    # --- Search controls ---
    query = st.text_input(
        "Search query",
        key="search_query",
        placeholder="e.g. person walking on beach at sunset",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        result_count = st.select_slider(
            "Results", options=[10, 20, 30, 50], value=30, key="search_result_count",
        )
    with col2:
        tags_input = st.text_input(
            "Tags filter (optional)", key="search_tags", placeholder="fashion,beauty",
        )

    tags = [t.strip() for t in tags_input.split(",") if t.strip()] if tags_input else None

    if not st.button("Search", key="search_btn") and "search_results" not in st.session_state:
        return

    if not query.strip():
        st.warning("Enter a search query.")
        return

    # --- Execute search ---
    with st.spinner("Searching..."):
        try:
            results = runner.search_assets_with_scores(
                query.strip(), tags=tags, limit=result_count,
            )
        except Exception as e:
            st.error(f"Search failed: {e}")
            return

    st.session_state["search_results"] = results

    if not results:
        st.info("No matching assets found.")
        return

    st.markdown(f"**{len(results)} results** for: _{query.strip()}_")
    st.markdown("---")

    # --- Render results ---
    for i, (asset, score) in enumerate(results):
        color = _score_color(score)
        col_video, col_info = st.columns([1, 1])

        with col_video:
            video_path = Path(asset.file_path)
            if video_path.exists():
                st.video(str(video_path))
            else:
                st.warning(f"File not found: {asset.file_path}")

        with col_info:
            st.markdown(
                f"### :{color}[{score:.3f}]",
            )
            st.write(f"**{asset.filename}**")
            st.write(f"Duration: {asset.duration_seconds or 0:.1f}s")
            st.write(
                f"Resolution: {asset.resolution_w}x{asset.resolution_h}"
            )
            tags_display = ", ".join(asset.tags) if asset.tags else "none"
            st.write(f"Tags: {tags_display}")

        if i < len(results) - 1:
            st.markdown("---")
```

- [ ] **Step 2: Add "Asset Search" to sidebar navigation in `src/ui/app.py`**

In `src/ui/app.py`, change line 77 from:

```python
    page = st.sidebar.radio(
        "Navigation", ["Generate Ad", "Asset Library"], label_visibility="collapsed",
    )
```

to:

```python
    page = st.sidebar.radio(
        "Navigation", ["Generate Ad", "Asset Library", "Asset Search"],
        label_visibility="collapsed",
    )
```

- [ ] **Step 3: Add the routing case in `src/ui/app.py`**

In `src/ui/app.py`, after the `elif page == "Asset Library":` block (after line 132), add:

```python
    elif page == "Asset Search":
        from src.ui.views.search import render_search_page
        render_search_page()
```

- [ ] **Step 4: Run the app manually to verify**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && streamlit run src/ui/app.py`
Expected: "Asset Search" appears in sidebar, clicking it shows the search page with query input, slider, and search button.

- [ ] **Step 5: Commit**

```bash
git add src/ui/views/search.py src/ui/app.py
git commit -m "feat: add dedicated Asset Search page with score display"
```

---

### Task 4: Library Tab Video Previews

**Files:**
- Modify: `src/ui/views/library.py:61-80`

- [ ] **Step 1: Add `st.video()` to search result expanders**

In `src/ui/views/library.py`, modify the expander content inside the `for asset in assets:` loop. The current code at lines 67-80 is:

```python
        with st.expander(header):
            col_a, col_b = st.columns(2)
            with col_a:
                st.write(f"**Scene type:** {asset.scene_type or 'N/A'}")
                st.write(f"**Duration:** {asset.duration_seconds or 0:.1f}s")
                st.write(f"**Resolution:** {asset.resolution_w}x{asset.resolution_h}")
            with col_b:
                st.write(f"**Source video:** {asset.source_video_id or 'N/A'}")
                if asset.start_sec is not None:
                    st.write(
                        f"**Timestamps:** {asset.start_sec:.1f}s – "
                        f"{asset.end_sec:.1f}s"
                    )
                st.write(f"**Tags:** {tags_display}")
```

Replace with:

```python
        with st.expander(header):
            if search_query:
                video_path = Path(asset.file_path)
                if video_path.exists():
                    st.video(str(video_path))
            col_a, col_b = st.columns(2)
            with col_a:
                st.write(f"**Scene type:** {asset.scene_type or 'N/A'}")
                st.write(f"**Duration:** {asset.duration_seconds or 0:.1f}s")
                st.write(f"**Resolution:** {asset.resolution_w}x{asset.resolution_h}")
            with col_b:
                st.write(f"**Source video:** {asset.source_video_id or 'N/A'}")
                if asset.start_sec is not None:
                    st.write(
                        f"**Timestamps:** {asset.start_sec:.1f}s – "
                        f"{asset.end_sec:.1f}s"
                    )
                st.write(f"**Tags:** {tags_display}")
```

- [ ] **Step 2: Add `Path` import at top of file**

In `src/ui/views/library.py`, the `Path` import already exists on line 7 (`from pathlib import Path`). No change needed.

- [ ] **Step 3: Run the app manually to verify**

Run: `cd /Users/Dmytro/PycharmProjects/creative_pipeline && streamlit run src/ui/app.py`
Expected: In Asset Library > Scene Clips, searching shows video player inside each expander. Browsing (no search) still shows text-only expanders.

- [ ] **Step 4: Commit**

```bash
git add src/ui/views/library.py
git commit -m "feat: add video previews to library search results"
```

---

### Task 5: Run Full Test Suite

**Files:**
- None (verification only)

- [ ] **Step 1: Run all tests**

Run: `pytest tests/ -v --timeout=30`
Expected: All tests PASS (existing + new `test_search_by_content_with_scores`)

- [ ] **Step 2: Verify no import errors**

Run: `python -c "from src.ui.views.search import render_search_page; print('OK')"`
Expected: `OK`
