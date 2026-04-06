# Asset Search UI — Design Spec

**Date:** 2026-04-06  
**Status:** Implemented

**Problem:** There's no way to visually inspect embedding quality. The existing library search shows text-only results with no scores. When asset selection in generated videos is poor, there's no tool to diagnose whether the embeddings or the selection logic is at fault.

## Goals

1. Add a dedicated "Asset Search" page to the Streamlit UI for embedding quality inspection.
2. Upgrade the existing library Scene Clips tab with inline video previews.
3. Surface cosine similarity scores alongside results so users can evaluate match quality.

## Non-Goals

- Style re-ranking or style score display.
- Keyframe-level drill-down per result.
- Changes to the generate pipeline's search or selection logic.
- CLI changes.

---

## 1. Backend: Score-Returning Search

### `AssetDatabase.search_by_content_with_scores()`

New method in `database.py`. Same logic as `search_by_content()` but the SQL SELECT includes the similarity score:

```python
def search_by_content_with_scores(
    self,
    embedding: np.ndarray,
    limit: int = 10,
    filters: dict[str, Any] | None = None,
) -> list[tuple[AssetRecord, float]]:
    """Search assets by content embedding, returning (asset, similarity_score) pairs.

    Score is 1 - cosine_distance, range [0, 1]. Results ordered descending by score.
    """
```

SQL change: add `1 - (content_embedding <=> %s) AS score` to the SELECT, pass the embedding param twice (once for score column, once for ORDER BY). Return `list[tuple[AssetRecord, float]]`.

The existing `search_by_content()` stays unchanged — no breaking changes.

### `PipelineRunner.search_assets_with_scores()`

New method in `pipeline_runner.py`:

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

---

## 2. Library Tab Upgrade (Scene Clips)

Minimal change to `_render_scene_clips_tab()` in `library.py`:

When displaying search results (i.e., `search_query` is non-empty), show `st.video(asset.file_path)` inside each expander alongside existing metadata. No score display here — keep it simple for the library browsing use case.

Only add video player for search results, not for paginated browse (to avoid loading 20 videos on page load).

---

## 3. New "Asset Search" Page

### File: `src/ui/views/search.py`

New view module: `render_search_page()`.

### Layout

**Top section — search controls:**
- `st.text_input()` for search query (placeholder: "e.g. person walking on beach at sunset")
- `st.select_slider()` for result count: options `[10, 20, 30, 50]`, default 30
- `st.text_input()` for tags filter (optional, comma-separated)
- `st.button("Search")`

**Results section — scored list:**

For each result, display in a `st.container()` with columns:

| Column 1 (video) | Column 2 (score + metadata) |
|---|---|
| `st.video(asset.file_path)` | **Score:** 0.847 (large, colored) |
| | Filename, duration, resolution |
| | Tags |

Score display:
- Show as percentage-style: `0.847` formatted to 3 decimal places
- Color coding via `st.metric()` or manual markdown: green (>0.7), yellow (0.4–0.7), red (<0.4) — gives quick visual sense of match quality

Results are ordered descending by content score (best match first).

### Navigation

Add "Asset Search" to the sidebar radio in `app.py`:

```python
page = st.sidebar.radio(
    "Navigation",
    ["Generate Ad", "Asset Library", "Asset Search"],
    label_visibility="collapsed",
)
```

Route to `render_search_page()` when selected. The search page does NOT need the pipeline settings sidebar (voice, platform, etc.) but they can remain visible — no harm.

---

## Files Changed

| File | Change |
|------|--------|
| `src/assets/database.py` | Add `search_by_content_with_scores()` |
| `src/ui/pipeline_runner.py` | Add `search_assets_with_scores()` |
| `src/ui/views/library.py` | Add `st.video()` in search result expanders |
| `src/ui/views/search.py` | **New file** — dedicated search page |
| `src/ui/app.py` | Add "Asset Search" to sidebar navigation |
| `tests/test_database.py` | Test `search_by_content_with_scores()` returns scores |

---

## Testing

1. **Unit test for `search_by_content_with_scores()`** — mock DB with known embeddings, verify scores are returned as floats in [0, 1], results ordered descending.
2. **Manual UI test** — search for known content, verify videos display, scores look reasonable, color coding works.
