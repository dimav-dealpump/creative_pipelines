# Optional Tag Filtering for Asset Selection

## Goal

Allow users to optionally filter asset candidates by tags during video generation, improving precision without breaking the pipeline when too few assets match.

## Context

The project already has tag infrastructure:
- 15 auto-tags assigned during ingestion via SigLIP similarity (`AUTO_TAG_DESCRIPTIONS` in `src/assets/ingest.py`)
- `tags TEXT[]` column on the `assets` table
- `search_by_content()` supports `filters={"tags": [...]}` via PostgreSQL `&&` overlap operator
- `list_tags()` and `list_tags_with_counts()` exist in `AssetDatabase`

However, the asset selector (`src/pipeline/asset_selector.py`) never passes tag filters to the database. Tags are stored but unused during selection.

## Design

### User interface

New optional CLI flag: `--tags fashion,beauty,lifestyle_outdoor`

- Comma-separated list of tag strings (whitespace stripped, empty strings filtered)
- No tags = no filtering (current behavior, zero changes)
- Tags apply to all segments uniformly
- Tag matching uses OR semantics — an asset matches if it has **any** of the provided tags (PostgreSQL `&&` overlap operator)

### Data flow

```
CLI --tags → CreativeBrief.tags → StyleConfig.tags → AssetSelector._select_for_segment()
```

### Soft fallback behavior

When tags are provided, `_select_for_segment` does:

1. Search with tag filter: `database.search_by_content(embedding, limit, filters={"tags": tags})`
2. Count unique asset IDs in the merged candidate pool for that segment
3. If unique candidates >= `MIN_TAG_CANDIDATES` (module-level constant, default: 10) → use filtered results
4. If unique candidates < `MIN_TAG_CANDIDATES` → log warning, re-search without filter, use unfiltered results

This ensures the pipeline never fails due to tag filtering.

### Changes by file

**`src/pipeline/brief_processor.py`**
- Add `tags: list[str] = field(default_factory=list)` to `CreativeBrief`
- Add `tags: list[str] = field(default_factory=list)` to `StyleConfig`
- In `BriefProcessor.process()`: pass `tags=brief.tags` when constructing `StyleConfig`

**`src/pipeline/asset_selector.py`**
- Add `MIN_TAG_CANDIDATES = 3` module-level constant
- `_select_for_segment()` accepts tags, searches with `filters={"tags": tags}` when non-empty, implements soft fallback
- `_select_average()` has its own inline `search_by_content()` calls (does NOT use `_select_for_segment`) — these also need the tag filter + fallback logic. Extract a helper `_fetch_candidates()` to avoid duplicating fallback logic.
- `select()` and all anchor mode methods pass tags through from `style_config.tags`

**`src/cli.py`**
- Add `--tags` argument to generate parser (comma-separated string)
- Parse with `[t.strip() for t in raw.split(",") if t.strip()]` to handle whitespace and empty strings
- Pass to `CreativeBrief(tags=...)`

**Tests**
- Tags flow through CreativeBrief → StyleConfig → AssetSelector
- Filtered search is called when tags provided
- Fallback triggers when too few filtered results
- No tags = no filter (backward compatible)

## Out of scope (future work)

**Tag standardization:** The current 15 auto-tags in `AUTO_TAG_DESCRIPTIONS` are free-form strings. As the library grows, we need a canonical tag registry (dict or enum) to prevent semantic duplicates like "fashion" vs "fashion_style" vs "clothing". This should include:
- A defined set of valid tags
- Validation during ingestion
- Migration tooling for existing assets

This is tracked as a future improvement, not part of this change.
