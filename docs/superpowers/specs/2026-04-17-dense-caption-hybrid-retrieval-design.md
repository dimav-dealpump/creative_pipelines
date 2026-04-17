# Dense-Caption Hybrid Retrieval — Design Spec

**Status:** Draft
**Date:** 2026-04-17
**Owner:** dmitriy.vorotov@gmail.com
**Related:** ADR-009 (multi-vector keyframe embeddings), ADR-010 (shot-list + vision-judge alignment), `project_library_specific_quality.md` (library-bound failures)

## 1. Problem

Voiceover↔video alignment on unprepared briefs lags prepared briefs by ~18 L2 points (Amazon UGC 82.0 vs Findies TryOn 63.7 with the same pipeline, 2026-04-15). The root cause is **library concept coverage**, not the shot planner or vision judge: SigLIP retrieves by visual similarity to the keyframe, so when the narration says "virtual try-on" but the library's matching clip is tagged as "woman at mirror with phone," the two never connect. Action-axis grader scores (~72 on good briefs, ~58 on bad) confirm the same gap.

Every asset currently has exactly one retrieval signal: a 1152-d SigLIP image embedding of its primary keyframe. A second, orthogonal signal — what the clip semantically depicts, written in words — would let narration concepts reach clips the visual embedding cannot.

## 2. Goal and non-goals

**Goal.** Add an LLM-generated caption per asset as a second retrieval signal, fused with the existing visual retrieval via Reciprocal Rank Fusion. Measured target: lift Findies TryOn L2 from 63.7 toward the mid-70s while holding Amazon UGC L2 within ±1 pt of the 82.0 baseline.

**Explicit non-goals for this iteration.**
- Replacing SigLIP retrieval. The visual embedding stays; captions are additive.
- Re-captioning when the captioner model version changes. One-time index.
- HyDE-style hypothetical caption for shot queries. Noted as a future experiment.
- Multi-frame VisionJudge input. Trivially stackable later, separate change.
- Video/clip embeddings (VideoPrism, V-JEPA). Larger infra change, wait for this feature's impact measurement first.

## 3. Invariants

These MUST hold through the whole rollout; violations block merge.

1. **DB changes are strictly additive.** New columns are nullable. No existing column is renamed, dropped, or overwritten. No row is ever deleted. Backfill UPDATEs only where the new column is NULL. *(Memory: `feedback_db_non_destructive.md`.)*
2. **Visual-only fallback is always available.** If the caption column is absent, empty, or the caption search raises, retrieval falls back to visual-only and logs a WARNING once. Production never loses retrieval because captions break.
3. **Zero-regression floor on pre-backfill state.** Before `backfill-captions` runs, every caption column is NULL for existing assets → caption search returns [] → RRF reduces to the visual ranking. End-to-end behavior is byte-identical to today. A test pins this.
4. **Kill-switch at the settings layer.** `enable_caption_retrieval: bool` in settings. Flip to `False` → hybrid path short-circuits, behavior reverts without redeploy.
5. **Cost is bounded and observable.** Captioner exposes `total_cost_usd`; backfill logs per-batch cost; single-asset captions are ~$0.0002 at Gemini 2.5 Flash pricing.

## 4. Architecture

```
Ingest (per asset, one-shot):
  keyframes (3 at 15/50/85%)  ──►  Gemini 2.5 Flash (asset_captioner.md)
                                              │
                                              ▼
                                      caption_text (1–2 sentences)
                                              │
                                              ▼
                           EmbeddingService.embed_text()  (SigLIP 2 text tower)
                                              │
                                              ▼
                                    caption_embedding (1152d)

DB assets table (two new columns, both NULLABLE, both added idempotently in migrate()):
  caption_text       TEXT
  caption_embedding  vector(1152)

Retrieval (unified splice at AssetSelector._fetch_candidates()):

      visual_queries  ──► embed_text(q)  (called once; same vector used twice)
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
      search_by_content            search_by_caption_text
      (existing SigLIP image        (NEW: queries caption_embedding;
       embedding column)             filters WHERE caption_embedding IS NOT NULL)
               │                               │
               ▼                               ▼
            top-K ranked list              top-K ranked list
               │                               │
               └──────────── RRF(k=60) ────────┘
                               │
                               ▼
                   fused top-K (same size as input limit)
                               │
                               ▼
               Downstream scoring unchanged:
               - FAST tier: composite (content + style + duration + variety)
               - ALIGNED tier: VisionJudge rerank
```

**Key property.** SigLIP 2 has a shared vision-text embedding space (dim 1152), so the same `embed_text(query)` vector compares meaningfully against BOTH `content_embedding` (image side) and `caption_embedding` (text side). One embed call, two cosine searches.

**FAST-tier safety.** FAST has no VisionJudge to filter weak candidates, so a bad caption could poison the pool. Mitigations: (a) caption top-K is capped at the same size as visual top-K, (b) RRF doesn't replace the composite score, it feeds into `content_score` — `style_score`, duration fit, and variety penalty remain intact, (c) the kill-switch can disable caption retrieval at the FAST path alone if a regression appears.

## 5. Data model

### 5.1 Schema changes

Applied inside `AssetDatabase.migrate()` using the existing additive `information_schema.columns` idempotent pattern. No separate migration file — the project convention is on-demand migrations.

```sql
-- Idempotent; safe to run repeatedly.
ALTER TABLE assets ADD COLUMN IF NOT EXISTS caption_text TEXT;
ALTER TABLE assets ADD COLUMN IF NOT EXISTS caption_embedding vector(1152);

CREATE INDEX IF NOT EXISTS idx_assets_caption_embedding
  ON assets USING ivfflat (caption_embedding vector_cosine_ops)
  WITH (lists = 100);
```

Both columns are nullable. Index mirrors `idx_assets_content_embedding` (same distance metric, same `lists=100`). The existing SigLIP and style-embedding columns are untouched.

### 5.2 Nullability semantics

- `caption_text IS NULL AND caption_embedding IS NULL` → not yet indexed; caption search skips the row.
- `caption_text IS NOT NULL AND caption_embedding IS NULL` → partial failure during ingest (captioner succeeded, embedder failed). Backfill retries.
- `caption_text IS NULL AND caption_embedding IS NOT NULL` → disallowed. Always write both or neither.

### 5.3 Backfill scope

Only rows where `caption_text IS NULL AND caption_embedding IS NULL`. Rows with non-NULL captions are **never** touched by any feature flow. Explicit re-captioning is out of scope; if needed later, a separate new column pattern is the way.

## 6. Caption generation

### 6.1 Prompt

New file: `prompts/asset_captioner.md`.

```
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

### 6.2 `AssetCaptioner` module

New file: `src/assets/captioner.py`. Thin class, no retrieval logic.

- Constructor accepts `genai_client` (reused) and optional `model` (default `"gemini-2.5-flash"`).
- Loads `prompts/asset_captioner.md` at construction.
- `caption_asset(keyframes: list[PIL.Image.Image], metadata: dict) -> str` → raw caption string.
  - `keyframes`: 3 PIL Images (start / middle / end), already extracted during ingest. See §7.
  - `metadata`: `{"scene_type": str, "tags": list[str], "duration_sec": float}` passed as a JSON text part.
  - `temperature=0.0` for determinism.
  - Wrapped in `gemini_retry.call_with_retry` (5 attempts, 2/4/8/16/32s backoff).
  - Accumulates `total_cost_usd` (thread-safe via `threading.Lock`).
  - Raises `json.JSONDecodeError` on malformed response (hard failure; caller logs + leaves row NULL).

### 6.3 Keyframe selection

Three timestamps: `duration * [0.15, 0.50, 0.85]`. Reuses `src/assets/embeddings.py::extract_frames()` which already produces PIL Images during ingest — no extra ffmpeg work.

### 6.4 Cost and latency

- ~$0.0002 per asset at Gemini 2.5 Flash pricing (3 images + ~200 tokens in, ~40 tokens out).
- One call per asset at ingest → negligible ingest latency overhead (~2s).
- Full backfill of ~500 assets: ≈ $0.10, ≈ 17 min single-threaded, ≈ 4 min with a 5-thread pool.

## 7. Ingest wiring

### 7.1 Splice point

`src/assets/ingest.py::ingest_file()` around line 381 (after `embed_asset_full()`, before `insert_asset()` at line 406). Same splice is duplicated in `ingest_from_drive()` and `ingest_precut_clips()`.

Shape:

```python
# After embedding (existing):
embeddings = embed_asset_full(video_path, keyframes)

# NEW block — 4 lines:
cap_frames = select_caption_keyframes(keyframes)   # 3 images @ 15/50/85%
caption = captioner.caption_asset(cap_frames, metadata)
caption_embedding = embedding_service.embed_text(caption)
# (caption_text, caption_embedding are both None on failure; see 7.2)

# Existing, extended signature:
insert_asset(
    ...,
    content_embedding=embeddings.content,
    style_embedding=embeddings.style,
    caption_text=caption,
    caption_embedding=caption_embedding,
)
```

### 7.2 Failure handling at ingest

If `captioner.caption_asset` raises after all retries exhausted, or the response is malformed: log ERROR with asset id + source video path, set `caption_text=None, caption_embedding=None`, and proceed with asset insertion. The asset is indexed by visual only; `backfill-captions` can retry later.

If `embed_text(caption)` raises (rare — SigLIP is in-process), same behavior: caption is dropped for this ingest cycle, logged, row stays NULL on both columns.

### 7.3 `insert_asset` signature

`src/assets/database.py::insert_asset` gains two kwargs:

```python
def insert_asset(
    self,
    ...,
    caption_text: str | None = None,
    caption_embedding: list[float] | None = None,
) -> UUID:
```

Default None preserves backward compatibility with any other callers.

## 8. Retrieval wiring

### 8.1 New DB methods

`src/assets/database.py`:

```python
def search_by_caption_text(
    self,
    embedding: list[float],
    limit: int,
    filters: dict | None = None,
) -> list[AssetRecord]: ...

def search_by_caption_text_with_scores(
    self,
    embedding: list[float],
    limit: int,
    filters: dict | None = None,
) -> list[tuple[AssetRecord, float]]: ...
```

Behavior mirrors `search_by_content` / `search_by_content_with_scores` exactly, except:
- Queries `caption_embedding` column instead of `content_embedding`.
- `WHERE caption_embedding IS NOT NULL` clause so NULL rows are invisible.
- Same filter surface (`scene_type`, `tags`, `min_duration`, `max_duration`).
- Same cosine distance metric, same index.

### 8.2 RRF helper

New file: `src/pipeline/hybrid_retrieval.py`.

```python
def reciprocal_rank_fusion(
    visual_results: list[AssetRecord],
    caption_results: list[AssetRecord],
    k: int = 60,
) -> list[AssetRecord]:
    """Reciprocal Rank Fusion of two ranked candidate lists.

    For each asset `a` appearing in either list at rank `r` (1-indexed),
    its RRF score contribution from that list is 1 / (k + r). An asset's
    total RRF score is the sum of contributions across the two lists.
    The returned list is sorted by total RRF score, descending.

    Assets present in only one list still receive that list's contribution;
    assets present in both are naturally boosted.

    k=60 is the IR-literature default. No tuning in scope for this iteration.
    """
```

Pure function. No I/O, no DB, no LLM. Trivially unit-testable.

### 8.3 AssetSelector change point

`src/pipeline/asset_selector.py::_fetch_candidates` is the single funnel — both FAST (per-segment) and ALIGNED (per-shot via `_prepare_shot_data`) flow through it.

Shape (pseudocode; the actual change preserves the existing inline tag-fallback block intact — the new code wraps around it rather than replacing it):

```python
def _fetch_candidates(self, query_embedding, database, limit, tags):
    # 1. EXISTING visual search path (signatures and filters unchanged).
    visual = database.search_by_content(query_embedding, limit, filters={...})
    # ...existing tag-fallback soft-filter block stays HERE, unchanged, applied to `visual`...

    if not settings.enable_caption_retrieval:
        return visual

    # 2. NEW caption search with safe fallback on any error:
    try:
        caption = database.search_by_caption_text(query_embedding, limit, filters={...})
    except Exception as e:
        logger.warning("caption retrieval failed, falling back to visual-only: %s", e)
        return visual

    # 3. Apply the same existing tag-fallback logic to `caption` so both inputs
    #    to RRF have identical filter semantics.

    # 4. Fuse and cap at `limit` so callers see an unchanged output size.
    return reciprocal_rank_fusion(visual, caption, k=settings.caption_retrieval_k)[:limit]
```

Downstream scoring code (composite in FAST, `_prepare_shot_data` + VisionJudge in ALIGNED) is **untouched**. Limit in, limit out.

### 8.4 New settings (`src/config.py`)

```python
enable_caption_retrieval: bool = True      # kill-switch
caption_retrieval_k: int = 60              # RRF constant
```

Env vars `ENABLE_CAPTION_RETRIEVAL`, `CAPTION_RETRIEVAL_K` following the existing settings convention.

No new per-shot or per-tier settings. Caption search uses the existing `retrieval_top_k` as its limit, matching the visual search.

## 9. Backfill CLI

### 9.1 Command

`python -m src.cli assets backfill-captions [--limit N] [--batch-size B] [--dry-run] [--verbose]`

### 9.2 Behavior

1. `SELECT id, file_path FROM assets WHERE caption_text IS NULL AND caption_embedding IS NULL ORDER BY created_at`.
2. If `--limit N`, process only the first N; useful for progressive rollout.
3. Batch in groups of `--batch-size` (default 50). Per batch:
   - For each asset, extract 3 keyframes at timestamps `duration * [0.15, 0.50, 0.85]` via `src/pipeline/keyframe_cache.py::extract_keyframe` — the same mtime-aware mechanism VisionJudge uses. The cache persists under `/tmp/creative_pipeline_keyframe_cache/`, so re-runs of backfill reuse extracted JPEGs without re-invoking ffmpeg.
   - Load the extracted JPEGs as PIL Images for the captioner.
   - Run `captioner.caption_asset` + `embedding_service.embed_text`.
   - `UPDATE assets SET caption_text = $1, caption_embedding = $2 WHERE id = $3 AND caption_text IS NULL` — the WHERE guard is belt-and-braces protection against race conditions; forbids overwrite.
4. Structured log per batch: count processed, count succeeded, count failed, cumulative cost.
5. Per-asset failure: log ERROR, skip (leaves NULL), continue. Never abort the run.
6. `--dry-run`: print count of NULL rows + estimated cost; no LLM calls, no UPDATEs.
7. Progress bar via `tqdm`.

### 9.3 Idempotency

Re-running the command only touches NULL rows. Previous successful captions are never overwritten. Interrupted runs resume cleanly from where they stopped (the next iteration's SELECT skips already-filled rows).

### 9.4 Parallelism

Start single-threaded. If runtime becomes annoying, add a `ThreadPoolExecutor` (5 workers — match existing VisionJudge concurrency cap). Keep cost tracking thread-safe via the captioner's existing `_cost_lock`.

## 10. Testing strategy

Follows the superpowers `test-driven-development` skill: failing test first per layer, then implementation. All tests run on host venv pytest per `feedback_test_execution.md`.

### 10.1 Unit tests (no DB, no network)

**`tests/test_hybrid_retrieval.py`** (new):
- `test_rrf_single_list_returns_original_order`
- `test_rrf_union_includes_assets_from_both_lists`
- `test_rrf_overlap_boosts_shared_asset_above_either_alone`
- `test_rrf_empty_caption_list_reduces_to_visual_ranking` (zero-regression floor)
- `test_rrf_empty_both_returns_empty`
- `test_rrf_k_parameter_effect` (sanity: larger k compresses rank differences)
- `test_rrf_preserves_deterministic_order_on_ties`

**`tests/test_asset_captioner.py`** (new, mocked Gemini client):
- `test_caption_asset_passes_all_keyframes_as_image_parts`
- `test_caption_asset_includes_metadata_in_prompt`
- `test_caption_asset_parses_valid_json_response`
- `test_caption_asset_raises_on_malformed_json`
- `test_caption_asset_accumulates_cost_across_calls`
- `test_caption_asset_propagates_retry_exhaustion`
- `test_caption_asset_uses_temperature_zero`

### 10.2 DB integration tests (testcontainers Postgres, no external API)

**`tests/test_database.py`** (extend):
- `test_migrate_adds_caption_columns_idempotent` — run migrate twice, no-op the second time.
- `test_migrate_preserves_existing_caption_rows` — seed a row with non-NULL caption, run migrate, confirm unchanged (invariant #1).
- `test_search_by_caption_text_skips_null_caption_rows`
- `test_search_by_caption_text_respects_tag_filter`
- `test_search_by_caption_text_respects_duration_filter`
- `test_search_by_caption_text_with_scores_returns_cosine_similarity`
- `test_insert_asset_accepts_nullable_caption_fields`
- `test_insert_asset_stores_non_null_caption_fields`

### 10.3 Selector integration tests

**`tests/test_asset_selector.py`** (extend, FAST tier):
- `test_fetch_candidates_uses_rrf_when_captions_present`
- `test_fetch_candidates_falls_back_to_visual_when_caption_search_raises`
- `test_fetch_candidates_respects_kill_switch_flag`
- `test_fetch_candidates_unchanged_when_all_captions_null` (zero-regression floor, invariant #3)

**`tests/pipeline/test_asset_selector_per_shot.py`** (extend, ALIGNED tier):
- `test_prepare_shot_data_passes_rrf_fused_candidates_to_judge`
- `test_prepare_shot_data_unchanged_when_all_captions_null`

### 10.4 Backfill tests

**`tests/test_ingest_backfill_captions.py`** (new):
- `test_backfill_captions_only_touches_null_rows` (invariant #1 verification)
- `test_backfill_captions_is_idempotent`
- `test_backfill_captions_continues_on_per_asset_failure`
- `test_backfill_captions_dry_run_writes_nothing`
- `test_backfill_captions_respects_limit`
- `test_backfill_captions_never_overwrites_existing_caption` — seed a row with an existing caption, run backfill, confirm value unchanged

### 10.5 End-to-end smoke (opt-in, `@pytest.mark.slow`)

**`tests/integration/test_hybrid_retrieval_e2e.py`** (new, tagged slow — not default):
- Seeds a 5-asset DB where one asset has a weak visual embedding but a strong caption match for the query. Runs one ALIGNED selection. Asserts that RRF promotes the caption-match asset above where visual-only would place it.

### 10.6 Eval-harness validation (manual, pre-merge gate)

Before merge, run the alignment eval harness on both reference briefs:

| Brief | Pre-merge target | Reason |
|---|---|---|
| Amazon UGC (library-prepared) | L2 within ±1 pt of 82.0 | Regression floor; no caption help needed since library already aligned |
| Findies TryOn (library-unprepared) | L2 improvement from 63.7 baseline, target mid-70s | Hypothesis test; captions should bridge concept gaps |

Record both numbers in the ADR's Outcomes section post-merge.

### 10.7 Coverage expectation

Currently 777 tests. New: ~28. Target after merge: ~805, all green.

## 11. Rollout plan

Phased so every step is independently reversible.

**Phase 1 — Schema + code dormant.** Migration adds nullable columns. All new code merged with `enable_caption_retrieval=True`, but no asset has a caption yet → caption search returns [] → RRF = visual-only. Invariant #3 pins this behavior.

**Phase 2 — Ingest populates captions.** New uploads get captions automatically. Historical library still NULL.

**Phase 3 — Backfill historical assets.** `python -m src.cli assets backfill-captions --dry-run` first to see count + cost, then the real run. NULL rows fill; existing assets (keyframes, embeddings, metadata) untouched.

**Phase 4 — Eval harness validation.** Run both reference briefs. Record deltas in the ADR. Decide go / no-go based on §10.6 targets.

**Phase 5 — If regression detected.** Flip `enable_caption_retrieval=False` in env or settings. Code paths immediately fall back to visual-only. No redeploy, no schema change, no data loss.

## 12. Documentation updates at merge

- `docs/ARCHITECTURE.md`:
  - Extend `assets/database` section with caption columns + `search_by_caption_text`.
  - Extend `assets/ingest` section with caption splice + `backfill-captions` CLI.
  - Extend `pipeline/asset_selector` section with `_fetch_candidates` RRF branch + `enable_caption_retrieval` kill-switch.
  - New `assets/captioner` subsection.
- `docs/adr/012-caption-hybrid-retrieval.md` — new ADR with decision, rationale, measured L2 deltas, alternatives considered (raw union, weighted fusion).
- `CLAUDE.md` or equivalent — one line noting `assets backfill-captions`.

## 13. Open experiments (deferred, explicit non-goals for writing-plans)

- **HyDE-style hypothetical caption at query time** — generate a 1-sentence "ideal matching caption" per shot query and embed that instead of / in addition to the raw visual_queries text. Cheap A/B via the eval harness.
- **Multi-frame VisionJudge input** — send 3 keyframes per candidate to the judge instead of 1. Separate change, stacks on top of this one.
- **Video/clip embeddings** — VideoPrism, V-JEPA, or similar temporal embeddings as a third retrieval column. Only revisit if captions' L2 lift is weaker than hoped.

## 14. References

- ADR-009: multi-vector keyframe embeddings (prerequisite — asset already has keyframes in DB).
- ADR-010: shot-list + vision-judge alignment (current ALIGNED tier design).
- `project_library_specific_quality.md`: Findies TryOn L2 regression evidence.
- `reports/findies-tryon-2026-04-15/`, `reports/phase2d-postreview-2026-04-15/`: measurement baselines.
- Video-ColBERT (CVPR'25), HyDE, HowToCaption: prior-art survey from the 2026-04-17 research session.
