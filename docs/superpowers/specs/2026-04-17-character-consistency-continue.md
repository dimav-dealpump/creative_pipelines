# Character Consistency — COMPLETE

**Spec:** `docs/superpowers/specs/2026-04-17-character-consistency-design.md`
**Original TODO:** `docs/superpowers/specs/2026-04-17-character-consistency-todo.md`
**Branch:** merged to `main` (commits `2267d0c` Phase 1, `4f92315` Phase 2, `8e4d087` Phase 3+5, `5e6af46` Phase 4, `860cea1` backfill-faces, `92b4b12` Dockerfile build deps).

All phases shipped. See [ADR-012](../adr/012-character-consistency.md) for the accepted architecture record. What follows below is the original planning snapshot for reference.

---

## Status

### Done — committed on branch
- **Phase 1 Data Layer** — commit `2267d0c`
  - `characters`, `asset_characters`, `character_face_samples` tables + pgvector(512) + indexes
  - CRUD: insert/get/list/update/delete characters, link/unlink assets, face-sample insert/get/delete with automatic centroid recomputation
  - `search_by_content`, `search_by_content_with_scores`, `search_two_stage` gained `character_id` + `min_character_confidence` (default 0.4) params
  - Test fixture now requires `TEST_DATABASE_URL` and refuses to run when it equals `DATABASE_URL` (safety fix after prior data-loss incident)
- **Phase 2 Face Detection** — commit `4f92315`
  - `src/assets/face_detector.py`: `FaceDetector` (detect_faces with confidence+area filters, match_to_characters, cluster_faces, aggregate_keyframe_faces), `InsightFaceBackend` (lazy `buffalo_l`)
  - `src/assets/ingest.py`: per-scene `_process_faces_for_scene` + end-of-video `_flush_unmatched_characters`
  - `src/config.py`: `face_detection_enabled: bool = True`
  - `src/ui/pipeline_runner.py`: constructs `FaceDetector(InsightFaceBackend())` when enabled, falls back to no-op on init failure
  - Dependencies `insightface>=0.7.3` + `onnxruntime>=1.17.0` added to `pyproject.toml` + `poetry.lock`

### Gate: re-ingest required before Phase 3
The prior `test_database.py` fixture wiped `source_videos`, `assets`, `asset_keyframes`, `generated_videos` when run with `DATABASE_URL`. 889 clip files on disk at `/app/assets` inside `creative_pipeline-ui-1` are intact; DB rows are gone. Re-ingest is needed both to recover the library and to populate the new character tables from detected faces.

**Steps:**
1. Rebuild UI container so new deps land: `docker compose build ui && docker compose up -d ui`
2. Re-ingest via UI or host CLI (host venv already has the deps)
3. First scene triggers a one-time ~280MB ONNX model download to `~/.insightface/models/` inside the container (or host)
4. Spot-check populated tables: `SELECT COUNT(*) FROM characters; SELECT COUNT(*) FROM asset_characters;`
5. Skim the auto-created "Unknown Character" rows and merge/rename where obvious (UI for this comes in Phase 4 — until then, use SQL or build a small helper script)

**Safety rails for running tests afterwards:**
- Always set `TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/creative_pipeline_test` (separate DB, already created)
- Never set `TEST_DATABASE_URL` to the same value as `DATABASE_URL` — the fixture now raises but the rule still matters

## Pending

### Phase 3 — Brief Processing
- [ ] `CreativeBrief`: add `character_id: Optional[UUID]` and `character_consistency: bool = False`
- [ ] `ScriptSegment`: add `requires_character: bool = False`
- [ ] Update `prompts/brief_processor.md` and `prompts/brief_processor_v3.md` so the LLM emits `requires_character` per segment when `character_consistency` is on
- [ ] `AssetSelector`: when `brief.character_id` and `brief.character_consistency` set, pass `character_id` to DB search for `requires_character=True` segments; fall back to generic selection if <N candidates or top content similarity < 0.15 (log a warning)
- [ ] Optional: `exclude_characters_from_generic: bool = False` on brief — when True, exclude any character-linked clips from generic segments

### Phase 4 — UI
- [ ] Characters tab in Asset Library (`src/ui/views/library.py`): grid, detail view, pending-review section, merge/rename/delete, face-sample gallery
- [ ] Manual character assignment column + dropdown in Scene Clips tab
- [ ] Generate page Step 1: "Keep consistent character" checkbox + character picker + warning banner (< 10 clips)
- [ ] Generate page Step 2: per-segment "Character" / "Generic" badge + manual toggle
- [ ] Generate page Step 3: character name per segment, "Fallback — no suitable clip" label

### Phase 5 — Tests
- [ ] `asset_selector` — character filter path + fallback behavior
- [ ] Brief processor — `requires_character` parsed from LLM output
- [ ] End-to-end integration test with character consistency enabled

## Useful commands

```bash
# Run the DB-backed tests against the isolated test DB
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/creative_pipeline_test \
  /Users/Dmytro/PycharmProjects/creative_pipeline/.venv/bin/pytest -q \
  --deselect tests/test_database.py::TestGeneratedVideoCRUD::test_insert_and_retrieve

# Check character population after re-ingest
docker exec creative_pipeline-db-1 psql -U postgres -d creative_pipeline \
  -c "SELECT COUNT(*) AS characters FROM characters;
      SELECT COUNT(*) AS links FROM asset_characters;
      SELECT COUNT(*) AS samples FROM character_face_samples;"
```
