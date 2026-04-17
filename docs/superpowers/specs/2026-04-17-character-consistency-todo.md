# Character Consistency — Implementation TODO

**Spec:** `docs/superpowers/specs/2026-04-17-character-consistency-design.md`

## Phase 1: Data Layer
- [ ] DB migration — create `characters`, `asset_characters`, `character_face_samples` tables with pgvector(512) columns and indexes
- [ ] Character CRUD in `database.py` — create/get/update/delete/list characters, link/unlink assets, manage face samples, recalculate centroids
- [ ] Character-filtered search — add `character_id` param to `search_by_content` and `search_two_stage` with JOIN + confidence filter

## Phase 2: Face Detection
- [ ] Add `insightface` + `onnxruntime` dependencies
- [ ] `src/assets/face_detector.py` — FaceDetector class: detect faces, extract 512d embeddings, match to existing characters, cluster unmatched, update centroids
- [ ] Integrate into `ingest.py` — face detection step after SigLIP embedding extraction, auto-match/cluster, store links + samples

## Phase 3: Pipeline Integration
- [ ] `brief_processor.py` — add `character_id`/`character_consistency` to CreativeBrief, `requires_character` to ScriptSegment
- [ ] Update prompts — `brief_processor.md` and `brief_processor_v3.md` with `requires_character` output instruction
- [ ] `asset_selector.py` — character filtering for `requires_character=True` segments, fallback to generic, optional character exclusion from generic segments

## Phase 4: UI
- [ ] Characters tab in library — grid view, detail view, merge/rename/delete, pending review section
- [ ] Manual character assignment — character column in Scene Clips tab with dropdown
- [ ] Generate page — character consistency checkbox, character picker, warning banner, per-segment badges in Steps 2-3

## Phase 5: Tests
- [ ] Unit tests — face detector, character CRUD, character-filtered search, fallback logic
- [ ] Integration tests — ingest with face detection, end-to-end pipeline with character consistency enabled
