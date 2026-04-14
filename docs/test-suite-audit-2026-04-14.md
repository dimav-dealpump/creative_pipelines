# Test Suite Audit — 2026-04-14

## Summary

Static analysis only — the `pytest --durations` run could not execute in this session due to Bash sandbox restrictions (the venv harness subprocess was already running). All findings below are derived from reading source and test files directly. The suite has 644 passing + 48 skipped tests across `tests/` with no `tests/integration/` directory. The dominant slowness drivers are **ffmpeg subprocess calls** (dozens of tests spin up real ffmpeg to generate lavfi clips) and **SigLIP/torch model loads** (guarded by `requires_ml` but will be slow when conditions are met). `pytest-xdist` is not installed. Quick wins: add xdist, convert repeated lavfi clip generation into session-scoped fixtures, and reduce clip durations in tests that don't need long video.

---

## Slowest tests (>1s) — estimated from static analysis

No wall-clock data available (pytest could not run). The following are high-confidence predictions based on code patterns:

| Estimated time | Test / class | File | Category |
|---|---|---|---|
| 3–8 s each | `TestBackgroundMusicMixer` (9 tests) | `tests/test_music_mixer.py` | ffmpeg subprocess — encodes 2–10 s MP3 files per test |
| 3–6 s each | `TestMixAudio`, transition tests with ffprobe | `tests/test_composer_audio.py` | ffmpeg subprocess |
| 2–5 s each | `test_compose_merges_clips`, `test_compose_clip_without_audio` | `tests/test_composer.py` | ffmpeg subprocess — 3 × 2 s clips created per fixture |
| 2–5 s each | `test_detect_scenes_single_scene`, `test_split_and_reencode`, `test_ffprobe_metadata` | `tests/test_ingest.py` | ffmpeg subprocess |
| 2–4 s each | Frame-extraction tests | `tests/test_embeddings.py` | ffmpeg subprocess — creates 3–6 s lavfi videos |
| 5–30 s each | `TestEmbedAssetFull`, `TestAutoTagPrecomputed`, ML embedding tests | `tests/test_embeddings.py` | torch + SigLIP model load on first call |
| 2–4 s each | `test_builds_side_by_side_and_markdown` | `tests/eval/alignment/test_layer4_reference.py` | ffmpeg subprocess — side-by-side encode |
| 2–3 s each | `TestGradeAd`, `TestExtractFrame` | `tests/eval/alignment/test_layer2_grader.py` | ffmpeg subprocess — creates lavfi video fixture |
| 1–3 s each | `TestPrepareClipsWithDurationOverrides` | `tests/test_pipeline_runner.py` | ffmpeg subprocess — real clip trimming |

---

## Skipped tests

| Marker / condition | File(s) | Reason | Permanent? |
|---|---|---|---|
| `requires_ffmpeg` (skipif `shutil.which("ffmpeg") is None`) | `conftest.py`, `test_embeddings.py`, `test_ingest.py`, `test_pipeline_runner.py` | ffmpeg not on PATH | Environment-conditional; permanent on CI without ffmpeg |
| `pytest.skip(f"ffmpeg not available: …")` (inline, on ffmpeg failure) | `test_music_mixer.py:21` | ffmpeg subprocess failed at runtime | Same as above |
| `@pytest.mark.skipif` on `TestBackgroundMusicMixer` | `test_music_mixer.py:66` | ffmpeg not available | Environment-conditional |
| `requires_ml` (skipif torch/transformers import fails) | `test_embeddings.py:28` | torch or transformers not installed | Environment-conditional |
| `requires_db` (skipif `DATABASE_URL` not set or not PostgreSQL) | `test_database.py:16` | No PostgreSQL connection | **Permanent in local/CI without DB** — entire DB test class skips |
| `pytestmark = pytest.mark.skipif(ffmpeg/ffprobe not available)` | `test_pipeline_runner.py:664` | ffmpeg/ffprobe not on PATH | Environment-conditional |

**Skip count breakdown (estimated):**
- DB tests skipped when `DATABASE_URL` not set: ~20–30 tests (all of `TestAssetDatabase`, etc.)
- ML embedding tests skipped when torch/transformers missing: ~15 tests
- ffmpeg-gated tests skipped when ffmpeg absent: ~40+ tests
- Total 48 skipped is consistent with a dev machine where ffmpeg is present but `DATABASE_URL` is unset and `requires_ml` tests are skipped in this run.

---

## Quick wins (under 1 hour each)

- **What:** Install `pytest-xdist` and run with `-n auto`
  **Why:** Tests are mostly independent (tmp_path fixture, mocks). Estimated 2–4× speedup on a 4-core machine. Cost: `pip install pytest-xdist`, add `-n auto` to CI command.
  **Risk:** Low. The only concern is tests that write to shared global state; a quick scan shows none — all file I/O uses `tmp_path`.

- **What:** Add a session-scoped `base_clip` fixture in `conftest.py` that generates one lavfi MP4 once and is reused read-only across tests that only need _a_ video, not _specific_ content.
  **Why:** `_make_test_video`, `_make_clip`, `_make_mp3`, and lavfi fixture functions are called fresh in every test. Each ffmpeg encode costs 0.5–2 s. A shared session fixture would eliminate 30–50 redundant encodes.
  **Risk:** Low if the fixture produces read-only output (tests copy or don't modify).

- **What:** Reduce lavfi clip duration from 3–6 s to 1 s in tests that only check shape/existence (e.g., `test_extract_frames_count`, style vector tests, `TestExtractFrame`).
  **Why:** ffmpeg encode time is roughly proportional to clip length. Going from 3 s to 1 s saves ~0.5 s per test; across ~25 such tests that's ~12 s.
  **Risk:** Low. Tests only assert shape, normalization, or file existence — duration is irrelevant.

- **What:** Add `addopts = --tb=short` and `filterwarnings = ignore::DeprecationWarning` to `[tool.pytest.ini_options]` in `pyproject.toml`.
  **Why:** Reduces console noise and avoids warning collection overhead (minor but free).
  **Risk:** None.

---

## Deeper investigations

- **SigLIP/torch model cold-load:** `EmbeddingService` defers `import torch` and `AutoModel.from_pretrained` to first call (lazy, inside methods). The 5–30 s model-load cost hits only the first test in a session that calls `EmbeddingService`. A session-scoped `embedding_service` fixture would cache across all `requires_ml` tests. Worth doing if those tests are ever un-skipped in CI.

- **DB tests excluded permanently:** All `@requires_db` tests are dead weight in runs without Postgres. Consider a docker-compose test profile or pytest marker (`-m "not db"`) in the default `addopts` so the skip overhead is zero.

- **`test_aligned_v1_integration.py`:** This is described as an "integration test" but lives in `tests/pipeline/` and uses only mocks. It could be split or renamed to avoid confusion, but no performance concern.

---

## Duplicated coverage

1. **`test_embeddings.py::test_embed_video_keyframes_count` + `TestEmbedAssetFull::test_returns_five_keyframe_content_embeddings`** — both test that `embed_video_keyframes` returns the requested frame count. The `embed_asset_full` test necessarily exercises the same path at higher granularity.

2. **`test_ingest.py::test_split_and_reencode` (real ffmpeg) + `test_ingest_file_single_scene` (mocked `_split_and_reencode`)** — scene splitting is tested both via a real subprocess and as a mock. The real subprocess test is the more valuable one; the mocked version confirms integration wiring. Both are justified, but worth noting.

3. **`test_composer.py::test_compose_merges_clips` + `test_composer_audio.py::TestMixAudio`** — both exercise `VideoComposer` with real ffmpeg. The audio-mix test is distinct enough to keep, but they share the `make_clip` helper's ffmpeg overhead.

---

## Not recommended

- **Skip the `requires_ffmpeg` tests in CI to save time** — these are the only tests for the entire ffmpeg pipeline layer (`VideoComposer`, `BackgroundMusicMixer`, scene detection, clip splitting). Skipping them would leave the render path completely uncovered.

- **Mock out ffmpeg subprocess calls in composer/ingest tests** — tempting for speed, but the ffmpeg filter graph is the product; mocking it validates nothing meaningful.

- **Delete `requires_db` tests** — they're the only coverage for `AssetDatabase.search_by_content` (pgvector cosine query). They should stay and get a docker test profile instead.
