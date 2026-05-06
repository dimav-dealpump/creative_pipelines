# SMM sub-spec 05 — Color-matched models (Gemini recolor + persistent cache + RVM rematte)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace random model cutouts with cutouts whose outfits match each segment's `(base, contrast)` color pair. Use a Gemini image-edit call + persistent on-disk cache + mandatory RVM rematte so repeat combos cost nothing after the first call and every cached PNG has clean alpha.

**Architecture:** Three layers, each unit-testable in isolation. (1) `cache.py` owns the on-disk manifest (`assets/smm/recolored_cache/manifest.json`) — pure JSON read/write + key lookup, no network/ML. (2) `gemini.py` owns the image-edit transport (`gemini-2.5-flash-image` via google-genai SDK with multimodal `Part.from_bytes` input) behind a `GeminiImageClient` Protocol so tests inject a fake. (3) `pipeline.py` orchestrates: cache lookup → for each miss, pick a source cutout, call Gemini, run a still-image RVM matte to restore alpha, atomic-write PNG + append manifest entry. Every cache write is gated through RVM — no exceptions. Public entry is `recolor_for_segment(base, contrast, n, *, source_cutouts=None) -> list[Path]`.

**Tech Stack:** Python 3.11, google-genai SDK (image-edit model), torch + PeterL1n/RobustVideoMatting (still-image inference), PIL (PNG I/O), pytest with `monkeypatch` for SDK + RVM mocking, gated `RUN_EXTERNAL=1` for the real Gemini smoke.

---

## Design questions to resolve before execution

These are decisions the plan-writer cannot make alone. Answer each before dispatching tasks; updates to the plan body are mechanical once decided.

1. **Source cutout pool — sufficient?** `assets/smm/models/cutouts/` contains 10 PNGs (`1000083219.png`…`1000083228.png`, 736×1054 RGBA) plus `_preview.png`. Architecture spec lists `compositor.model_row` slot count as effectively 4 visible per segment. With 10 sources and 12 palette colors, max combos = `12 × 11 = 132` and per-combo demand `n ≤ 4`. **Recommendation:** treat `_preview.png` as not-a-cutout (skip via filename filter); 10 real sources is enough for v1. **Decide:** OK to ignore `_preview.png` and require sources to match `^\d+\.png$`?
2. **Display name for prompt (`{base_display}` / `{contrast_display}`)?** No `display_name(name)` helper exists in `pantone.py`. Options: (a) plain palette key (`"red"`, `"navy"`); (b) human-readable map (`"red" → "vivid red"`, `"navy" → "deep navy blue"`); (c) hex-augmented (`"red (#d01c1f)"`). **Recommendation:** (c) — append the hex from `Palette[name]` so Gemini gets an unambiguous color anchor. No new asset file needed; pure derivation from existing palette.
3. **Cache key normalization.** Spec uses `red__black__01`. **Recommendation:** key = f"{base}__{contrast}__{src_idx:02d}" with `base`/`contrast` lower-cased and validated against `Palette` membership before any cache I/O. Reject keys whose color names contain `_`, whitespace, or are not in the palette. Sub-directory name `{base}__{contrast}/`.
4. **`src_idx` semantics.** Spec example uses `src_idx: 1` matching `1000083219.png` (the first sorted file). **Recommendation:** `src_idx` is the 1-based position in the sorted source-cutouts list, not a stable hash of the filename. Re-ordering the directory therefore re-keys. Acceptable v1 trade-off; flag if more cutouts get added later. Alternative: derive `src_idx` from the filename stem digits — more stable but ties us to the current naming convention.
5. **Concurrency.** Spec is silent. **Recommendation:** strictly serial in v1. Gemini image-edit is rate-limited and we want simple cost accounting; per-segment latency dominated by RVM (~1–3 s on MPS), not Gemini (~3–6 s). Parallelism is a sub-spec 07 (orchestrator) optimization.
6. **Failure mode when RVM finds no person in Gemini output.** Architecture's "no silent fallback" rule says: hard-fail. **Recommendation:** raise `RecolorError(f"RVM produced empty mask for {key}")`. Do NOT skip to next source cutout (silent quality degradation). Operator re-runs with a different prompt or skips that combo manually.
7. **prompt_version constant.** **Recommendation:** module-level constant in `pipeline.py`: `_PROMPT_VERSION: int = 1`. Lookup filters `entry["prompt_version"] == _PROMPT_VERSION`. Older entries stay on disk (no auto-prune); document the manual-prune procedure as a comment.
8. **Still-image RVM wrapper — new module or extend `matte.py`?** `matte_speaker()` is video-only (rawvideo bytes in/out). Recolor needs single-frame inference. **Recommendation:** add a new function `matte_image(rgb: PIL.Image.Image) -> PIL.Image.Image` in `src/smm/source_prep/matte.py` that loads the RVM model with the same `_pick_device()` helper, runs one forward pass with zero recurrence state, returns RGBA. New code in the same file keeps the RVM model-loading code paths colocated.
9. **RVM model caching across calls.** Loading `torch.hub.load("PeterL1n/RobustVideoMatting", ...)` takes 1–3 s. With ≤132 cache misses lifetime that's negligible per call but painful in tests. **Recommendation:** module-level `_RVM_MODEL: tuple[Any, str] | None = None` cache inside `matte.py`, lazy-initialised on first use. Tests use injection (the recolor pipeline accepts a `RematteFn` callable) so RVM is never loaded in unit tests.
10. **Atomic manifest writes — full rewrite or append-line?** **Recommendation:** full JSON rewrite via `.tmp` + `Path.replace`. The manifest is tiny (1 entry per cache hit ≤132 entries lifetime); JSON-Lines append complicates rollback on RVM failure. Same atomic pattern as sub-spec 03's SRT writer.
11. **What does `recolor_for_segment` return when `n` exceeds the source pool?** Spec failure-table row says raise. **Recommendation:** raise `RecolorError(f"requested {n} cutouts but only {len(source_cutouts)} sources available for ({base}, {contrast})")`. Surface the count so the caller can adjust `model_row.slot_count` upstream.
12. **Gemini `gemini-2.5-flash-image` — API surface confirmed?** Inspection shows `google.genai.types` exposes `EditImageConfig`/`EditImageResponse` (Imagen-style) AND `Part.from_bytes` for general multimodal `generate_content`. Spec line 71 names `gemini-2.5-flash-image` (a `generate_content` model, not Imagen). **Recommendation:** use `client.models.generate_content(model="gemini-2.5-flash-image", contents=[Part.from_bytes(data=png_bytes, mime_type="image/png"), text_prompt])` and pull the first `inline_data` part from the response. Verify on first integration run; if model rejects the call, swap to `client.models.edit_image(...)` with `EditImageConfig`. The Protocol abstracts this away from `pipeline.py` so a swap is a one-file change.

---

## File structure

**Create:**
- `src/smm/recolor/__init__.py` — public re-exports (`recolor_for_segment`, `RecolorError`, types)
- `src/smm/recolor/cache.py` — `CacheEntry` dataclass, `RecolorCache` class (load/save manifest, lookup by `(base, contrast, prompt_version)`, write PNG+entry atomically)
- `src/smm/recolor/gemini.py` — `GeminiImageClient` Protocol + `GeminiImageGenAIClient` implementation (real SDK)
- `src/smm/recolor/pipeline.py` — `recolor_for_segment()` + `_PROMPT_VERSION` + prompt template + plan-execution helpers
- `tests/test_smm_recolor_cache.py` — 5 cache-only unit tests (filesystem only, no SDK/RVM)
- `tests/test_smm_recolor_pipeline.py` — 5 pipeline orchestration tests (fakes for `GeminiImageClient` + RVM)
- `tests/test_smm_recolor_gemini.py` — 4 transport tests for `GeminiImageGenAIClient` (SDK mocked via `unittest.mock.patch`)
- `tests/integration/test_smm_recolor_real.py` — 1 gated `RUN_EXTERNAL=1` smoke (real Gemini + real RVM, single combo)
- `tests/fixtures/smm/recolor/source_cutout_tiny.png` — 8×8 RGBA fixture used as a stand-in source cutout for unit tests
- `tests/fixtures/smm/recolor/recolored_tiny.png` — 8×8 RGB fixture used as a stand-in Gemini response

**Modify:**
- `src/smm/source_prep/matte.py` — add `matte_image(rgb: PIL.Image.Image) -> PIL.Image.Image` for single-frame RVM inference
- `src/smm/source_prep/__init__.py` — re-export `matte_image`
- `src/smm/paths.py` — add `RECOLORED_CACHE_DIR = ASSETS / "smm" / "recolored_cache"`
- `src/smm/specs/05-color-matched-models.md` — append `**Status:** implemented YYYY-MM-DD` and a Module-Layout section listing the four new modules

**No changes to compositor.** Sub-spec 05 only produces recolored PNGs in the cache. Wiring them into the model row is sub-spec 07's (orchestrator) job.

---

## Sequencing rationale

1. **Task 1 — paths + cache scaffolding.** Independent of SDK/RVM. Lets later tasks operate on a real Path constant and a working dataclass.
2. **Task 2 — `RecolorCache.lookup`.** Pure logic over a fixture manifest. Forces us to lock the entry shape before any code that writes one.
3. **Task 3 — `RecolorCache.write_entry`.** Atomic PNG+manifest write, no Gemini/RVM yet — proves the disk-side invariant in isolation.
4. **Task 4 — Still-image RVM (`matte_image`).** Pure transformation. Real-RVM gating mirrors sub-spec 03's `RUN_FFMPEG=1` style; unit test injects a stub model.
5. **Task 5 — `GeminiImageClient` Protocol + real-SDK adapter.** SDK shape verified with `unittest.mock.patch` on `genai.Client`, mirroring `tests/test_smm_gemini_client.py`.
6. **Task 6 — Pipeline orchestration (`recolor_for_segment`).** All previous pieces injected; this is where the cache-first → Gemini → RVM → atomic-write loop comes together.
7. **Task 7 — Public surface, error contract, `__init__.py`.** Tightens the module boundary before integration.
8. **Task 8 — Gated real-API integration smoke + spec doc Status update.** End-to-end one-combo round trip through real Gemini + real RVM, marking sub-spec 05 done.

This ordering means: at every step, the test you just wrote runs against a strictly smaller surface than the last. No backtracking.

---

## Task 1: Paths constant + cache module skeleton + CacheEntry

**Files:**
- Modify: `src/smm/paths.py` (append `RECOLORED_CACHE_DIR`)
- Create: `src/smm/recolor/__init__.py` (empty placeholder, populated in Task 7)
- Create: `src/smm/recolor/cache.py`
- Create: `tests/test_smm_recolor_cache.py`
- Create: `tests/fixtures/smm/recolor/source_cutout_tiny.png`

- [ ] **Step 1: Generate the tiny PNG fixture (one-time helper)**

Run from repo root:
```bash
PYTHONPATH=src python -c "
from PIL import Image
from pathlib import Path
out = Path('tests/fixtures/smm/recolor')
out.mkdir(parents=True, exist_ok=True)
# 8x8 RGBA red square with alpha=255 in the centre, alpha=0 at corners
img = Image.new('RGBA', (8, 8), (208, 28, 31, 0))
for y in range(2, 6):
    for x in range(2, 6):
        img.putpixel((x, y), (208, 28, 31, 255))
img.save(out / 'source_cutout_tiny.png')
# Recolored stand-in: 8x8 RGB blue square (no alpha — Gemini commonly returns flat RGB)
img2 = Image.new('RGB', (8, 8), (0, 83, 156))
img2.save(out / 'recolored_tiny.png')
print('wrote fixtures')
"
```
Expected stdout: `wrote fixtures`. Confirm both PNGs exist and are non-empty.

- [ ] **Step 2: Add RECOLORED_CACHE_DIR to paths.py**

Append to `src/smm/paths.py` (anchor under existing `CUTOUTS_DIR`):
```python
RECOLORED_CACHE_DIR = ASSETS / "smm" / "recolored_cache"
```

- [ ] **Step 3: Create the empty `recolor` package init (will be filled in Task 7)**

`src/smm/recolor/__init__.py`:
```python
"""Color-matched model cutouts via Gemini image-edit + persistent cache."""
```

- [ ] **Step 4: Write the failing tests**

`tests/test_smm_recolor_cache.py`:
```python
"""Unit tests for src/smm/recolor/cache.py — pure filesystem + JSON, no SDK/RVM.

Real-world cache lives at assets/smm/recolored_cache/. Tests use tmp_path.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from smm.recolor.cache import CacheEntry, RecolorCache


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm" / "recolor"
SRC_TINY = FIXTURE_DIR / "source_cutout_tiny.png"


def test_cache_entry_is_frozen_dataclass():
    entry = CacheEntry(
        key="red__black__01",
        base="red", contrast="black", src_idx=1,
        src_cutout_path="assets/smm/models/cutouts/1000083219.png",
        output_path="assets/smm/recolored_cache/red__black/01.png",
        gemini_model="gemini-2.5-flash-image",
        rematted=True,
        created_at="2026-04-30T12:34:56Z",
        prompt_version=1,
    )
    with pytest.raises(Exception):
        # frozen dataclass → assignment must fail
        entry.base = "blue"  # type: ignore[misc]
    assert entry.key == "red__black__01"
    assert entry.prompt_version == 1


def test_cache_load_creates_empty_when_manifest_missing(tmp_path):
    cache = RecolorCache(tmp_path / "cache_dir")
    # No manifest.json yet → load() returns empty list, does not raise.
    assert cache.load() == []
```

- [ ] **Step 5: Run tests; confirm import failure**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_cache.py -v`
Expected: ImportError on `smm.recolor.cache` (module not yet created).

- [ ] **Step 6: Implement cache.py skeleton + CacheEntry + load()**

`src/smm/recolor/cache.py`:
```python
"""Persistent cache for Gemini-recolored model cutouts.

Layout under cache_dir (default: assets/smm/recolored_cache/):
    manifest.json                    — list[dict] of CacheEntry rows
    <base>__<contrast>/NN.png        — recolored, RVM-rematted PNGs

The cache is the only writer of these paths; downstream code (compositor)
reads PNGs directly via paths returned from RecolorCache.lookup().
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


class CacheError(RuntimeError):
    """Raised on cache I/O failures (manifest read/write, atomic-replace failure)."""


@dataclass(frozen=True)
class CacheEntry:
    """One row of manifest.json. Field order matches spec line 47-58 example."""

    key: str                  # f"{base}__{contrast}__{src_idx:02d}"
    base: str                 # palette key, lower-case
    contrast: str             # palette key, lower-case
    src_idx: int              # 1-based position in sorted source-cutout list
    src_cutout_path: str      # repo-relative POSIX path string (not Path; JSON-friendly)
    output_path: str          # repo-relative POSIX path string
    gemini_model: str
    rematted: bool            # always True after a successful write_entry()
    created_at: str           # ISO 8601 UTC, "YYYY-MM-DDTHH:MM:SSZ"
    prompt_version: int


class RecolorCache:
    """Owner of one on-disk manifest + the PNG sub-tree under it.

    Pure I/O — no Gemini, no RVM. Caller is responsible for producing a
    rematted PIL image before calling write_entry().
    """

    MANIFEST_NAME = "manifest.json"

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    @property
    def manifest_path(self) -> Path:
        return self.cache_dir / self.MANIFEST_NAME

    def load(self) -> list[CacheEntry]:
        """Read manifest.json. Returns [] if file does not exist.

        Raises CacheError on malformed JSON or missing required fields.
        """
        if not self.manifest_path.is_file():
            return []
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise CacheError(f"cannot read manifest {self.manifest_path}: {e}") from e
        if not isinstance(raw, list):
            raise CacheError(
                f"manifest {self.manifest_path} root must be a JSON array; got {type(raw).__name__}"
            )
        entries: list[CacheEntry] = []
        for i, row in enumerate(raw):
            if not isinstance(row, dict):
                raise CacheError(f"manifest entry {i} must be an object; got {type(row).__name__}")
            try:
                entries.append(CacheEntry(**row))
            except TypeError as e:
                raise CacheError(f"manifest entry {i} malformed: {e}") from e
        return entries
```

- [ ] **Step 7: Run tests; confirm 2 pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_cache.py -v`
Expected: 2 passed (`test_cache_entry_is_frozen_dataclass`, `test_cache_load_creates_empty_when_manifest_missing`).

- [ ] **Step 8: Commit**

```bash
git add src/smm/paths.py src/smm/recolor/__init__.py src/smm/recolor/cache.py \
        tests/test_smm_recolor_cache.py tests/fixtures/smm/recolor/
git commit -m "feat(smm-recolor): RecolorCache scaffolding + CacheEntry dataclass"
```

---

## Task 2: RecolorCache.lookup — filter by (base, contrast, prompt_version)

**Files:**
- Modify: `src/smm/recolor/cache.py` (add `lookup`)
- Modify: `tests/test_smm_recolor_cache.py` (add lookup tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_recolor_cache.py`:
```python
def _seed_manifest(cache_dir: Path, entries: list[dict]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")


def test_lookup_hit_returns_paths_in_src_idx_order(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [
        {"key": "red__black__02", "base": "red", "contrast": "black", "src_idx": 2,
         "src_cutout_path": "x", "output_path": "out/02.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/01.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
    ])
    hits = cache.lookup(base="red", contrast="black", prompt_version=1)
    assert [e.src_idx for e in hits] == [1, 2]  # sorted by src_idx
    assert [e.output_path for e in hits] == ["out/01.png", "out/02.png"]


def test_lookup_miss_returns_empty(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [])
    assert cache.lookup(base="red", contrast="black", prompt_version=1) == []


def test_lookup_filters_by_prompt_version(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/v1.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/v2.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 2},
    ])
    v1 = cache.lookup(base="red", contrast="black", prompt_version=1)
    v2 = cache.lookup(base="red", contrast="black", prompt_version=2)
    assert len(v1) == 1 and v1[0].output_path == "out/v1.png"
    assert len(v2) == 1 and v2[0].output_path == "out/v2.png"


def test_lookup_does_not_cross_color_pairs(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/rb.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
        {"key": "blue__white__01", "base": "blue", "contrast": "white", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/bw.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
    ])
    hits = cache.lookup(base="red", contrast="black", prompt_version=1)
    assert len(hits) == 1
    assert hits[0].output_path == "out/rb.png"


def test_load_malformed_manifest_raises(tmp_path):
    (tmp_path).mkdir(parents=True, exist_ok=True)
    (tmp_path / "manifest.json").write_text("{ not json ]", encoding="utf-8")
    with pytest.raises(Exception):  # CacheError
        RecolorCache(tmp_path).load()
```

- [ ] **Step 2: Run tests; confirm AttributeError on lookup**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_cache.py -v -k "lookup or malformed"`
Expected: AttributeError on `RecolorCache.lookup`.

- [ ] **Step 3: Implement lookup**

Append to `src/smm/recolor/cache.py`:
```python
    def lookup(
        self, *, base: str, contrast: str, prompt_version: int,
    ) -> list[CacheEntry]:
        """Return entries matching (base, contrast, prompt_version), sorted by src_idx ascending.

        Older or different-version rows are silently filtered out — they remain on disk
        for manual inspection / rollback but are not served. See _PROMPT_VERSION docs
        in pipeline.py.
        """
        all_entries = self.load()
        hits = [
            e for e in all_entries
            if e.base == base
            and e.contrast == contrast
            and e.prompt_version == prompt_version
        ]
        hits.sort(key=lambda e: e.src_idx)
        return hits
```

- [ ] **Step 4: Run tests; confirm 5 lookup tests pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_cache.py -v`
Expected: 7 passed (2 from Task 1 + 5 new).

- [ ] **Step 5: Commit**

```bash
git add src/smm/recolor/cache.py tests/test_smm_recolor_cache.py
git commit -m "feat(smm-recolor): RecolorCache.lookup filters by (base, contrast, prompt_version)"
```

---

## Task 3: RecolorCache.write_entry — atomic PNG + manifest append

**Files:**
- Modify: `src/smm/recolor/cache.py` (add `write_entry`)
- Modify: `tests/test_smm_recolor_cache.py` (add write tests)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_smm_recolor_cache.py`:
```python
from PIL import Image


def _make_rgba(size=(8, 8), color=(0, 83, 156, 255)) -> Image.Image:
    return Image.new("RGBA", size, color)


def test_write_entry_creates_png_and_manifest(tmp_path):
    cache = RecolorCache(tmp_path)
    img = _make_rgba()
    entry = cache.write_entry(
        rematted_rgba=img,
        base="blue", contrast="white", src_idx=3,
        src_cutout_path="assets/smm/models/cutouts/1000083221.png",
        gemini_model="gemini-2.5-flash-image",
        prompt_version=1,
    )
    # PNG written under <base>__<contrast>/NN.png
    expected_png = tmp_path / "blue__white" / "03.png"
    assert expected_png.is_file()
    # PNG round-trips as RGBA (alpha preserved)
    loaded = Image.open(expected_png)
    assert loaded.mode == "RGBA"
    assert loaded.size == (8, 8)
    # Manifest persisted with one entry
    manifest_rows = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest_rows) == 1
    assert manifest_rows[0]["key"] == "blue__white__03"
    assert manifest_rows[0]["base"] == "blue"
    assert manifest_rows[0]["contrast"] == "white"
    assert manifest_rows[0]["src_idx"] == 3
    assert manifest_rows[0]["rematted"] is True
    assert manifest_rows[0]["prompt_version"] == 1
    assert manifest_rows[0]["gemini_model"] == "gemini-2.5-flash-image"
    # created_at is ISO-8601 UTC ending Z
    assert manifest_rows[0]["created_at"].endswith("Z")
    # Returned dataclass matches manifest row
    assert entry.key == "blue__white__03"
    assert entry.output_path == "blue__white/03.png" or entry.output_path.endswith("blue__white/03.png")


def test_write_entry_rejects_non_rgba(tmp_path):
    cache = RecolorCache(tmp_path)
    rgb = Image.new("RGB", (8, 8), (255, 0, 0))
    with pytest.raises(CacheError, match="RGBA"):
        cache.write_entry(
            rematted_rgba=rgb, base="red", contrast="black", src_idx=1,
            src_cutout_path="x", gemini_model="g", prompt_version=1,
        )


def test_write_entry_appends_to_existing_manifest(tmp_path):
    cache = RecolorCache(tmp_path)
    cache.write_entry(
        rematted_rgba=_make_rgba(), base="red", contrast="black", src_idx=1,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    cache.write_entry(
        rematted_rgba=_make_rgba(), base="red", contrast="black", src_idx=2,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    rows = json.loads((tmp_path / "manifest.json").read_text())
    assert len(rows) == 2
    assert {r["src_idx"] for r in rows} == {1, 2}


def test_write_entry_invalid_color_key_with_underscore_raises(tmp_path):
    cache = RecolorCache(tmp_path)
    with pytest.raises(CacheError, match="invalid"):
        cache.write_entry(
            rematted_rgba=_make_rgba(), base="bad_name", contrast="black", src_idx=1,
            src_cutout_path="x", gemini_model="g", prompt_version=1,
        )


def test_lookup_after_write_round_trip(tmp_path):
    cache = RecolorCache(tmp_path)
    cache.write_entry(
        rematted_rgba=_make_rgba(), base="pink", contrast="navy", src_idx=4,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    hits = cache.lookup(base="pink", contrast="navy", prompt_version=1)
    assert len(hits) == 1 and hits[0].src_idx == 4
```

Also update the existing `from smm.recolor.cache import CacheEntry, RecolorCache` line at the top of the test file to include `CacheError`:
```python
from smm.recolor.cache import CacheEntry, CacheError, RecolorCache
```

- [ ] **Step 2: Run tests; confirm AttributeError on write_entry**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_cache.py -v -k "write or round_trip"`
Expected: AttributeError on `RecolorCache.write_entry`.

- [ ] **Step 3: Implement write_entry**

Add to top of `src/smm/recolor/cache.py` (after the existing imports):
```python
from datetime import datetime, timezone

from PIL import Image
```

Append to the `RecolorCache` class:
```python
    @staticmethod
    def _validate_color_key(name: str, *, field: str) -> None:
        if not name or "_" in name or " " in name or name != name.lower():
            raise CacheError(
                f"invalid {field} {name!r}: must be lower-case, no underscores, no whitespace"
            )

    def write_entry(
        self,
        *,
        rematted_rgba: Image.Image,
        base: str,
        contrast: str,
        src_idx: int,
        src_cutout_path: str,
        gemini_model: str,
        prompt_version: int,
    ) -> CacheEntry:
        """Atomically write the PNG + append a manifest row.

        Pre-conditions enforced here (caller is the recolor pipeline, not user input):
          * rematted_rgba.mode == "RGBA"  — caller must have run RVM
          * base / contrast: lower-case palette keys, no `_` (used as key separator)
          * src_idx >= 1
        """
        if rematted_rgba.mode != "RGBA":
            raise CacheError(
                f"rematted_rgba must be mode 'RGBA' (got {rematted_rgba.mode!r}); "
                f"the cache invariant is that every PNG has an alpha channel"
            )
        self._validate_color_key(base, field="base")
        self._validate_color_key(contrast, field="contrast")
        if src_idx < 1:
            raise CacheError(f"src_idx must be >= 1; got {src_idx}")

        key = f"{base}__{contrast}__{src_idx:02d}"
        sub_dir_rel = f"{base}__{contrast}"
        png_rel = f"{sub_dir_rel}/{src_idx:02d}.png"
        png_abs = self.cache_dir / sub_dir_rel / f"{src_idx:02d}.png"
        png_abs.parent.mkdir(parents=True, exist_ok=True)

        # Atomic PNG write via .tmp + replace.
        tmp_png = png_abs.with_suffix(png_abs.suffix + ".tmp")
        try:
            rematted_rgba.save(tmp_png, format="PNG")
        except OSError as e:
            if tmp_png.exists():
                try: tmp_png.unlink()
                except OSError: pass
            raise CacheError(f"failed to write {tmp_png}: {e}") from e
        try:
            tmp_png.replace(png_abs)
        except OSError as e:
            if tmp_png.exists():
                try: tmp_png.unlink()
                except OSError: pass
            raise CacheError(f"failed to atomic-rename {tmp_png} -> {png_abs}: {e}") from e

        entry = CacheEntry(
            key=key,
            base=base,
            contrast=contrast,
            src_idx=src_idx,
            src_cutout_path=src_cutout_path,
            output_path=png_rel,
            gemini_model=gemini_model,
            rematted=True,
            created_at=datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            prompt_version=prompt_version,
        )

        # Atomic manifest rewrite via .tmp + replace.
        existing = self.load()
        existing.append(entry)
        manifest_rows = [asdict(e) for e in existing]
        tmp_manifest = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        try:
            tmp_manifest.write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
            tmp_manifest.replace(self.manifest_path)
        except OSError as e:
            if tmp_manifest.exists():
                try: tmp_manifest.unlink()
                except OSError: pass
            # If the manifest write fails AFTER the PNG was committed, the PNG
            # becomes an orphan. Acceptable: lookup() ignores PNGs without a row.
            raise CacheError(f"failed to write manifest {self.manifest_path}: {e}") from e

        return entry
```

- [ ] **Step 4: Run tests; confirm all 12 cache tests pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_cache.py -v`
Expected: 12 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/recolor/cache.py tests/test_smm_recolor_cache.py
git commit -m "feat(smm-recolor): RecolorCache.write_entry — atomic PNG + manifest"
```

---

## Task 4: Still-image RVM rematter (`matte_image`)

**Files:**
- Modify: `src/smm/source_prep/matte.py` (add `matte_image`)
- Modify: `src/smm/source_prep/__init__.py` (re-export)
- Modify: `tests/test_smm_matte.py` (add unit + gated tests)

- [ ] **Step 1: Read current matte.py and matte test file to confirm imports / fixture conventions**

Use the Read tool on `src/smm/source_prep/matte.py` and `tests/test_smm_matte.py`. Note: `matte.py` already imports `numpy as np`, `subprocess`, `pathlib.Path`; defines `MatteError`, `_pick_device()`. We will add a single new function and a module-level lazy-cached model.

- [ ] **Step 2: Write failing tests**

Append to `tests/test_smm_matte.py`:
```python
import os
import shutil

import pytest
from PIL import Image

from smm.source_prep.matte import MatteError


def test_matte_image_returns_rgba_same_size(monkeypatch):
    """RVM stub: returns a known mask; matte_image should compose RGBA at original size."""
    import torch  # type: ignore[import-not-found]

    import smm.source_prep.matte as matte_mod

    rgb = Image.new("RGB", (8, 8), (208, 28, 31))

    class StubModel:
        def __call__(self, src_t, *rec, downsample):  # mirrors RVM's signature
            # src_t: (1, 3, H, W) tensor in [0, 1]. Return fgr=src, alpha=ones.
            n, c, h, w = src_t.shape
            alpha = torch.ones(1, 1, h, w, device=src_t.device)
            return src_t, alpha, None, None, None, None

        def to(self, *_a, **_kw):  # match the .to(device).eval() chain
            return self

        def eval(self):
            return self

    # Force the loader to return our stub instead of hitting torch.hub.
    monkeypatch.setattr(matte_mod, "_load_rvm_model", lambda device: StubModel())
    # Force CPU so monkeypatch is portable.
    monkeypatch.setattr(matte_mod, "_pick_device", lambda: "cpu")

    out = matte_mod.matte_image(rgb)
    assert isinstance(out, Image.Image)
    assert out.mode == "RGBA"
    assert out.size == (8, 8)
    # All pixels opaque because stub mask is all-ones
    alpha = out.split()[3]
    assert alpha.getextrema() == (255, 255)


def test_matte_image_rejects_non_rgb(monkeypatch):
    import smm.source_prep.matte as matte_mod
    monkeypatch.setattr(matte_mod, "_load_rvm_model", lambda device: object())
    monkeypatch.setattr(matte_mod, "_pick_device", lambda: "cpu")
    with pytest.raises(MatteError, match="RGB"):
        matte_mod.matte_image(Image.new("L", (8, 8), 128))


def test_matte_image_propagates_model_failure(monkeypatch):
    import smm.source_prep.matte as matte_mod

    class BoomModel:
        def __call__(self, *a, **kw):
            raise RuntimeError("CUDA OOM")
        def to(self, *a, **kw): return self
        def eval(self): return self

    monkeypatch.setattr(matte_mod, "_load_rvm_model", lambda device: BoomModel())
    monkeypatch.setattr(matte_mod, "_pick_device", lambda: "cpu")
    with pytest.raises(MatteError, match="RVM"):
        matte_mod.matte_image(Image.new("RGB", (8, 8), (0, 0, 0)))


@pytest.mark.skipif(
    os.environ.get("RUN_RVM") != "1",
    reason="set RUN_RVM=1 to run real RVM model load (downloads weights, ~1-3s)",
)
def test_matte_image_real_rvm_smoke():
    """Real-RVM smoke: load weights, run on a 64x64 frame, get RGBA back."""
    from smm.source_prep.matte import matte_image
    rgb = Image.new("RGB", (64, 64), (220, 180, 140))
    out = matte_image(rgb)
    assert out.mode == "RGBA"
    assert out.size == (64, 64)
```

- [ ] **Step 3: Run tests to confirm they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_matte.py -v -k matte_image`
Expected: ImportError or AttributeError on `matte_image` / `_load_rvm_model`.

- [ ] **Step 4: Implement matte_image + _load_rvm_model in matte.py**

Append to `src/smm/source_prep/matte.py` (after `matte_speaker`):
```python
# Module-level lazy cache so we don't reload weights for every recolor call.
# Tests inject via monkeypatch.setattr(matte_mod, "_load_rvm_model", ...).
_RVM_MODEL_CACHE: tuple[object, str] | None = None


def _load_rvm_model(device: str) -> object:
    """Load (or return cached) RVM model. Internal — tests monkeypatch this."""
    global _RVM_MODEL_CACHE
    if _RVM_MODEL_CACHE is not None and _RVM_MODEL_CACHE[1] == device:
        return _RVM_MODEL_CACHE[0]
    try:
        import torch  # local import keeps module-import cheap when matte_image is unused
        model = (
            torch.hub.load("PeterL1n/RobustVideoMatting", "mobilenetv3", trust_repo=True)
            .to(device)
            .eval()
        )
    except Exception as e:
        raise MatteError(f"failed to load RVM model on {device}: {e}") from e
    _RVM_MODEL_CACHE = (model, device)
    return model


def matte_image(rgb):
    """Run RVM on a single RGB PIL image; return RGBA with the RVM-predicted alpha.

    Used by the recolor pipeline to restore alpha after Gemini image-edit returns
    flat RGB. Pure transformation: input image → output image, no I/O, no
    side effects beyond RVM model load.

    Args:
        rgb: PIL.Image.Image, mode "RGB". Any size; not resized.

    Returns:
        PIL.Image.Image, mode "RGBA", same size as input.

    Raises:
        MatteError: input not RGB, RVM model load failure, or RVM inference failure.
    """
    from PIL import Image  # local import keeps module top free of PIL when only matte_speaker is used
    import torch

    if not hasattr(rgb, "mode") or rgb.mode != "RGB":
        raise MatteError(
            f"matte_image requires PIL Image with mode 'RGB' "
            f"(got {getattr(rgb, 'mode', type(rgb).__name__)!r})"
        )

    device = _pick_device()
    model = _load_rvm_model(device)

    arr = np.asarray(rgb, dtype=np.uint8).copy()  # (H, W, 3)
    h, w, _ = arr.shape

    try:
        with torch.no_grad():
            src_t = (
                torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            )
            # downsample=0.25 mirrors matte_speaker default; first frame: empty recurrence.
            fgr, pha, *_ = model(src_t, None, None, None, None, downsample=0.25)
        fgr_np = (fgr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        pha_np = (pha.squeeze().clamp(0, 1) * 255).byte().cpu().numpy()
    except Exception as e:
        raise MatteError(f"RVM inference failed: {e}") from e

    rgba = np.dstack([fgr_np, pha_np])  # (H, W, 4)
    return Image.fromarray(rgba, mode="RGBA")
```

- [ ] **Step 5: Re-export from `__init__.py`**

Read `src/smm/source_prep/__init__.py` first; then append `matte_image` to the import block and `__all__`:
```python
from smm.source_prep.matte import MatteError, matte_image, matte_speaker
from smm.source_prep.silence_trim import (
    TrimError,
    TrimResult,
    trim_silence,
)

__all__ = [
    "MatteError", "matte_image", "matte_speaker",
    "TrimError", "TrimResult", "trim_silence",
]
```

- [ ] **Step 6: Run tests; confirm 3 unit tests pass + 1 RUN_RVM-skip**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_matte.py -v -k matte_image`
Expected: 3 passed, 1 skipped (`test_matte_image_real_rvm_smoke`).

- [ ] **Step 7: Commit**

```bash
git add src/smm/source_prep/matte.py src/smm/source_prep/__init__.py \
        tests/test_smm_matte.py
git commit -m "feat(smm-recolor): matte_image — single-frame RVM for cache rematte"
```

---

## Task 5: GeminiImageClient Protocol + real-SDK adapter

**Files:**
- Create: `src/smm/recolor/gemini.py`
- Create: `tests/test_smm_recolor_gemini.py`

- [ ] **Step 1: Write failing tests**

`tests/test_smm_recolor_gemini.py`:
```python
"""Unit tests for GeminiImageGenAIClient. Real API gated by RUN_EXTERNAL=1.

Mirrors the SDK-mock pattern in tests/test_smm_gemini_client.py.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm" / "recolor"


def _png_bytes(path: Path) -> bytes:
    return path.read_bytes()


def test_gemini_image_client_recolor_returns_pil_image():
    """SDK mock: response carries one inline_data part with PNG bytes."""
    from smm.recolor.gemini import GeminiImageGenAIClient

    # Build a fake SDK response shaped like google.genai's GenerateContentResponse:
    # response.candidates[0].content.parts[0].inline_data.{data,mime_type}
    canned_png = _png_bytes(FIXTURE_DIR / "recolored_tiny.png")
    inline = MagicMock()
    inline.data = canned_png
    inline.mime_type = "image/png"
    part = MagicMock()
    part.inline_data = inline
    part.text = None
    content = MagicMock()
    content.parts = [part]
    candidate = MagicMock()
    candidate.content = content
    response = MagicMock()
    response.candidates = [candidate]
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = response

    with patch("smm.recolor.gemini.genai.Client", return_value=mock_client):
        client = GeminiImageGenAIClient(api_key="fake")
        out = client.recolor(
            source_png=_png_bytes(FIXTURE_DIR / "source_cutout_tiny.png"),
            prompt="Recolor this person's outfit to red top with black accents.",
        )
    assert isinstance(out, Image.Image)
    # Round-tripped PNG → mode is RGB or RGBA depending on the source bytes
    assert out.mode in {"RGB", "RGBA"}


def test_gemini_image_client_default_model():
    from smm.recolor.gemini import GeminiImageGenAIClient
    assert GeminiImageGenAIClient.DEFAULT_MODEL == "gemini-2.5-flash-image"


def test_gemini_image_client_no_image_in_response_raises():
    from smm.recolor.gemini import GeminiImageGenAIClient

    # Response has only a text part → no usable image.
    part = MagicMock()
    part.inline_data = None
    part.text = "I cannot do that."
    content = MagicMock()
    content.parts = [part]
    candidate = MagicMock()
    candidate.content = content
    response = MagicMock()
    response.candidates = [candidate]
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = response

    with patch("smm.recolor.gemini.genai.Client", return_value=mock_client):
        client = GeminiImageGenAIClient(api_key="fake")
        with pytest.raises(RuntimeError, match="no image"):
            client.recolor(source_png=b"\x89PNG", prompt="x")


def test_gemini_image_client_sdk_exception_wrapped_as_runtime_error():
    from smm.recolor.gemini import GeminiImageGenAIClient

    class FakeAPIError(Exception):
        pass

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = FakeAPIError("rate limited")

    with patch("smm.recolor.gemini.genai.Client", return_value=mock_client):
        client = GeminiImageGenAIClient(api_key="fake")
        with pytest.raises(RuntimeError, match="Gemini image-edit transport error.*FakeAPIError"):
            client.recolor(source_png=b"\x89PNG", prompt="x")
```

- [ ] **Step 2: Run tests to confirm import failure**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_gemini.py -v`
Expected: ImportError on `smm.recolor.gemini`.

- [ ] **Step 3: Implement gemini.py**

`src/smm/recolor/gemini.py`:
```python
"""Gemini image-edit transport for the recolor pipeline.

Two surfaces:
    GeminiImageClient  — Protocol for dependency injection (tests inject a fake)
    GeminiImageGenAIClient  — google-genai SDK adapter (real network)

The Protocol returns a PIL.Image.Image (NOT bytes) because the recolor
pipeline immediately rematts the result via PIL — keeping bytes would force
a round-trip serialise/deserialise.
"""
from __future__ import annotations

import io
from typing import Protocol

from google import genai
from google.genai import types
from google.genai.types import HttpOptions
from PIL import Image


def _default_api_key() -> str:
    """Lazy import — keeps module import cheap and tolerant of missing .env."""
    from src.config import settings
    return settings.gemini_api_key


class GeminiImageClient(Protocol):
    """Minimal contract: source PNG bytes + text prompt → PIL Image of recolored output.

    Implementations MUST raise RuntimeError (or a subclass) on any failure
    — transport, content filtering, missing image in response. The recolor
    pipeline does not retry; it surfaces the error as RecolorError.
    """

    def recolor(self, *, source_png: bytes, prompt: str) -> Image.Image:
        ...


class GeminiImageGenAIClient:
    """GeminiImageClient backed by google-genai SDK + gemini-2.5-flash-image."""

    DEFAULT_MODEL = "gemini-2.5-flash-image"
    DEFAULT_TIMEOUT_MS = 120_000  # image edit is slower than text completion

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else _default_api_key()
        self.model = model or self.DEFAULT_MODEL
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "GEMINI_API_KEY not configured. Set gemini_api_key in .env"
                )
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS),
            )
        return self._client

    def recolor(self, *, source_png: bytes, prompt: str) -> Image.Image:
        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=source_png, mime_type="image/png"),
                    prompt,
                ],
            )
        except Exception as e:
            raise RuntimeError(
                f"Gemini image-edit transport error: {type(e).__name__}: {e}"
            ) from e
        if not response.candidates:
            raise RuntimeError(
                "Gemini image-edit returned no candidates (possibly content filtered)"
            )
        # Walk parts looking for the first inline_data with an image/* mime.
        for part in response.candidates[0].content.parts:
            inline = getattr(part, "inline_data", None)
            if inline is None:
                continue
            mime = getattr(inline, "mime_type", "") or ""
            if not mime.startswith("image/"):
                continue
            try:
                return Image.open(io.BytesIO(inline.data))
            except Exception as e:
                raise RuntimeError(
                    f"Gemini returned malformed image bytes (mime={mime!r}): {e}"
                ) from e
        raise RuntimeError(
            "Gemini image-edit response contained no image part "
            "(possibly model emitted text-only refusal)"
        )
```

- [ ] **Step 4: Run tests; confirm 4 pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_gemini.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/recolor/gemini.py tests/test_smm_recolor_gemini.py
git commit -m "feat(smm-recolor): GeminiImageClient Protocol + google-genai adapter"
```

---

## Task 6: Pipeline orchestration — recolor_for_segment

**Files:**
- Create: `src/smm/recolor/pipeline.py`
- Create: `tests/test_smm_recolor_pipeline.py`

- [ ] **Step 1: Write failing tests**

`tests/test_smm_recolor_pipeline.py`:
```python
"""Unit tests for src/smm/recolor/pipeline.py.

Gemini and RVM are injected as fakes; cache uses tmp_path. No network, no torch.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from smm.recolor.cache import RecolorCache
from smm.recolor.pipeline import (
    RecolorError,
    _PROMPT_VERSION,
    recolor_for_segment,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm" / "recolor"


def _make_source_pool(tmp_path: Path, n: int) -> list[Path]:
    """Copy the tiny fixture into n distinct files. Returns sorted paths."""
    src = FIXTURE_DIR / "source_cutout_tiny.png"
    paths = []
    for i in range(1, n + 1):
        p = tmp_path / "cutouts" / f"100008{i:04d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(src.read_bytes())
        paths.append(p)
    return sorted(paths)


class FakeGeminiClient:
    """Returns a canned PIL image (RGB, no alpha) and tracks calls."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def recolor(self, *, source_png: bytes, prompt: str):
        self.calls.append({"prompt": prompt, "src_len": len(source_png)})
        # Simulate Gemini: returns flat RGB (no alpha — that's why we rematte).
        return Image.new("RGB", (8, 8), (0, 83, 156))


def _fake_rematte(rgb: Image.Image) -> Image.Image:
    """Stub RVM: return RGBA with all-opaque alpha so cache.write_entry accepts it."""
    if rgb.mode != "RGB":
        raise AssertionError(f"_fake_rematte expected RGB, got {rgb.mode!r}")
    return rgb.convert("RGBA")


def test_recolor_all_cached_no_gemini_call(tmp_path):
    """Pre-seed cache with 4 entries → recolor_for_segment returns paths, never calls Gemini."""
    cache_dir = tmp_path / "cache"
    cache = RecolorCache(cache_dir)
    sources = _make_source_pool(tmp_path, 10)
    for i in range(1, 5):
        cache.write_entry(
            rematted_rgba=Image.new("RGBA", (8, 8), (208, 28, 31, 255)),
            base="red", contrast="black", src_idx=i,
            src_cutout_path=str(sources[i - 1]),
            gemini_model="g", prompt_version=_PROMPT_VERSION,
        )
    gemini = FakeGeminiClient()

    paths = recolor_for_segment(
        "red", "black", 4,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
    )
    assert len(paths) == 4
    assert all(p.is_file() for p in paths)
    assert gemini.calls == []  # Gemini never invoked


def test_recolor_partial_cache_calls_gemini_for_missing(tmp_path):
    """Cache has 2 of 4 → Gemini called twice for src_idx 3 and 4."""
    cache_dir = tmp_path / "cache"
    cache = RecolorCache(cache_dir)
    sources = _make_source_pool(tmp_path, 10)
    for i in (1, 2):
        cache.write_entry(
            rematted_rgba=Image.new("RGBA", (8, 8), (208, 28, 31, 255)),
            base="red", contrast="black", src_idx=i,
            src_cutout_path=str(sources[i - 1]),
            gemini_model="g", prompt_version=_PROMPT_VERSION,
        )
    gemini = FakeGeminiClient()

    paths = recolor_for_segment(
        "red", "black", 4,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
    )
    assert len(paths) == 4
    assert len(gemini.calls) == 2
    # Manifest now has 4 rows total
    rows = cache.lookup(base="red", contrast="black", prompt_version=_PROMPT_VERSION)
    assert {r.src_idx for r in rows} == {1, 2, 3, 4}


def test_recolor_writes_manifest_entry_with_correct_metadata(tmp_path):
    """Single fresh recolor → cache row with base, contrast, src_idx, prompt_version."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)
    gemini = FakeGeminiClient()

    paths = recolor_for_segment(
        "blue", "white", 1,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
    )
    assert len(paths) == 1
    rows = RecolorCache(cache_dir).load()
    assert len(rows) == 1
    row = rows[0]
    assert row.base == "blue"
    assert row.contrast == "white"
    assert row.src_idx == 1
    assert row.prompt_version == _PROMPT_VERSION
    assert row.rematted is True
    assert row.gemini_model  # non-empty string
    # Prompt was substituted with both color names
    assert "blue" in gemini.calls[0]["prompt"].lower()
    assert "white" in gemini.calls[0]["prompt"].lower()


def test_recolor_rematte_called_before_cache_write(tmp_path):
    """Rematte must run on every Gemini result; cache only ever sees RGBA."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)
    gemini = FakeGeminiClient()
    rematte_calls: list[Image.Image] = []

    def tracked_rematte(rgb):
        rematte_calls.append(rgb)
        return rgb.convert("RGBA")

    recolor_for_segment(
        "pink", "navy", 1,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=tracked_rematte,
    )
    assert len(rematte_calls) == 1
    assert rematte_calls[0].mode == "RGB"  # we received Gemini's flat RGB
    # And the on-disk PNG is RGBA
    rows = RecolorCache(cache_dir).load()
    png = cache_dir / rows[0].output_path
    assert Image.open(png).mode == "RGBA"


def test_recolor_insufficient_source_cutouts_raises(tmp_path):
    """Asking for n=5 with only 3 sources and an empty cache → raise."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 3)
    gemini = FakeGeminiClient()
    with pytest.raises(RecolorError, match="only 3"):
        recolor_for_segment(
            "red", "black", 5,
            source_cutouts=sources,
            cache_dir=cache_dir,
            gemini=gemini,
            rematte_fn=_fake_rematte,
        )


def test_recolor_gemini_failure_raises_recolor_error(tmp_path):
    """Gemini raises → recolor_for_segment wraps as RecolorError; no partial cache state."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)

    class BoomGemini:
        def recolor(self, *, source_png, prompt):
            raise RuntimeError("rate limited")

    with pytest.raises(RecolorError, match="rate limited"):
        recolor_for_segment(
            "red", "black", 1,
            source_cutouts=sources,
            cache_dir=cache_dir,
            gemini=BoomGemini(),
            rematte_fn=_fake_rematte,
        )
    # No cache state created
    assert RecolorCache(cache_dir).load() == []


def test_recolor_rematte_failure_raises_recolor_error(tmp_path):
    """Rematte raises (e.g., RVM produced empty mask) → RecolorError; no cache write."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)

    def boom_rematte(rgb):
        raise RuntimeError("RVM empty mask")

    with pytest.raises(RecolorError, match="rematte"):
        recolor_for_segment(
            "red", "black", 1,
            source_cutouts=sources,
            cache_dir=cache_dir,
            gemini=FakeGeminiClient(),
            rematte_fn=boom_rematte,
        )
    assert RecolorCache(cache_dir).load() == []
```

- [ ] **Step 2: Run tests; confirm import failure**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_pipeline.py -v`
Expected: ImportError on `smm.recolor.pipeline`.

- [ ] **Step 3: Implement pipeline.py**

`src/smm/recolor/pipeline.py`:
```python
"""Cache-first Gemini recolor + RVM rematte orchestration.

Public entry: recolor_for_segment(base, contrast, n, *, source_cutouts=None) -> list[Path].

Lifecycle for one segment:
    1. Load cache; filter for (base, contrast, _PROMPT_VERSION).
    2. If cache supplies >= n entries → return the first n PNG paths.
    3. Else: pick (n - cached) source cutouts (sorted by src_idx, skipping
       already-cached indices) and call Gemini → rematte → cache.write_entry
       for each. Then return the union.

Failure surface:
    Gemini error          → RecolorError (wraps original)
    Rematte error         → RecolorError (wraps original); no cache write
    Source cutout missing → RecolorError with path
    n > pool size         → RecolorError with counts

Concurrency: serial in v1 (see design Q5).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Protocol

from PIL import Image

from smm.paths import CUTOUTS_DIR, RECOLORED_CACHE_DIR
from smm.recolor.cache import CacheError, RecolorCache
from smm.recolor.gemini import GeminiImageClient, GeminiImageGenAIClient
from smm.source_prep.matte import matte_image


_PROMPT_VERSION: int = 1
"""Bump when the prompt template below changes.

Older cache entries remain on disk (they are not auto-pruned), but
RecolorCache.lookup filters them out. To roll back, re-set the constant.
"""


_PROMPT_TEMPLATE = (
    "Recolor this person's outfit to {base_display} top with "
    "{contrast_display} accents. Preserve the pose, face, hair, body, and "
    "background transparency. Photorealistic, fashion editorial style."
)


_SOURCE_FILENAME_RE = re.compile(r"^\d+\.png$", re.IGNORECASE)


class RecolorError(RuntimeError):
    """Raised by recolor_for_segment on any failure (Gemini / rematte / cache / pool size)."""


RematteFn = Callable[[Image.Image], Image.Image]
"""Type alias: takes RGB PIL → returns RGBA PIL. Pipeline injects this so tests
swap RVM for a stub. Production default: smm.source_prep.matte.matte_image."""


def _list_default_source_cutouts() -> list[Path]:
    """Return sorted PNGs in CUTOUTS_DIR matching ^\\d+\\.png$ (skips _preview.png)."""
    if not CUTOUTS_DIR.is_dir():
        raise RecolorError(f"source cutout dir does not exist: {CUTOUTS_DIR}")
    return sorted(
        p for p in CUTOUTS_DIR.iterdir()
        if p.is_file() and _SOURCE_FILENAME_RE.match(p.name)
    )


def _format_color_display(name: str, palette_hex: str | None) -> str:
    """Build the substitution string for {base_display} / {contrast_display}.

    With hex available: 'red (#d01c1f)' — gives Gemini an unambiguous anchor.
    Without (e.g. tests pass a stub palette): just the name.
    """
    if palette_hex:
        return f"{name} ({palette_hex})"
    return name


def recolor_for_segment(
    base: str,
    contrast: str,
    n: int,
    *,
    source_cutouts: list[Path] | None = None,
    cache_dir: Path | None = None,
    gemini: GeminiImageClient | None = None,
    rematte_fn: RematteFn | None = None,
    palette: dict[str, str] | None = None,
) -> list[Path]:
    """Return n PNG paths of cutouts recolored to (base, contrast).

    Cache-first: hits Gemini only for missing entries.

    Args:
        base, contrast: palette keys (lower-case, no underscores).
        n: number of cutouts the caller needs (>= 1).
        source_cutouts: candidate source PNGs. Defaults to all matching
            files under assets/smm/models/cutouts/.
        cache_dir: where the manifest + recolored PNGs live. Defaults to
            assets/smm/recolored_cache/.
        gemini: GeminiImageClient implementation. Defaults to the real
            google-genai adapter.
        rematte_fn: RGB-PIL → RGBA-PIL function. Defaults to
            smm.source_prep.matte.matte_image.
        palette: optional name → hex map; used to build the {base_display} /
            {contrast_display} prompt anchors. Defaults to None (name-only).

    Raises:
        RecolorError on any failure. No partial cache writes on error.
    """
    if n < 1:
        raise RecolorError(f"n must be >= 1; got {n}")

    sources = list(source_cutouts) if source_cutouts is not None else _list_default_source_cutouts()
    if not sources:
        raise RecolorError("source cutout pool is empty — no candidates to recolor")
    sources = sorted(sources)
    for p in sources:
        if not Path(p).is_file():
            raise RecolorError(f"source cutout missing: {p}")

    cache = RecolorCache(cache_dir if cache_dir is not None else RECOLORED_CACHE_DIR)
    cached = cache.lookup(base=base, contrast=contrast, prompt_version=_PROMPT_VERSION)
    cached_indices = {e.src_idx for e in cached}

    # Cache fully covers demand → return the first n cached PNGs.
    if len(cached) >= n:
        return [Path(cache.cache_dir) / e.output_path for e in cached[:n]]

    needed = n - len(cached)
    # Choose deterministic next src_idx values: sorted ascending, skipping cached.
    candidate_indices = [i for i in range(1, len(sources) + 1) if i not in cached_indices]
    if len(candidate_indices) < needed:
        raise RecolorError(
            f"requested {n} cutouts ({needed} fresh + {len(cached)} cached) "
            f"but only {len(candidate_indices)} fresh sources available "
            f"in pool of {len(sources)} for ({base}, {contrast})"
        )

    gemini_client = gemini if gemini is not None else GeminiImageGenAIClient()
    rematte = rematte_fn if rematte_fn is not None else matte_image

    base_display = _format_color_display(base, (palette or {}).get(base))
    contrast_display = _format_color_display(contrast, (palette or {}).get(contrast))
    prompt = _PROMPT_TEMPLATE.format(
        base_display=base_display, contrast_display=contrast_display,
    )

    new_entries = []
    for src_idx in candidate_indices[:needed]:
        src_path = sources[src_idx - 1]
        png_bytes = src_path.read_bytes()
        try:
            rgb_or_rgba = gemini_client.recolor(source_png=png_bytes, prompt=prompt)
        except Exception as e:
            raise RecolorError(
                f"Gemini recolor failed for src_idx={src_idx} "
                f"({base}, {contrast}): {type(e).__name__}: {e}"
            ) from e
        # Gemini may return RGB or RGBA; rematte_fn requires RGB.
        rgb = rgb_or_rgba.convert("RGB")
        try:
            rgba = rematte(rgb)
        except Exception as e:
            raise RecolorError(
                f"rematte failed for src_idx={src_idx} ({base}, {contrast}): "
                f"{type(e).__name__}: {e}"
            ) from e
        if rgba.mode != "RGBA":
            raise RecolorError(
                f"rematte_fn must return mode 'RGBA'; got {rgba.mode!r} "
                f"for src_idx={src_idx}"
            )
        try:
            entry = cache.write_entry(
                rematted_rgba=rgba,
                base=base, contrast=contrast, src_idx=src_idx,
                src_cutout_path=str(src_path),
                gemini_model=getattr(gemini_client, "model",
                                     GeminiImageGenAIClient.DEFAULT_MODEL),
                prompt_version=_PROMPT_VERSION,
            )
        except CacheError as e:
            raise RecolorError(
                f"cache write failed for src_idx={src_idx}: {e}"
            ) from e
        new_entries.append(entry)

    # Return cached + newly written, in src_idx order, capped at n.
    all_entries = sorted(cached + new_entries, key=lambda e: e.src_idx)
    return [Path(cache.cache_dir) / e.output_path for e in all_entries[:n]]
```

- [ ] **Step 4: Run tests; confirm 7 pass**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_recolor_pipeline.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/recolor/pipeline.py tests/test_smm_recolor_pipeline.py
git commit -m "feat(smm-recolor): recolor_for_segment — cache-first Gemini + RVM rematte"
```

---

## Task 7: Public surface — finalise __init__.py + run full SMM suite

**Files:**
- Modify: `src/smm/recolor/__init__.py`

- [ ] **Step 1: Populate the package init with public re-exports**

Replace `src/smm/recolor/__init__.py` contents with:
```python
"""Color-matched model cutouts via Gemini image-edit + persistent cache.

Public surface:
    recolor_for_segment(base, contrast, n, *, source_cutouts=None) -> list[Path]
    RecolorError                — raised on any failure
    RecolorCache, CacheEntry    — for tooling / inspection (e.g. prebake CLI)
    GeminiImageClient           — Protocol; for tests / alternative backends
    GeminiImageGenAIClient      — real google-genai adapter
"""
from __future__ import annotations

from smm.recolor.cache import CacheEntry, CacheError, RecolorCache
from smm.recolor.gemini import GeminiImageClient, GeminiImageGenAIClient
from smm.recolor.pipeline import RecolorError, recolor_for_segment

__all__ = [
    "CacheEntry",
    "CacheError",
    "GeminiImageClient",
    "GeminiImageGenAIClient",
    "RecolorCache",
    "RecolorError",
    "recolor_for_segment",
]
```

- [ ] **Step 2: Add an import-smoke test**

Append to `tests/test_smm_recolor_cache.py`:
```python
def test_recolor_module_exports_public_api():
    from smm.recolor import (
        CacheEntry,
        CacheError,
        GeminiImageClient,
        GeminiImageGenAIClient,
        RecolorCache,
        RecolorError,
        recolor_for_segment,
    )
    assert callable(recolor_for_segment)
    assert isinstance(GeminiImageClient, type)  # Protocol class
    assert issubclass(RecolorError, RuntimeError)
    assert issubclass(CacheError, RuntimeError)
```

- [ ] **Step 3: Run the full SMM unit suite to confirm no regressions**

Run: `PYTHONPATH=src python -m pytest tests/test_smm_*.py -v`
Expected: all green. Recolor adds ~17 new unit tests on top of the prior count (5 cache + 5 pipeline + 4 gemini + 3 matte_image). Plus 1 import-smoke = ~18 new.

- [ ] **Step 4: Commit**

```bash
git add src/smm/recolor/__init__.py tests/test_smm_recolor_cache.py
git commit -m "feat(smm-recolor): public __init__.py — re-export pipeline + cache + Gemini types"
```

---

## Task 8: Real-API integration smoke + spec doc Status update

**Files:**
- Create: `tests/integration/test_smm_recolor_real.py`
- Modify: `src/smm/specs/05-color-matched-models.md`

- [ ] **Step 1: Write the gated integration test**

`tests/integration/test_smm_recolor_real.py`:
```python
"""Real-API integration smoke for smm.recolor.

Renders one (red, black) cutout end-to-end through real Gemini + real RVM.
Costs a Gemini image-edit call (a few cents) + ~5 s wall-clock for RVM weights load + inference.

Gated behind RUN_EXTERNAL=1. Requires:
  - GEMINI_API_KEY in env or PROJECT_ROOT/.env (settings.gemini_api_key)
  - torch + Robust Video Matting weights downloadable via torch.hub
  - At least one source PNG in assets/smm/models/cutouts/ (we use the first)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

requires_external = pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1",
    reason="set RUN_EXTERNAL=1 to run real Gemini + RVM smoke",
)


@requires_external
def test_recolor_for_segment_real(tmp_path):
    from PIL import Image

    from smm.paths import CUTOUTS_DIR
    from smm.pantone import load_palette
    from smm.recolor import RecolorCache, recolor_for_segment

    sources = sorted(p for p in CUTOUTS_DIR.iterdir()
                     if p.is_file() and p.name[0].isdigit() and p.suffix.lower() == ".png")
    assert sources, f"no source cutouts in {CUTOUTS_DIR}"

    cache_dir = tmp_path / "recolored_cache"
    palette = load_palette()

    paths = recolor_for_segment(
        "red", "black", 1,
        source_cutouts=sources[:1],  # just the first source — keep cost low
        cache_dir=cache_dir,
        palette={"red": palette["red"], "black": palette["black"]},
    )
    assert len(paths) == 1
    out = paths[0]
    assert out.is_file()
    img = Image.open(out)
    assert img.mode == "RGBA", f"cache invariant violated: PNG mode is {img.mode!r}"
    # Some pixels must be opaque (RVM kept the person)
    alpha = img.split()[3]
    lo, hi = alpha.getextrema()
    assert hi == 255, f"RVM produced no opaque pixels (alpha extrema {lo}..{hi})"
    # Cache row exists and matches
    rows = RecolorCache(cache_dir).load()
    assert len(rows) == 1
    assert rows[0].base == "red" and rows[0].contrast == "black"
    assert rows[0].rematted is True
    print(f"[smoke] wrote recolored cutout: {out} ({out.stat().st_size} bytes)")
```

- [ ] **Step 2: Run the integration test (only if you have credentials)**

```bash
RUN_EXTERNAL=1 PYTHONPATH=src python -m pytest tests/integration/test_smm_recolor_real.py -v -s
```
Expected: 1 passed, ~5–15 s runtime. If this is the first ever RVM run on the host, add ~10 s for `torch.hub` weight download.

If the test fails because Gemini rejects `gemini-2.5-flash-image`, switch model name in the spec + `GeminiImageGenAIClient.DEFAULT_MODEL` to the current image-edit model and re-run. Document the swap in the commit message.

- [ ] **Step 3: Update the spec doc**

Edit `src/smm/specs/05-color-matched-models.md`:

(a) Add the status line right after the `**Roadmap reference:**` line (before `## Goal`):
```markdown
**Status:** implemented YYYY-MM-DD
```
(replace YYYY-MM-DD with the actual date; the agent running this should fill it in at execution time).

(b) Append a new section before `## Out of scope`:
```markdown
## Module layout

- `src/smm/recolor/cache.py` — `RecolorCache`, `CacheEntry`, `CacheError`. Atomic
  PNG + manifest writes, `lookup(base, contrast, prompt_version)`.
- `src/smm/recolor/gemini.py` — `GeminiImageClient` Protocol +
  `GeminiImageGenAIClient` (google-genai adapter for `gemini-2.5-flash-image`).
- `src/smm/recolor/pipeline.py` — `recolor_for_segment()`, `_PROMPT_VERSION`,
  prompt template.
- `src/smm/source_prep/matte.py` — gains `matte_image(rgb) -> rgba` for the
  single-frame RVM rematte step.
- `tests/test_smm_recolor_cache.py` (12 unit tests + import smoke)
- `tests/test_smm_recolor_gemini.py` (4 SDK-mock unit tests)
- `tests/test_smm_recolor_pipeline.py` (7 orchestration tests with injected fakes)
- `tests/integration/test_smm_recolor_real.py` (1 gated `RUN_EXTERNAL=1` smoke)
```

- [ ] **Step 4: Run the entire SMM suite end-to-end (unit + gated integration)**

```bash
PYTHONPATH=src python -m pytest tests/test_smm_*.py -v
RUN_EXTERNAL=1 PYTHONPATH=src python -m pytest tests/integration/test_smm_recolor_real.py -v
```
Expected: full unit suite green; integration smoke green when `RUN_EXTERNAL=1` is set.

- [ ] **Step 5: Commit**

```bash
git add tests/integration/test_smm_recolor_real.py \
        src/smm/specs/05-color-matched-models.md
git commit -m "docs(smm-recolor): mark sub-spec 05 implemented; add gated RUN_EXTERNAL smoke"
```

---

## Self-Review Checklist (controller runs this before dispatch)

**Spec coverage** (each row in `src/smm/specs/05-color-matched-models.md`):
- [x] Public API `recolor_for_segment(base, contrast, n, *, source_cutouts=None) -> list[Path]` — Task 6
- [x] Cache layout `assets/smm/recolored_cache/manifest.json` + `<base>__<contrast>/NN.png` — Tasks 1+3
- [x] Manifest entry shape (lines 47-58) — Task 1 (`CacheEntry`), Task 3 (`write_entry`)
- [x] Lookup flow steps 1-6 (lines 60-68) — Task 6 (`recolor_for_segment` body)
- [x] Gemini call: `gemini-2.5-flash-image` — Task 5 `GeminiImageGenAIClient.DEFAULT_MODEL`
- [x] Prompt template (lines 73-77) — Task 6 `_PROMPT_TEMPLATE`
- [x] RVM rematte mandatory before write — Task 4 (`matte_image`) + Task 6 (rematte before `write_entry`) + Task 3 (`write_entry` rejects non-RGBA)
- [x] `prompt_version` invalidation — Task 1 (`CacheEntry.prompt_version`), Task 2 (`lookup` filters), Task 6 (`_PROMPT_VERSION`)
- [x] Tests: 5 cache + 5 pipeline + gated integration — Tasks 2+3 cover 5 cache (lookup hit, miss, version, no-cross, malformed = 5; plus 5 write_entry tests = 10 total cache, exceeding spec); Task 6 covers 5+ pipeline; Task 8 covers gated integration
- [x] Failure: Gemini API failure → RecolorError, atomic — Task 6 test `test_recolor_gemini_failure_raises_recolor_error`
- [x] Failure: RVM rematte failure → RecolorError, gemini output discarded — Task 6 test `test_recolor_rematte_failure_raises_recolor_error`
- [x] Failure: source cutout missing → RecolorError — Task 6 (input validation in `recolor_for_segment`)
- [x] Failure: `n` larger than pool → raise — Task 6 test `test_recolor_insufficient_source_cutouts_raises`

**Placeholder scan:**
- [x] No `TBD`, `TODO`, "implement later", or "fill in" in any task body
- [x] Every code step has the actual code (no "similar to Task N" handwaves)
- [x] Every test step has the test code
- [x] Both fixture files generated explicitly in Task 1 Step 1

**Type consistency:**
- [x] `CacheEntry` field names + types match across Task 1 (definition), Task 3 (constructor in `write_entry`), and Task 6 (consumer reads `e.src_idx`, `e.output_path`)
- [x] `RecolorCache.write_entry(*, rematted_rgba, base, contrast, src_idx, src_cutout_path, gemini_model, prompt_version)` signature matches between Task 3 implementation, Task 3 tests, and Task 6 caller
- [x] `RecolorCache.lookup(*, base, contrast, prompt_version)` signature matches between Task 2 implementation and Task 6 caller
- [x] `GeminiImageClient.recolor(*, source_png: bytes, prompt: str) -> Image.Image` Protocol signature matches between Task 5 (Protocol + adapter) and Task 6 (caller + `FakeGeminiClient` test stub) and Task 6 (`BoomGemini` stub)
- [x] `RematteFn = Callable[[Image.Image], Image.Image]` matches between Task 4 (`matte_image` real impl), Task 6 (`_fake_rematte`, `tracked_rematte`, `boom_rematte` stubs), and Task 6 (default fallback)
- [x] `_PROMPT_VERSION` constant is the same name in Task 6 implementation, Task 6 tests, and the design Q7 recommendation
- [x] `RECOLORED_CACHE_DIR` constant lives in `paths.py` (Task 1) and is consumed via `from smm.paths import RECOLORED_CACHE_DIR` in Task 6

**Cross-task invariants:**
- [x] No code path writes to the cache without first calling `rematte_fn` (Task 6 sequencing) AND `RecolorCache.write_entry` rejects non-RGBA (Task 3) — double-locked
- [x] No non-Protocol direct dependency on `google.genai` outside `gemini.py` — `pipeline.py` only imports the Protocol + adapter class

---

## Test count target

- Task 1: 2 tests (CacheEntry frozen, missing manifest → empty)
- Task 2: 5 tests (lookup hit/miss/version/cross-pair/malformed)
- Task 3: 5 tests (write+manifest, RGBA enforced, append, invalid key, round-trip)
- Task 4: 3 unit + 1 gated `RUN_RVM=1` (matte_image)
- Task 5: 4 tests (Gemini SDK mocked: happy path, default model, no-image response, transport wrap)
- Task 6: 7 tests (all-cached, partial, manifest metadata, rematte-before-write, insufficient pool, Gemini failure, rematte failure)
- Task 7: 1 import-smoke
- Task 8: 1 gated `RUN_EXTERNAL=1` integration
- **Total unit:** 27 new
- **Gated:** 2 (`RUN_RVM=1`, `RUN_EXTERNAL=1`)

Pre-merge SMM suite: ~250 → ~277 passing + 5–6 skipped (existing 4 gates + 2 new).

---

## Branch + merge strategy

- Branch: `smm-recolor` off `main` HEAD `00eb4cc`
- Per-task two-stage review (spec compliance → code quality) via subagent-driven-development
- Final code review over the whole branch before merge
- `--no-ff` merge to main (matches bootstrap / cleanup-v1 / cleanup-v2 / extractor / heygen / silence-trim pattern)
- Update `~/.claude/projects/.../memory/project_color_combos_smm.md` and add a session handoff note after merge

---

## Pre-flight checks before dispatching Task 1

Run these once to confirm the environment is ready (NOT part of any task — just a sanity gate for the human controller):

```bash
# Confirm source cutout pool exists and has the expected files
ls assets/smm/models/cutouts/ | grep -E '^[0-9]+\.png$' | wc -l   # expect 10
# Confirm google-genai SDK is importable
PYTHONPATH=src python -c "from google import genai; from google.genai import types; print(types.Part.from_bytes)"
# Confirm settings.gemini_api_key resolves (skip if you only plan to run unit tests)
PYTHONPATH=src python -c "from src.config import settings; print(bool(settings.gemini_api_key))"
# Confirm torch is importable (matte_image will lazy-import it; tests stub the model)
PYTHONPATH=src python -c "import torch; print(torch.__version__)"
```
