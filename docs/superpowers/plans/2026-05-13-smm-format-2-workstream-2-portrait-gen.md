# SMM format-2 — workstream 2 (portrait generation) — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up `src/smm/format2/portrait_gen.py` + a dedicated `Format2PortraitCache` so the orchestrator (WS5) can call `generate_seasonal_portraits(photo, *, cache_dir, gemini, prompt_version) -> dict[str, Path]` and get back four cached, RGBA-encoded seasonal portraits (`summer`, `spring`, `autumn`, `winter`). Cache-keyed by `(sha256(photo bytes), season, prompt_version, gemini_model)` so prompt edits and model upgrades invalidate stale entries automatically. No silent fallbacks — any Gemini failure on any season raises `Format2PortraitError` and aborts the whole call.

**Architecture:** Two new modules under `src/smm/format2/`:
- `portrait_cache.py` (~110 LOC) — `Format2PortraitCache` + `PortraitCacheEntry` + `PortraitCacheError`. Modeled on `smm.recolor.cache.RecolorCache` but **with a different on-disk schema** keyed by photo-sha (truncated) + season. Reasons for not reusing `RecolorCache` directly are in §"Deliberate divergence from spec" below.
- `portrait_gen.py` (~120 LOC) — `generate_seasonal_portraits()` + `photo_hash()` + `Format2PortraitError`. Uses the existing `smm.recolor.gemini.GeminiImageClient` Protocol for dependency injection.

Tests live flat in `tests/` with the existing `test_smm_format2_*.py` prefix convention. No new third-party dependencies.

**Tech Stack:** Python 3.11, dataclasses, `hashlib.sha256`, Pillow, pytest. Reuses `smm.recolor.gemini.GeminiImageGenAIClient` and `smm.recolor.gemini.GeminiImageClient` (Protocol).

**Spec:** `docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md` (§"Portrait generation", lines 244–280).

**Branch:** `smm-format2-ws2-portraits`, off `a9cc418` (WS1 merge commit).

---

## Deliberate divergence from spec

The spec § "Portrait generation" says:

> Reuses `smm.recolor.cache.RecolorCache` with namespace `format2_portraits`.

The actual `RecolorCache` API at `src/smm/recolor/cache.py:40-217` does **not** accept a namespace parameter. Its key schema is `(base, contrast, src_idx, prompt_version, gemini_model)` and its `write_entry()` requires `rematted_rgba.mode == "RGBA"` (the RVM-rematte invariant from sub-spec 05). Format-2 portraits have neither concept — there is **one photo per call** (no `src_idx` pool), no `(base, contrast)` palette pairing, and no RVM rematte stage (portraits go into rectangular quadrants per spec §"Portrait generation" line 251). Shoehorning portraits into the recolor schema would (a) abuse `base`/`contrast` slots with photo-sha and season strings, and (b) force a no-op RVM step or weaken the invariant in `RecolorCache.write_entry()`.

**Decision:** write a small parallel `Format2PortraitCache` (~110 LOC) mirroring the proven RecolorCache pattern (atomic PNG + manifest, version-bump invalidation, no caller-built paths). Keeps format-1 and format-2 evolution decoupled. The plan flags this in Task 1 so the spec-compliance reviewer doesn't flag it as a spec violation.

---

## File structure

**Created**
- `src/smm/format2/portrait_cache.py` — `Format2PortraitCache`, `PortraitCacheEntry`, `PortraitCacheError`.
- `src/smm/format2/portrait_gen.py` — `generate_seasonal_portraits`, `photo_hash`, `Format2PortraitError`.
- `tests/test_smm_format2_portrait_cache.py` — cache I/O, lookup filters, atomic write, malformed manifest.
- `tests/test_smm_format2_portrait_gen.py` — photo_hash, all-cache-hit, cache-miss with Gemini, partial-cache, failure, version invalidation.
- `tests/fixtures/smm/format2/reference_photo.png` — 16×16 valid PNG used by gen tests.

**Modified**
- `src/smm/paths.py` — append 1 constant: `FORMAT2_PORTRAITS_CACHE_DIR`.
- `src/smm/format2/__init__.py` — re-export the new public surface.

**Out of scope (handled by WS3 / WS5)**
- The RVM matte stage for the speaker template (WS3).
- The orchestrator that wires `generate_seasonal_portraits()` into a per-reel run (WS5).
- A `Format2Error(stage, run_dir, cause)` umbrella exception — WS5 introduces it and wraps `Format2PortraitError`.

---

## Task 1: `FORMAT2_PORTRAITS_CACHE_DIR` path constant + `Format2PortraitCache` module

**Files:**
- Modify: `src/smm/paths.py` (append 1 constant after line 34)
- Create: `src/smm/format2/portrait_cache.py`
- Create: `tests/test_smm_format2_portrait_cache.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_smm_format2_portrait_cache.py`:

```python
"""Format2PortraitCache: I/O contract for the per-celebrity seasonal portrait cache.

Mirrors smm.recolor.cache.RecolorCache's proven pattern (atomic write,
version-bump invalidation, no caller-built paths) but with a key shape
appropriate for format-2 (photo-sha + season, no base/contrast/src_idx).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from smm.format2.portrait_cache import (
    Format2PortraitCache,
    PortraitCacheEntry,
    PortraitCacheError,
)
from smm.paths import FORMAT2_PORTRAITS_CACHE_DIR


def _make_rgba(color=(120, 80, 60, 255)) -> Image.Image:
    return Image.new("RGBA", (16, 16), color)


def test_default_cache_dir_constant_under_assets_smm():
    assert FORMAT2_PORTRAITS_CACHE_DIR.name == "format2_portraits_cache"
    assert FORMAT2_PORTRAITS_CACHE_DIR.parent.name == "smm"


def test_load_empty_cache_returns_empty_list(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    assert cache.load() == []


def test_write_then_lookup_roundtrip(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    entry = cache.write_entry(
        rgba=_make_rgba(),
        photo_sha="abc123def456" + "0" * 52,  # full sha256-length string
        season="summer",
        gemini_model="gemini-2.5-flash-image",
        prompt_version=1,
    )
    assert isinstance(entry, PortraitCacheEntry)
    assert entry.season == "summer"
    assert entry.gemini_model == "gemini-2.5-flash-image"
    assert entry.prompt_version == 1

    hits = cache.lookup(
        photo_sha="abc123def456" + "0" * 52,
        season="summer",
        prompt_version=1,
        gemini_model="gemini-2.5-flash-image",
    )
    assert len(hits) == 1
    assert hits[0].photo_sha.startswith("abc123def456")
    # Returned output_path is repo-relative-to-cache; absolute file exists.
    on_disk = cache.cache_dir / hits[0].output_path
    assert on_disk.is_file()


def test_lookup_misses_on_different_photo(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    hits = cache.lookup(photo_sha="b" * 64, season="summer", prompt_version=1, gemini_model="g")
    assert hits == []


def test_lookup_misses_on_different_season(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    hits = cache.lookup(photo_sha="a" * 64, season="winter", prompt_version=1, gemini_model="g")
    assert hits == []


def test_lookup_filters_stale_prompt_version(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    # Same (photo, season, model) but new prompt_version → no hits
    hits = cache.lookup(photo_sha="a" * 64, season="summer", prompt_version=2, gemini_model="g")
    assert hits == []


def test_lookup_filters_stale_gemini_model(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="gemini-2.5-flash-image", prompt_version=1,
    )
    hits = cache.lookup(
        photo_sha="a" * 64, season="summer", prompt_version=1,
        gemini_model="gemini-3.0-experimental",
    )
    assert hits == []


def test_write_rejects_non_rgba_image(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    with pytest.raises(PortraitCacheError, match="RGBA"):
        cache.write_entry(
            rgba=Image.new("RGB", (16, 16)),
            photo_sha="a" * 64, season="summer",
            gemini_model="g", prompt_version=1,
        )


def test_write_rejects_unknown_season(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    with pytest.raises(PortraitCacheError, match="season"):
        cache.write_entry(
            rgba=_make_rgba(),
            photo_sha="a" * 64, season="monsoon",
            gemini_model="g", prompt_version=1,
        )


def test_write_rejects_short_photo_sha(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    with pytest.raises(PortraitCacheError, match="photo_sha"):
        cache.write_entry(
            rgba=_make_rgba(),
            photo_sha="short", season="summer",
            gemini_model="g", prompt_version=1,
        )


def test_on_disk_layout_uses_truncated_sha_subdir(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    sha = "abcdef0123456789" * 4
    entry = cache.write_entry(
        rgba=_make_rgba(), photo_sha=sha, season="summer",
        gemini_model="g", prompt_version=1,
    )
    assert entry.output_path == f"{sha[:12]}/summer.png"
    assert (cache.cache_dir / sha[:12] / "summer.png").is_file()


def test_rewrite_same_key_overwrites_in_place(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(color=(1, 1, 1, 255)),
        photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    cache.write_entry(
        rgba=_make_rgba(color=(2, 2, 2, 255)),
        photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    # Single manifest row, latest PNG content
    entries = cache.load()
    assert len(entries) == 1
    img = Image.open(cache.cache_dir / entries[0].output_path)
    assert img.getpixel((0, 0)) == (2, 2, 2, 255)


def test_load_raises_on_malformed_json(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text("not json", encoding="utf-8")
    cache = Format2PortraitCache(cache_dir)
    with pytest.raises(PortraitCacheError):
        cache.load()


def test_load_raises_when_manifest_root_not_a_list(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text(json.dumps({"oops": "dict"}), encoding="utf-8")
    cache = Format2PortraitCache(cache_dir)
    with pytest.raises(PortraitCacheError, match="array"):
        cache.load()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_cache.py -v`
Expected: FAIL — `ImportError: cannot import name 'FORMAT2_PORTRAITS_CACHE_DIR' from 'smm.paths'` (or similar — the cache module doesn't exist yet).

- [ ] **Step 3: Add the path constant**

Append to `src/smm/paths.py` after line 34 (after `SEASON_PROMPTS_PATH`):

```python

# Format-2 portrait cache (workstream 2). One Gemini-stylized PNG per
# (photo_sha[:12], season). Keyed in the manifest by full sha + season +
# prompt_version + gemini_model. Gitignored on disk; rebuilds on first run.
FORMAT2_PORTRAITS_CACHE_DIR = ASSETS / "smm" / "format2_portraits_cache"
```

- [ ] **Step 4: Implement `portrait_cache.py`**

Create `src/smm/format2/portrait_cache.py`:

```python
"""Persistent cache for Gemini-stylized seasonal portraits (format-2 reels).

Layout under cache_dir (default: assets/smm/format2_portraits_cache/):
    manifest.json                          — list[dict] of PortraitCacheEntry rows
    <photo_sha[:12]>/<season>.png          — RGBA stylized portrait

The cache is the only writer of these paths; callers read PNGs via
`output_path` returned from `lookup()`.

Patterned on smm.recolor.cache.RecolorCache (same atomic-write / manifest
discipline) but with a key shape appropriate for format-2 (single photo,
one PNG per season). See docs/superpowers/plans/2026-05-13-smm-format-2-
workstream-2-portrait-gen.md §"Deliberate divergence from spec".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from smm.format2.seasons import SEASON_ORDER


class PortraitCacheError(RuntimeError):
    """Raised on cache I/O failures or invalid input arguments."""


@dataclass(frozen=True)
class PortraitCacheEntry:
    """One row of manifest.json. Order matters: keep stable for forward-compat."""

    key: str              # f"{photo_sha[:12]}__{season}"
    photo_sha: str        # full sha256 hex of the source photo (64 chars)
    season: str           # one of SEASON_ORDER
    output_path: str      # cache-dir-relative POSIX path, e.g. "abcdef012345/summer.png"
    gemini_model: str
    prompt_version: int
    created_at: str       # ISO 8601 UTC, "YYYY-MM-DDTHH:MM:SSZ"


_SHA_HEX_LEN = 64
_SHA_DIR_LEN = 12


class Format2PortraitCache:
    """Owner of one on-disk manifest + the PNG sub-tree under it.

    Pure I/O — no Gemini, no rematte. Caller is responsible for producing
    an RGBA PIL image before calling write_entry().
    """

    MANIFEST_NAME = "manifest.json"

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    @property
    def manifest_path(self) -> Path:
        return self.cache_dir / self.MANIFEST_NAME

    def load(self) -> list[PortraitCacheEntry]:
        """Read manifest.json. Returns [] if file does not exist.

        Raises PortraitCacheError on malformed JSON or missing required fields.
        """
        if not self.manifest_path.is_file():
            return []
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise PortraitCacheError(
                f"cannot read manifest {self.manifest_path}: {e}"
            ) from e
        if not isinstance(raw, list):
            raise PortraitCacheError(
                f"manifest {self.manifest_path} root must be a JSON array; "
                f"got {type(raw).__name__}"
            )
        entries: list[PortraitCacheEntry] = []
        for i, row in enumerate(raw):
            if not isinstance(row, dict):
                raise PortraitCacheError(
                    f"manifest entry {i} must be an object; got {type(row).__name__}"
                )
            try:
                entries.append(PortraitCacheEntry(**row))
            except TypeError as e:
                raise PortraitCacheError(f"manifest entry {i} malformed: {e}") from e
        return entries

    def lookup(
        self,
        *,
        photo_sha: str,
        season: str,
        prompt_version: int,
        gemini_model: str,
    ) -> list[PortraitCacheEntry]:
        """Return entries matching the full 4-tuple key.

        Rows that disagree on `prompt_version` or `gemini_model` are filtered
        so an asset/model upgrade never silently serves stale PNGs.
        """
        return [
            e for e in self.load()
            if e.photo_sha == photo_sha
            and e.season == season
            and e.prompt_version == prompt_version
            and e.gemini_model == gemini_model
        ]

    def write_entry(
        self,
        *,
        rgba: Image.Image,
        photo_sha: str,
        season: str,
        gemini_model: str,
        prompt_version: int,
    ) -> PortraitCacheEntry:
        """Atomically write the PNG + append/replace a manifest row.

        Pre-conditions enforced here:
          * rgba.mode == "RGBA"
          * season in SEASON_ORDER
          * len(photo_sha) == 64 (sha256 hex)
        """
        if rgba.mode != "RGBA":
            raise PortraitCacheError(
                f"rgba must be mode 'RGBA' (got {rgba.mode!r})"
            )
        if season not in SEASON_ORDER:
            raise PortraitCacheError(
                f"unknown season {season!r}; expected one of {SEASON_ORDER}"
            )
        if not isinstance(photo_sha, str) or len(photo_sha) != _SHA_HEX_LEN:
            raise PortraitCacheError(
                f"photo_sha must be a {_SHA_HEX_LEN}-char sha256 hex string; "
                f"got len={len(photo_sha) if isinstance(photo_sha, str) else 'non-str'}"
            )

        sub_dir = photo_sha[:_SHA_DIR_LEN]
        png_rel = f"{sub_dir}/{season}.png"
        png_abs = self.cache_dir / sub_dir / f"{season}.png"
        png_abs.parent.mkdir(parents=True, exist_ok=True)

        # Atomic PNG write via .tmp + replace.
        tmp_png = png_abs.with_suffix(png_abs.suffix + ".tmp")
        try:
            rgba.save(tmp_png, format="PNG")
        except OSError as e:
            if tmp_png.exists():
                try:
                    tmp_png.unlink()
                except OSError:
                    pass
            raise PortraitCacheError(f"failed to write {tmp_png}: {e}") from e
        try:
            tmp_png.replace(png_abs)
        except OSError as e:
            if tmp_png.exists():
                try:
                    tmp_png.unlink()
                except OSError:
                    pass
            raise PortraitCacheError(
                f"failed to atomic-rename {tmp_png} -> {png_abs}: {e}"
            ) from e

        entry = PortraitCacheEntry(
            key=f"{sub_dir}__{season}",
            photo_sha=photo_sha,
            season=season,
            output_path=png_rel,
            gemini_model=gemini_model,
            prompt_version=prompt_version,
            created_at=datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        # Atomic manifest rewrite. Replace any prior row with the same key so
        # re-renders under the same prompt/model leave one row per (photo, season).
        existing = [e for e in self.load() if e.key != entry.key]
        existing.append(entry)
        manifest_rows = [asdict(e) for e in existing]
        tmp_manifest = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        try:
            tmp_manifest.write_text(
                json.dumps(manifest_rows, indent=2), encoding="utf-8"
            )
            tmp_manifest.replace(self.manifest_path)
        except OSError as e:
            if tmp_manifest.exists():
                try:
                    tmp_manifest.unlink()
                except OSError:
                    pass
            raise PortraitCacheError(
                f"failed to write manifest {self.manifest_path}: {e}"
            ) from e

        return entry
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_cache.py -v`
Expected: 14 passed.

- [ ] **Step 6: Commit**

```bash
git add src/smm/paths.py \
        src/smm/format2/portrait_cache.py \
        tests/test_smm_format2_portrait_cache.py
git commit -m "feat(smm-format2): Format2PortraitCache + path constant"
```

---

## Task 2: `photo_hash` helper + `generate_seasonal_portraits` skeleton

**Files:**
- Create: `src/smm/format2/portrait_gen.py`
- Create: `tests/test_smm_format2_portrait_gen.py`
- Create: `tests/fixtures/smm/format2/reference_photo.png`

This task establishes the public surface (`generate_seasonal_portraits`, `photo_hash`, `Format2PortraitError`) with a NotImplementedError stub for the season loop. Subsequent tasks fill in the body in two TDD-friendly halves: all-cache-hit (Task 3) and cache-miss (Task 4).

- [ ] **Step 1: Create the reference photo fixture**

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from PIL import Image
out = Path("tests/fixtures/smm/format2/reference_photo.png")
out.parent.mkdir(parents=True, exist_ok=True)
# Distinct from the existing sample_photo.jpg so hash-stability tests
# can prove the function differentiates input files.
Image.new("RGB", (16, 16), color=(180, 120, 90)).save(out, "PNG")
PY
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_smm_format2_portrait_gen.py` (Task 2 portion only — later tasks append more tests to the same file):

```python
"""generate_seasonal_portraits + photo_hash contract.

The public surface lives in smm.format2.portrait_gen. Workstream 2 implements
the cache-keyed Gemini stylize loop; workstream 5 (orchestrator) wires it
into the per-reel pipeline.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from smm.format2.portrait_gen import (
    Format2PortraitError,
    generate_seasonal_portraits,
    photo_hash,
)
from smm.format2.seasons import SEASON_ORDER

FIXTURE_DIR = Path("tests/fixtures/smm/format2")
REF_PHOTO = FIXTURE_DIR / "reference_photo.png"
SAMPLE_PHOTO = FIXTURE_DIR / "sample_photo.jpg"  # committed by WS1


# ---------------------------------------------------------------------------
# photo_hash
# ---------------------------------------------------------------------------

def test_photo_hash_is_64_char_sha256_hex():
    h = photo_hash(REF_PHOTO)
    assert isinstance(h, str)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_photo_hash_deterministic_for_same_bytes(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    payload = REF_PHOTO.read_bytes()
    a.write_bytes(payload)
    b.write_bytes(payload)
    assert photo_hash(a) == photo_hash(b)


def test_photo_hash_differs_across_files():
    assert photo_hash(REF_PHOTO) != photo_hash(SAMPLE_PHOTO)


def test_photo_hash_matches_hashlib_sha256_of_file_bytes():
    expected = hashlib.sha256(REF_PHOTO.read_bytes()).hexdigest()
    assert photo_hash(REF_PHOTO) == expected


def test_photo_hash_raises_on_missing_file(tmp_path):
    with pytest.raises(Format2PortraitError, match="not found"):
        photo_hash(tmp_path / "nope.png")


# ---------------------------------------------------------------------------
# generate_seasonal_portraits — signature smoke
# ---------------------------------------------------------------------------

def test_generate_seasonal_portraits_signature_accepts_kwargs(tmp_path):
    """Stub: function should be callable with the documented signature.

    Body is implemented in Task 3 (all-cache-hit) + Task 4 (cache-miss);
    this test guards the contract.
    """
    # We expect NotImplementedError until Task 3 lands; raise type guards
    # against accidental renames in subsequent tasks.
    with pytest.raises(NotImplementedError):
        generate_seasonal_portraits(
            photo=REF_PHOTO,
            cache_dir=tmp_path / "cache",
            gemini=None,
            prompt_version=None,
        )
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_gen.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'smm.format2.portrait_gen'`.

- [ ] **Step 4: Implement the skeleton**

Create `src/smm/format2/portrait_gen.py`:

```python
"""Seasonal portrait generation for format-2 reels.

Given one reference photo + the four-season prompt set, produce four
Gemini-stylized RGBA PNGs (one per season), cached by
(photo_sha, season, prompt_version, gemini_model). No silent fallback:
any Gemini failure on any season raises Format2PortraitError and aborts.

Workstream 5 (orchestrator) calls generate_seasonal_portraits() during
stage B and feeds the returned paths into the compositor's collage + reveal
overlay rendering.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional

from smm.format2.portrait_cache import Format2PortraitCache
from smm.format2.seasons import SEASON_ORDER
from smm.paths import FORMAT2_PORTRAITS_CACHE_DIR
from smm.recolor.gemini import GeminiImageClient

_log = logging.getLogger(__name__)


class Format2PortraitError(RuntimeError):
    """Raised on photo-read or per-season Gemini/cache failures.

    Workstream 5 will wrap this in `Format2Error("portraits", run_dir, cause)`
    at the orchestrator boundary.
    """


def photo_hash(photo: Path) -> str:
    """Return the SHA-256 hex digest of `photo`'s raw bytes.

    Hashes file bytes (not decoded pixel data) so re-encoding the same
    image — even losslessly — produces a different identity, which is
    the desired cache-invalidation behavior.
    """
    p = Path(photo)
    try:
        data = p.read_bytes()
    except FileNotFoundError as e:
        raise Format2PortraitError(f"photo not found: {p}") from e
    except OSError as e:
        raise Format2PortraitError(f"cannot read photo {p}: {e}") from e
    return hashlib.sha256(data).hexdigest()


def generate_seasonal_portraits(
    photo: Path,
    *,
    cache_dir: Optional[Path] = None,
    gemini: Optional[GeminiImageClient] = None,
    prompt_version: Optional[int] = None,
) -> dict[str, Path]:
    """Generate (or fetch from cache) one stylized portrait per season.

    Args:
        photo: path to the source reference image.
        cache_dir: where the persistent cache lives. Defaults to
            FORMAT2_PORTRAITS_CACHE_DIR.
        gemini: GeminiImageClient implementation. If None, a real
            GeminiImageGenAIClient is instantiated lazily on first cache miss.
        prompt_version: integer version of the season prompts. If None,
            taken from `assets/smm/seasons.json` via
            `smm.format2.seasons.prompt_version()`.

    Returns:
        dict mapping season name → absolute Path to RGBA PNG.

    Raises:
        Format2PortraitError on photo read failure, Gemini failure,
            or cache write failure. Partial cache state may persist
            (next call resumes from where the failure occurred).
    """
    raise NotImplementedError("filled in by Task 3 + Task 4")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_gen.py -v`
Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add src/smm/format2/portrait_gen.py \
        tests/test_smm_format2_portrait_gen.py \
        tests/fixtures/smm/format2/reference_photo.png
git commit -m "feat(smm-format2): photo_hash + generate_seasonal_portraits skeleton"
```

---

## Task 3: All-cache-hit path (no Gemini call)

**Files:**
- Modify: `src/smm/format2/portrait_gen.py`
- Modify: `tests/test_smm_format2_portrait_gen.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_portrait_gen.py`:

```python


# ---------------------------------------------------------------------------
# Task 3 — all-cache-hit path
# ---------------------------------------------------------------------------

class _RecordingGeminiClient:
    """GeminiImageClient stub. Tracks every call and returns a canned RGB.

    Lives at module scope (not inside a single test) so multiple tests can
    share the stub setup without copy-paste.
    """

    def __init__(self, *, model: str = "fake-gemini-1") -> None:
        self.model = model
        self.calls: list[dict] = []

    def recolor(self, *, source_png: bytes, prompt: str):
        self.calls.append({"prompt": prompt, "src_len": len(source_png)})
        return Image.new("RGB", (16, 16), (50, 80, 110))


def _seed_full_cache(cache_dir: Path, photo: Path, *, model: str, version: int) -> None:
    """Pre-populate the cache with all 4 seasons for `photo`."""
    from smm.format2.portrait_cache import Format2PortraitCache
    cache = Format2PortraitCache(cache_dir)
    sha = photo_hash(photo)
    for season in SEASON_ORDER:
        cache.write_entry(
            rgba=Image.new("RGBA", (16, 16), (10, 10, 10, 255)),
            photo_sha=sha,
            season=season,
            gemini_model=model,
            prompt_version=version,
        )


def test_all_cache_hit_skips_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    assert gemini.calls == []
    assert set(paths.keys()) == set(SEASON_ORDER)
    for p in paths.values():
        assert p.is_file()


def test_all_cache_hit_returns_dict_keyed_by_season_in_order(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    # Python dicts are insertion-ordered (3.7+). Verify season order.
    assert tuple(paths.keys()) == SEASON_ORDER
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_gen.py -v -k all_cache_hit`
Expected: FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement the cache-hit path**

Replace the body of `generate_seasonal_portraits` in `src/smm/format2/portrait_gen.py`:

```python
def generate_seasonal_portraits(
    photo: Path,
    *,
    cache_dir: Optional[Path] = None,
    gemini: Optional[GeminiImageClient] = None,
    prompt_version: Optional[int] = None,
) -> dict[str, Path]:
    """Generate (or fetch from cache) one stylized portrait per season.

    See module docstring for the full contract.
    """
    cache_dir_p = Path(cache_dir) if cache_dir is not None else FORMAT2_PORTRAITS_CACHE_DIR
    cache = Format2PortraitCache(cache_dir_p)

    photo_p = Path(photo)
    sha = photo_hash(photo_p)

    if prompt_version is None:
        # Local import keeps the module importable in environments where
        # seasons.json is absent (test isolation).
        from smm.format2.seasons import prompt_version as _pv
        prompt_version = _pv()

    # We need the gemini model name for cache key construction even on cache hits
    # (we filter by model in lookup). Lazy-instantiate only when first needed.
    _gemini: Optional[GeminiImageClient] = gemini
    model_name = _gemini.model if _gemini is not None else _default_model_name()

    results: dict[str, Path] = {}
    for season in SEASON_ORDER:
        hits = cache.lookup(
            photo_sha=sha,
            season=season,
            prompt_version=prompt_version,
            gemini_model=model_name,
        )
        if hits:
            results[season] = (cache.cache_dir / hits[0].output_path).resolve()
            continue
        # Cache-miss path filled in by Task 4.
        raise NotImplementedError("cache-miss path filled in by Task 4")

    return results


def _default_model_name() -> str:
    """Return the model name that GeminiImageGenAIClient() would use by default.

    Pulled out so cache lookups can compute the same model string before
    a Gemini client is instantiated (lazy-init on first cache miss).
    """
    from smm.recolor.gemini import GeminiImageGenAIClient
    return GeminiImageGenAIClient.DEFAULT_MODEL
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_gen.py -v -k all_cache_hit`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/portrait_gen.py \
        tests/test_smm_format2_portrait_gen.py
git commit -m "feat(smm-format2): generate_seasonal_portraits all-cache-hit path"
```

---

## Task 4: Cache-miss path (Gemini called, result cached)

**Files:**
- Modify: `src/smm/format2/portrait_gen.py`
- Modify: `tests/test_smm_format2_portrait_gen.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_portrait_gen.py`:

```python


# ---------------------------------------------------------------------------
# Task 4 — cache-miss path
# ---------------------------------------------------------------------------

def test_cache_miss_invokes_gemini_per_missing_season(tmp_path):
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    assert len(gemini.calls) == 4
    assert set(paths.keys()) == set(SEASON_ORDER)
    # Each output PNG written to disk and is RGBA
    for p in paths.values():
        assert p.is_file()
        from PIL import Image as _Img
        with _Img.open(p) as im:
            assert im.mode == "RGBA"


def test_cache_miss_writes_to_cache_with_correct_key(tmp_path):
    from smm.format2.portrait_cache import Format2PortraitCache
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=7,
    )
    cache = Format2PortraitCache(cache_dir)
    rows = cache.load()
    assert len(rows) == 4
    seasons = {r.season for r in rows}
    assert seasons == set(SEASON_ORDER)
    for r in rows:
        assert r.gemini_model == "fake-gemini-1"
        assert r.prompt_version == 7
        assert r.photo_sha == photo_hash(REF_PHOTO)


def test_cache_miss_passes_correct_prompt_per_season(tmp_path):
    from smm.format2.seasons import get_seasons
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    _, seasons_map = get_seasons()
    sent_prompts = [c["prompt"] for c in gemini.calls]
    # Calls happen in SEASON_ORDER; prompts must match.
    expected = [seasons_map[s].prompt for s in SEASON_ORDER]
    assert sent_prompts == expected


def test_cache_miss_sends_png_bytes_to_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    # Each call should have non-empty source_png bytes
    for call in gemini.calls:
        assert call["src_len"] > 0


def test_partial_cache_miss_only_calls_gemini_for_missing(tmp_path):
    """Pre-seed 2 of 4 seasons; expect Gemini called twice for the rest."""
    cache_dir = tmp_path / "cache"
    from smm.format2.portrait_cache import Format2PortraitCache
    sha = photo_hash(REF_PHOTO)
    cache = Format2PortraitCache(cache_dir)
    for s in ("summer", "spring"):
        cache.write_entry(
            rgba=Image.new("RGBA", (16, 16), (1, 2, 3, 255)),
            photo_sha=sha, season=s,
            gemini_model="fake-gemini-1", prompt_version=1,
        )
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    # Two cache hits, two Gemini calls
    assert len(gemini.calls) == 2
    # Calls should be for autumn + winter, in SEASON_ORDER
    _, seasons_map = __import__("smm.format2.seasons", fromlist=["get_seasons"]).get_seasons()
    expected_prompts = [seasons_map["autumn"].prompt, seasons_map["winter"].prompt]
    assert [c["prompt"] for c in gemini.calls] == expected_prompts
    assert tuple(paths.keys()) == SEASON_ORDER
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_gen.py -v -k cache_miss`
Expected: FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement the cache-miss path**

Replace the NotImplementedError block in `src/smm/format2/portrait_gen.py` and add a `_load_photo_as_png_bytes` helper. The full updated module:

```python
"""Seasonal portrait generation for format-2 reels.

Given one reference photo + the four-season prompt set, produce four
Gemini-stylized RGBA PNGs (one per season), cached by
(photo_sha, season, prompt_version, gemini_model). No silent fallback:
any Gemini failure on any season raises Format2PortraitError and aborts.

Workstream 5 (orchestrator) calls generate_seasonal_portraits() during
stage B and feeds the returned paths into the compositor's collage + reveal
overlay rendering.
"""
from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

from smm.format2.portrait_cache import Format2PortraitCache, PortraitCacheError
from smm.format2.seasons import SEASON_ORDER
from smm.paths import FORMAT2_PORTRAITS_CACHE_DIR
from smm.recolor.gemini import GeminiImageClient

_log = logging.getLogger(__name__)


class Format2PortraitError(RuntimeError):
    """Raised on photo-read or per-season Gemini/cache failures.

    Workstream 5 will wrap this in `Format2Error("portraits", run_dir, cause)`
    at the orchestrator boundary.
    """


def photo_hash(photo: Path) -> str:
    """Return the SHA-256 hex digest of `photo`'s raw bytes."""
    p = Path(photo)
    try:
        data = p.read_bytes()
    except FileNotFoundError as e:
        raise Format2PortraitError(f"photo not found: {p}") from e
    except OSError as e:
        raise Format2PortraitError(f"cannot read photo {p}: {e}") from e
    return hashlib.sha256(data).hexdigest()


def _load_photo_as_png_bytes(photo: Path) -> bytes:
    """Open `photo` via PIL and re-encode as PNG bytes.

    The Gemini image-edit API expects PNG bytes (see
    smm.recolor.gemini.GeminiImageClient.recolor signature). Re-encoding via
    PIL also normalizes EXIF orientation and strips metadata, so the bytes
    sent to Gemini are deterministic w.r.t. pixel content.
    """
    try:
        with Image.open(photo) as im:
            im.load()
            rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()
    except (OSError, UnidentifiedImageError) as e:
        raise Format2PortraitError(
            f"cannot decode photo as image: {photo}: {e}"
        ) from e


def _default_model_name() -> str:
    """Return the model name that GeminiImageGenAIClient() would use by default."""
    from smm.recolor.gemini import GeminiImageGenAIClient
    return GeminiImageGenAIClient.DEFAULT_MODEL


def generate_seasonal_portraits(
    photo: Path,
    *,
    cache_dir: Optional[Path] = None,
    gemini: Optional[GeminiImageClient] = None,
    prompt_version: Optional[int] = None,
) -> dict[str, Path]:
    """Generate (or fetch from cache) one stylized portrait per season.

    Args:
        photo: path to the source reference image.
        cache_dir: where the persistent cache lives. Defaults to
            FORMAT2_PORTRAITS_CACHE_DIR.
        gemini: GeminiImageClient implementation. If None, a real
            GeminiImageGenAIClient is instantiated lazily on first cache miss.
        prompt_version: integer version of the season prompts. If None,
            taken from `assets/smm/seasons.json` via
            `smm.format2.seasons.prompt_version()`.

    Returns:
        dict mapping season name → absolute Path to RGBA PNG, with keys in
        SEASON_ORDER.

    Raises:
        Format2PortraitError on photo read failure, Gemini failure, or cache
            write failure. Partial cache state may persist (next call resumes
            from where the failure occurred).
    """
    cache_dir_p = Path(cache_dir) if cache_dir is not None else FORMAT2_PORTRAITS_CACHE_DIR
    cache = Format2PortraitCache(cache_dir_p)

    photo_p = Path(photo)
    sha = photo_hash(photo_p)

    if prompt_version is None:
        from smm.format2.seasons import prompt_version as _pv
        prompt_version = _pv()

    # Lazy: avoid both (a) Gemini SDK instantiation when every season is cached
    # and (b) reading the photo bytes off disk when no Gemini call is needed.
    _gemini: Optional[GeminiImageClient] = gemini
    model_name = _gemini.model if _gemini is not None else _default_model_name()
    _png_bytes_cache: Optional[bytes] = None
    _seasons_map: Optional[dict] = None

    results: dict[str, Path] = {}
    for season in SEASON_ORDER:
        hits = cache.lookup(
            photo_sha=sha,
            season=season,
            prompt_version=prompt_version,
            gemini_model=model_name,
        )
        if hits:
            results[season] = (cache.cache_dir / hits[0].output_path).resolve()
            continue

        # Cache miss — lazily load deps on first miss.
        if _gemini is None:
            from smm.recolor.gemini import GeminiImageGenAIClient
            _gemini = GeminiImageGenAIClient()
            # Refresh model_name in case lazy ctor uses a different default.
            model_name = _gemini.model
        if _png_bytes_cache is None:
            _png_bytes_cache = _load_photo_as_png_bytes(photo_p)
        if _seasons_map is None:
            from smm.format2.seasons import get_seasons
            _, _seasons_map = get_seasons()

        prompt = _seasons_map[season].prompt
        _log.info("portrait_gen: cache miss season=%s; calling Gemini", season)
        try:
            edited = _gemini.recolor(source_png=_png_bytes_cache, prompt=prompt)
        except Exception as e:
            raise Format2PortraitError(
                f"Gemini stylize failed for season {season!r}: {e}"
            ) from e

        # Gemini returns RGB (no alpha); convert to RGBA for the cache invariant.
        rgba = edited.convert("RGBA")
        try:
            entry = cache.write_entry(
                rgba=rgba,
                photo_sha=sha,
                season=season,
                gemini_model=model_name,
                prompt_version=prompt_version,
            )
        except PortraitCacheError as e:
            raise Format2PortraitError(
                f"cache write failed for season {season!r}: {e}"
            ) from e
        results[season] = (cache.cache_dir / entry.output_path).resolve()

    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_gen.py -v`
Expected: all tests so far pass (6 from Task 2 + 2 from Task 3 + 5 from Task 4 = 13 passed).

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/portrait_gen.py \
        tests/test_smm_format2_portrait_gen.py
git commit -m "feat(smm-format2): generate_seasonal_portraits cache-miss path"
```

---

## Task 5: Failure semantics, version invalidation, public re-exports

**Files:**
- Modify: `src/smm/format2/__init__.py`
- Modify: `tests/test_smm_format2_portrait_gen.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_smm_format2_portrait_gen.py`:

```python


# ---------------------------------------------------------------------------
# Task 5 — failure semantics + version invalidation + re-exports
# ---------------------------------------------------------------------------

class _FailingGeminiClient:
    """Stub that raises on the Nth call (1-indexed). Tracks all calls."""

    def __init__(self, *, model: str, fail_on_call: int) -> None:
        self.model = model
        self.fail_on_call = fail_on_call
        self.calls: list[dict] = []

    def recolor(self, *, source_png: bytes, prompt: str):
        self.calls.append({"prompt": prompt})
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("simulated Gemini transport error")
        return Image.new("RGB", (16, 16), (33, 66, 99))


def test_gemini_failure_raises_with_season_in_message(tmp_path):
    gemini = _FailingGeminiClient(model="fake-gemini-1", fail_on_call=1)
    with pytest.raises(Format2PortraitError, match="summer"):
        generate_seasonal_portraits(
            photo=REF_PHOTO,
            cache_dir=tmp_path / "cache",
            gemini=gemini,
            prompt_version=1,
        )


def test_gemini_failure_after_partial_success_persists_earlier_cache(tmp_path):
    """Season 3 fails; seasons 1 & 2 should already be on disk for resume.

    Failure on autumn (3rd call) → expect summer + spring rows in cache,
    no autumn or winter rows.
    """
    from smm.format2.portrait_cache import Format2PortraitCache
    cache_dir = tmp_path / "cache"
    gemini = _FailingGeminiClient(model="fake-gemini-1", fail_on_call=3)
    with pytest.raises(Format2PortraitError, match="autumn"):
        generate_seasonal_portraits(
            photo=REF_PHOTO,
            cache_dir=cache_dir,
            gemini=gemini,
            prompt_version=1,
        )
    cache = Format2PortraitCache(cache_dir)
    rows = cache.load()
    seasons_written = {r.season for r in rows}
    assert seasons_written == {"summer", "spring"}


def test_version_bump_invalidates_cache_and_recalls_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    # Call with prompt_version=2 → all rows are v1 → all miss → 4 Gemini calls
    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=2,
    )
    assert len(gemini.calls) == 4
    assert set(paths.keys()) == set(SEASON_ORDER)


def test_model_bump_invalidates_cache_and_recalls_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-2")  # different model

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    assert len(gemini.calls) == 4
    assert set(paths.keys()) == set(SEASON_ORDER)


def test_prompt_version_defaults_from_seasons_json(tmp_path):
    """When prompt_version=None, the value comes from seasons.json's `version`."""
    from smm.format2.seasons import prompt_version as _pv
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")
    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=None,
    )
    from smm.format2.portrait_cache import Format2PortraitCache
    cache = Format2PortraitCache(cache_dir)
    rows = cache.load()
    for r in rows:
        assert r.prompt_version == _pv()


# ---------------------------------------------------------------------------
# Public re-exports from smm.format2
# ---------------------------------------------------------------------------

def test_public_reexports_from_smm_format2():
    import smm.format2 as f2
    assert f2.generate_seasonal_portraits is generate_seasonal_portraits
    assert f2.photo_hash is photo_hash
    assert f2.Format2PortraitError is Format2PortraitError
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_gen.py -v -k "gemini_failure or version_bump or model_bump or prompt_version_defaults or public_reexports"`
Expected: `test_public_reexports_from_smm_format2` FAILs with AttributeError (the symbols aren't re-exported yet); the failure-semantics tests should already pass because Task 4 wraps Gemini exceptions, but the season-name in the error message is from Task 4's `f"Gemini stylize failed for season {season!r}"` — verify by running.

- [ ] **Step 3: Update `__init__.py` re-exports**

Edit `src/smm/format2/__init__.py` — replace the file with:

```python
"""Format-2 (seasonal-portrait reel) pipeline.

Workstream 1 (bootstrap): brief schema, seasons loader, CLI stub.
Workstream 2 (portrait gen): cache-keyed Gemini stylize → 4 seasonal portraits.
Subsequent workstreams add splice + matte, overlays, compositor, orchestrator.
See:
  docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md
"""
from __future__ import annotations

from smm.format2.brief import (
    Format2Brief,
    Format2BriefError,
    load_brief,
    save_brief,
    validate_brief,
)
from smm.format2.portrait_cache import (
    Format2PortraitCache,
    PortraitCacheEntry,
    PortraitCacheError,
)
from smm.format2.portrait_gen import (
    Format2PortraitError,
    generate_seasonal_portraits,
    photo_hash,
)
from smm.format2.seasons import (
    SEASON_ORDER,
    Season,
    SeasonsConfigError,
    get_seasons,
    load_seasons,
    prompt_version,
)

__all__ = [
    # Brief schema
    "Format2Brief",
    "Format2BriefError",
    "load_brief",
    "save_brief",
    "validate_brief",
    # Seasons
    "SEASON_ORDER",
    "Season",
    "SeasonsConfigError",
    "get_seasons",
    "load_seasons",
    "prompt_version",
    # Portrait cache
    "Format2PortraitCache",
    "PortraitCacheEntry",
    "PortraitCacheError",
    # Portrait generation
    "Format2PortraitError",
    "generate_seasonal_portraits",
    "photo_hash",
]
```

- [ ] **Step 4: Run all WS2 tests + full SMM suite**

```bash
PYTHONPATH=$PWD/src .venv/bin/pytest tests/test_smm_format2_portrait_cache.py tests/test_smm_format2_portrait_gen.py -v
# Expected: 14 (cache) + 19 (portrait_gen: 6 task 2 + 2 task 3 + 5 task 4 + 6 task 5) = 33 passed.

PYTHONPATH=$PWD/src .venv/bin/pytest tests/ -k smm -q --tb=short
# Expected: 525 baseline + 33 new = ~558 passed, 19 skipped, 0 failed.
```

- [ ] **Step 5: Commit**

```bash
git add src/smm/format2/__init__.py \
        tests/test_smm_format2_portrait_gen.py
git commit -m "feat(smm-format2): portrait_gen failure semantics + version invalidation + re-exports"
```

---

## Final verification

After all 5 tasks land:

```bash
PYTHONPATH=$PWD/src .venv/bin/pytest tests/ -k smm -q --tb=short
# Expected: ~558 passed (525 baseline + 33 new), 19 skipped, 0 failed.

# Smoke import the public surface
PYTHONPATH=$PWD/src .venv/bin/python - <<'PY'
from smm.format2 import (
    generate_seasonal_portraits,
    photo_hash,
    Format2PortraitError,
    Format2PortraitCache,
    PortraitCacheEntry,
    PortraitCacheError,
)
print("ws2 public surface OK")
PY
```

---

## What ships at end of workstream 2

- `Format2PortraitCache` — atomic-write + manifest cache for stylized portraits, keyed by `(photo_sha, season, prompt_version, gemini_model)`. Layout: `cache_dir/<sha[:12]>/<season>.png`.
- `generate_seasonal_portraits(photo, *, cache_dir, gemini, prompt_version) -> dict[str, Path]` — the public callable WS5's orchestrator will use during stage B.
- `photo_hash(path) -> str` — sha256 hex over file bytes.
- `Format2PortraitError` — typed error for Gemini / cache failures. Wrapped by `Format2Error("portraits", ...)` in WS5.
- Public re-exports from `smm.format2` updated.
- `FORMAT2_PORTRAITS_CACHE_DIR` constant in `smm.paths`.
- 33 new tests, all green; SMM suite still ~558/19/0.

## What does NOT ship (deferred to later plans)

- WS3: `splice.py` (ffmpeg splice) + matte stage (RVM rematte of the speaker template).
- WS4: `overlays.py` (PIL collage + reveal PNG renderers — consume WS2 outputs).
- WS5: `compositor.py` + `orchestrator.py` (single `filter_complex` pass + stage A–F glue, including the `Format2Error(stage, run_dir, cause)` umbrella).

Each gets its own writing-plans pass.
