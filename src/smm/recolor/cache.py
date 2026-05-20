"""Persistent cache for Gemini-recolored model cutouts.

Layout under cache_dir (default: assets/smm/recolored_cache/):
    manifest.json                          — list[dict] of CacheEntry rows
    <base-slug>__<contrast-slug>/NN.png     — recolored, RVM-rematted PNGs

`base`/`contrast` in the manifest are the human-readable palette names
(multi-word allowed, e.g. "sunshine yellow"); the on-disk directory and
`key` use a hyphen-slug of them (single-word names slug to themselves, so
pre-slug single-word caches stay valid).

The cache is the only writer of these paths; downstream code (compositor)
reads PNGs directly via paths returned from RecolorCache.lookup().
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


class CacheError(RuntimeError):
    """Raised on cache I/O failures (manifest read/write, atomic-replace failure)."""


@dataclass(frozen=True)
class CacheEntry:
    """One row of manifest.json. Field order matches spec line 47-58 example."""

    key: str                  # f"{slug(base)}__{slug(contrast)}__{src_idx:02d}"
    base: str                 # palette key, lower-case, human-readable (may have spaces)
    contrast: str             # palette key, lower-case, human-readable (may have spaces)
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

    def lookup(
        self,
        *,
        base: str,
        contrast: str,
        prompt_version: int,
        gemini_model: str,
    ) -> list[CacheEntry]:
        """Return entries matching (base, contrast, prompt_version, gemini_model), sorted by src_idx ascending.

        Rows that disagree on `prompt_version` or `gemini_model` are filtered out so a
        model/prompt upgrade never silently serves stale PNGs.

        Note: this does NOT make older rows recoverable for rollback — `write_entry`
        uses `key = "{base}__{contrast}__{src_idx}"` (model and prompt_version are NOT
        in the key), so re-rendering the same `(base, contrast, src_idx)` under a new
        model evicts the prior manifest row and overwrites the on-disk PNG. To preserve
        A/B side-by-side, sub-spec 06 wiring would need to fold model + prompt_version
        into the on-disk path. Today, "rollback" means "re-render through Gemini".
        """
        all_entries = self.load()
        hits = [
            e for e in all_entries
            if e.base == base
            and e.contrast == contrast
            and e.prompt_version == prompt_version
            and e.gemini_model == gemini_model
        ]
        hits.sort(key=lambda e: e.src_idx)
        return hits

    @staticmethod
    def _validate_color_key(name: str, *, field: str) -> None:
        """Validate a palette base/contrast name before it is slugified.

        The palette is the xkcd colour survey: ~66% of names are multi-word
        ("sunshine yellow", "chocolate brown", "robin's egg blue"), so internal
        spaces are *valid* — they are hyphenated by `_slugify` for the on-disk
        path/key, while the manifest keeps the human-readable name. We still
        reject what genuinely breaks the scheme:
          * empty / whitespace-only
          * not lower-case (palette keys are lower-case; mixed case = contract bug)
          * `_` — reserved as the `<base>__<contrast>` key separator
          * leading/trailing whitespace, or non-space whitespace (tab/newline) —
            never present in palette keys; signals a malformed name
        """
        if (
            not name.strip()
            or name != name.lower()
            or "_" in name
            or name != name.strip()
            or any(c.isspace() and c != " " for c in name)
        ):
            raise CacheError(
                f"invalid {field} {name!r}: must be lower-case, no underscores, "
                f"no leading/trailing or non-space whitespace "
                f"(internal spaces in multi-word palette names are allowed)"
            )

    @staticmethod
    def _slugify(name: str) -> str:
        """Filesystem/key-safe slug of a validated palette name.

        Collapses every run of non-`[a-z0-9]` chars to a single `-` and strips
        edge `-`. Single-word names are identity ("blue" -> "blue"), so the
        pre-existing single-word manifest rows / on-disk dirs are byte-stable.
        Multi-word: "sunshine yellow" -> "sunshine-yellow", "robin's egg blue"
        -> "robin-s-egg-blue". The result contains no `_`, so it can never
        collide with the `__` key separator.
        """
        slug = re.sub(r"[^a-z0-9]+", "-", name).strip("-")
        if not slug:
            raise CacheError(f"name {name!r} slugified to empty string")
        return slug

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

        # base/contrast stay human-readable in the manifest (lookup() matches
        # on them, and the brief passes the palette name verbatim); only the
        # on-disk path + dedup key are slugified.
        base_slug = self._slugify(base)
        contrast_slug = self._slugify(contrast)
        key = f"{base_slug}__{contrast_slug}__{src_idx:02d}"
        sub_dir_rel = f"{base_slug}__{contrast_slug}"
        png_rel = f"{sub_dir_rel}/{src_idx:02d}.png"
        png_abs = self.cache_dir / sub_dir_rel / f"{src_idx:02d}.png"
        png_abs.parent.mkdir(parents=True, exist_ok=True)

        # Atomic PNG write via .tmp + replace.
        tmp_png = png_abs.with_suffix(png_abs.suffix + ".tmp")
        try:
            rematted_rgba.save(tmp_png, format="PNG")
        except OSError as e:
            if tmp_png.exists():
                try:
                    tmp_png.unlink()
                except OSError:
                    pass
            raise CacheError(f"failed to write {tmp_png}: {e}") from e
        try:
            tmp_png.replace(png_abs)
        except OSError as e:
            if tmp_png.exists():
                try:
                    tmp_png.unlink()
                except OSError:
                    pass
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

        # Atomic manifest rewrite via .tmp + replace. Filter out any prior row
        # with the same key so re-writes (e.g. prompt-template iteration with the
        # same _PROMPT_VERSION) leave the manifest with one row per key — the
        # PNG is always overwritten atomically above, so the manifest must follow.
        # NOTE: the key is `(base, contrast, src_idx)` — model and prompt_version
        # are NOT part of it, so a re-render under a different model also evicts
        # the prior row. lookup() docstring describes the rollback consequence.
        existing = [e for e in self.load() if e.key != entry.key]
        existing.append(entry)
        manifest_rows = [asdict(e) for e in existing]
        tmp_manifest = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        try:
            tmp_manifest.write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
            tmp_manifest.replace(self.manifest_path)
        except OSError as e:
            if tmp_manifest.exists():
                try:
                    tmp_manifest.unlink()
                except OSError:
                    pass
            # If the manifest write fails AFTER the PNG was committed, the PNG
            # becomes an orphan. Acceptable: lookup() ignores PNGs without a row.
            raise CacheError(f"failed to write manifest {self.manifest_path}: {e}") from e

        return entry
