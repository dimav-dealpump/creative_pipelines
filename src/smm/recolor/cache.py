"""Persistent cache for Gemini-recolored model cutouts.

Layout under cache_dir (default: assets/smm/recolored_cache/):
    manifest.json                    — list[dict] of CacheEntry rows
    <base>__<contrast>/NN.png        — recolored, RVM-rematted PNGs

The cache is the only writer of these paths; downstream code (compositor)
reads PNGs directly via paths returned from RecolorCache.lookup().
"""
from __future__ import annotations

import json
from dataclasses import dataclass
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
