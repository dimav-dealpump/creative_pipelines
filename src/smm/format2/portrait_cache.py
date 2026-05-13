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
        # NOTE: `key` intentionally omits prompt_version + gemini_model — they're
        # filtered at lookup() instead. A prompt or model bump therefore evicts
        # the prior row here (latest write wins per (photo, season)); rollback
        # means "re-render through Gemini", matching RecolorCache's contract.
        # If the manifest write fails AFTER the PNG was committed above, the PNG
        # becomes an orphan. Acceptable: lookup() ignores PNGs without a row.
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
