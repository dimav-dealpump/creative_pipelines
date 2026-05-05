"""Repo-relative path constants. Anchored at PROJECT_ROOT so the SMM tool
can be invoked from any working directory."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ASSETS = PROJECT_ROOT / "assets"
PALETTE_JSON = ASSETS / "smm" / "palette.json"
MATTED_MOV = ASSETS / "full_sample_matted.mov"
OVERLAYS_DIR = ASSETS / "smm" / "combo_overlays"
CUTOUTS_DIR = ASSETS / "smm" / "models" / "cutouts"
RECOLORED_CACHE_DIR = ASSETS / "smm" / "recolored_cache"
CARDS_DIR = ASSETS / "smm" / "combo_cards"
# Where smm.heygen.client.render() writes source.mp4 + source.srt by default.
# Callers normally pass an explicit out_dir; this constant is the suggested
# parent for per-reel run directories (e.g. <HEYGEN_RUNS_DIR>/2026-05-04-foo/).
HEYGEN_RUNS_DIR = ASSETS / "smm" / "runs"
SFX_DIR = ASSETS / "smm" / "sfx"
