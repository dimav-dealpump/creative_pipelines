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
CARDS_DIR = ASSETS / "smm" / "combo_cards"
