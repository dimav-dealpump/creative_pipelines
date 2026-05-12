"""Repo-relative path constants. Anchored at PROJECT_ROOT so the SMM tool
can be invoked from any working directory."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ASSETS = PROJECT_ROOT / "assets"
PALETTE_JSON = ASSETS / "smm" / "palette.json"
OVERLAYS_DIR = ASSETS / "smm" / "combo_overlays"
CUTOUTS_DIR = ASSETS / "smm" / "models" / "cutouts"
RECOLORED_CACHE_DIR = ASSETS / "smm" / "recolored_cache"
CARDS_DIR = ASSETS / "smm" / "combo_cards"
# Where smm.heygen.client.render() writes source.mp4 + source.srt by default.
# Callers normally pass an explicit out_dir; this constant is the suggested
# parent for per-reel run directories (e.g. <HEYGEN_RUNS_DIR>/2026-05-04-foo/).
HEYGEN_RUNS_DIR = ASSETS / "smm" / "runs"
SFX_DIR = ASSETS / "smm" / "sfx"

# Default outro template clips (sub-spec 06 "OUTRO template state — 2-phase
# ШАБЛОН composition"). Phase A = clothes flatlay (1.5 s), Phase B = chroma'd
# quiz card (3.7 s). The orchestrator wires these into Brief.compositor.outro_template
# whenever an outro is present, unless the caller passes overrides.
ENDCARD_CLOTHES_CLIP = ASSETS / "smm" / "endcard_clothes.mp4"
# Cropped quiz clip is the demo default (2026-05-12) — pre-cropped tighter
# around the quiz card, scales up better than the original endcard_quiz.mp4.
ENDCARD_QUIZ_CLIP = ASSETS / "smm" / "endcard_quiz_cropped.mp4"
