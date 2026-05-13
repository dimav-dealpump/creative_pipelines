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

# Format-2 (seasonal-portrait reel) — committed assets.
# See docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md.
REEL2_TEMPLATE = ASSETS / "smm" / "reel_format_2_speaker_template.mp4"
REEL2_TEMPLATE_SRT = ASSETS / "smm" / "reel_format_2_speaker_template.srt"
REEL2_TEMPLATE_MATTE = ASSETS / "smm" / "reel_format_2_speaker_template_matte.mov"
SEASON_PROMPTS_PATH = ASSETS / "smm" / "seasons.json"

# Format-2 portrait cache (workstream 2). One Gemini-stylized PNG per
# (photo_sha[:12], season). Keyed in the manifest by full sha + season +
# prompt_version + gemini_model. Gitignored on disk; rebuilds on first run.
FORMAT2_PORTRAITS_CACHE_DIR = ASSETS / "smm" / "format2_portraits_cache"

# Format-2 matte cache (workstream 3). One ProRes 4444 MOV with alpha per
# template, keyed by sha256(template_bytes)[:12]. Gitignored on disk;
# rebuilds on first run via RVM mobilenetv3 (slow — multiple minutes for
# a 22 MB template on CPU). Lives separately from REEL2_TEMPLATE_MATTE
# (the brief default) so callers can opt into content-hash invalidation
# without touching the brief default path.
FORMAT2_MATTE_CACHE_DIR = ASSETS / "smm" / "format2_matte_cache"

# Format-2 splice tmp dir (workstream 3). Default parent for orchestrator-
# supplied run_dirs when the caller does not provide one. The splice
# itself writes to the caller-supplied output_path; this constant is the
# documented default landing pad. Gitignored.
FORMAT2_SPLICE_TMP_DIR = ASSETS / "smm" / "format2_splice_tmp"

# Format-2 overlays (workstream 4). Renderers write five PNGs into
# <run_dir>/<FORMAT2_OVERLAYS_RUN_SUBDIR>/{collage,reveal_<season>}.png.
# Not a Path because run_dir is constructed by WS5's orchestrator at runtime;
# this is just the conventional sub-dir name.
FORMAT2_OVERLAYS_RUN_SUBDIR: str = "overlays"
