"""Background music mixing — discovery, ducking, looping, fading.

Provides:
1. discover_music() — find MP3 files in a directory.
2. BackgroundMusicMixer — mix background music with voiceover audio,
   applying volume scaling, sidechain ducking, looping, and fade in/out.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Default music directory
DEFAULT_MUSIC_DIR = Path("assets/music")


def discover_music(music_dir: Path = DEFAULT_MUSIC_DIR) -> list[Path]:
    """Return sorted list of .mp3 files in the music directory."""
    if not music_dir.exists():
        return []
    return sorted(music_dir.glob("*.mp3"))
