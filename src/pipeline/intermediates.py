"""Intermediate file storage for caption re-editing.

Saves pre-caption videos and word timestamps so captions can be
re-burned with different styles without regenerating the full pipeline.
"""
from __future__ import annotations

import json
import logging
import shutil
import string
import random
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from src.captions.ass_generator import CaptionStyle
from src.voiceover.elevenlabs_tts import WordTimestamp

logger = logging.getLogger(__name__)

DEFAULT_INTERMEDIATES_DIR = Path("output/.intermediates")


def _generate_render_id() -> str:
    """Generate a render ID: YYYYMMDD_HHMMSS_xxxx."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    return f"{timestamp}_{suffix}"


def save_intermediate(
    pre_caption_video: Path,
    word_timestamps: list[WordTimestamp],
    caption_style: CaptionStyle,
    output_path: Path,
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
    pre_audio_video: Path | None = None,
    voiceover_audio: Path | None = None,
) -> str:
    """Save pre-caption video and metadata for later caption re-editing.

    Returns the render_id identifying this intermediate.
    """
    render_id = _generate_render_id()
    inter_dir = intermediates_dir / render_id
    inter_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(pre_caption_video, inter_dir / "pre_caption.mp4")

    if pre_audio_video is not None and pre_audio_video.exists():
        shutil.copy2(pre_audio_video, inter_dir / "pre_audio.mp4")
    if voiceover_audio is not None and voiceover_audio.exists():
        shutil.copy2(voiceover_audio, inter_dir / "voiceover.mp3")

    metadata = {
        "word_timestamps": [asdict(wt) for wt in word_timestamps],
        "caption_style": asdict(caption_style),
        "output_path": str(output_path),
        "created_at": datetime.now().isoformat(),
    }
    (inter_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8",
    )

    logger.info("Saved intermediate %s -> %s", render_id, inter_dir)
    return render_id


def load_intermediate(
    render_id: str,
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
) -> dict:
    """Load intermediate metadata and return paths + deserialized data.

    Returns dict with keys: pre_caption_video, word_timestamps, output_path, created_at.
    """
    inter_dir = intermediates_dir / render_id
    meta_path = inter_dir / "metadata.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"Intermediate not found: {render_id}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    word_timestamps = [
        WordTimestamp(word=wt["word"], start_ms=wt["start_ms"], end_ms=wt["end_ms"])
        for wt in metadata["word_timestamps"]
    ]

    return {
        "pre_caption_video": inter_dir / "pre_caption.mp4",
        "word_timestamps": word_timestamps,
        "output_path": metadata["output_path"],
        "created_at": metadata["created_at"],
        "pre_audio_video": inter_dir / "pre_audio.mp4" if (inter_dir / "pre_audio.mp4").exists() else None,
        "voiceover_audio": inter_dir / "voiceover.mp3" if (inter_dir / "voiceover.mp3").exists() else None,
    }


def delete_intermediate(
    render_id: str,
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
) -> None:
    """Delete a specific intermediate directory."""
    inter_dir = intermediates_dir / render_id
    if inter_dir.exists():
        shutil.rmtree(inter_dir)
        logger.info("Deleted intermediate: %s", render_id)


def cleanup_stale_intermediates(
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR,
    max_age_hours: float = 6.0,
) -> int:
    """Delete intermediate directories older than max_age_hours.

    Returns count of deleted directories.
    """
    if not intermediates_dir.exists():
        return 0

    cutoff = datetime.now() - timedelta(hours=max_age_hours)
    deleted = 0

    for entry in intermediates_dir.iterdir():
        if not entry.is_dir():
            continue
        meta_path = entry / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(meta["created_at"])
            if created < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                logger.info("Cleaned up stale intermediate: %s", entry.name)
                deleted += 1
        except (json.JSONDecodeError, KeyError, ValueError):
            logger.warning("Skipping corrupt intermediate: %s", entry.name)
        except OSError as exc:
            logger.warning("Failed to clean intermediate %s: %s", entry.name, exc)

    return deleted
