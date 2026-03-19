"""Asset embedding service — content (SigLIP 2) and style (HSV+stats) embeddings.

Provides two embedding types:
1. Content embedding (1152d) via SigLIP 2 — semantic understanding of WHAT is in a clip.
2. Style embedding (149d) via HSV histograms + statistics — captures HOW a clip looks
   (color palette, brightness, contrast) independently of content.

The content embedding enables text-to-image retrieval ("woman applying makeup").
The style embedding enables visual consistency filtering (keep clips with similar
color grading, brightness, and tone).
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AssetEmbeddings:
    """Combined embeddings for a single video asset."""

    content_embedding: np.ndarray  # 1152d SigLIP 2
    style_embedding: np.ndarray  # 149d HSV histogram + stats
    keyframe_embeddings: list[np.ndarray]  # per-frame SigLIP embeddings


# ---------------------------------------------------------------------------
# Frame extraction (ffmpeg-based, consistent with ADR-001)
# ---------------------------------------------------------------------------


def _probe_duration(path: Path) -> float:
    """Get media duration in seconds via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", str(path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def extract_frames(video_path: Path, num_frames: int = 3) -> list[Image.Image]:
    """Extract evenly-spaced frames from a video as PIL Images.

    Frames are extracted at positions: 25%, 50%, 75% for num_frames=3,
    or evenly spaced across the video duration in general.
    Uses ffmpeg to seek and decode a single frame at each timestamp.
    """
    duration = _probe_duration(video_path)
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")

    # Compute timestamps: evenly spaced, avoiding exact start/end
    timestamps = [
        duration * (i + 1) / (num_frames + 1)
        for i in range(num_frames)
    ]

    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for i, ts in enumerate(timestamps):
            frame_path = Path(tmp_dir) / f"frame_{i}.png"
            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", f"{ts:.3f}",
                    "-i", str(video_path),
                    "-frames:v", "1",
                    "-q:v", "2",
                    str(frame_path),
                ],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Frame extraction failed at {ts:.3f}s: {result.stderr}"
                )
            frames.append(Image.open(frame_path).copy())

    return frames


# ---------------------------------------------------------------------------
# Model singleton — lazy-loaded on first use
# ---------------------------------------------------------------------------

_model = None
_processor = None

SIGLIP_MODEL_ID = "google/siglip2-so400m-patch14-384"


def _get_model_and_processor():
    """Lazy-load and cache SigLIP 2 model and processor."""
    global _model, _processor
    if _model is None:
        from transformers import AutoModel, AutoProcessor

        logger.info("Loading SigLIP 2 model: %s", SIGLIP_MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = AutoModel.from_pretrained(SIGLIP_MODEL_ID).to(device).eval()
        _processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_ID)
        logger.info("SigLIP 2 loaded on %s", device)
    return _model, _processor


class EmbeddingService:
    """Asset embedding service — content (SigLIP 2) and style (HSV+stats)."""

    @staticmethod
    def _extract_tensor(output) -> torch.Tensor:
        """Extract a (batch, hidden) tensor from a model output.

        Handles both raw tensors and ModelOutput dataclasses by preferring
        pooler_output (already pooled), then mean-pooling last_hidden_state.
        """
        if isinstance(output, torch.Tensor):
            tensor = output
        elif hasattr(output, "pooler_output") and output.pooler_output is not None:
            tensor = output.pooler_output  # (batch, hidden)
        else:
            tensor = output.last_hidden_state  # (batch, seq, hidden)

        if tensor.ndim == 3:
            tensor = tensor.mean(dim=1)  # mean-pool → (batch, hidden)
        return tensor

    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Embed a PIL Image into a normalized 1152d SigLIP 2 vector."""
        model, processor = _get_model_and_processor()
        inputs = processor(images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.get_image_features(**inputs)
        features = self._extract_tensor(output)
        vec = features[0].cpu().numpy().astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        return vec

    def embed_text(self, text: str) -> np.ndarray:
        """Embed text into a normalized 1152d SigLIP 2 vector (same space as images)."""
        model, processor = _get_model_and_processor()
        inputs = processor(text=[text], return_tensors="pt", padding="max_length").to(
            model.device
        )
        with torch.no_grad():
            output = model.get_text_features(**inputs)
        features = self._extract_tensor(output)
        vec = features[0].cpu().numpy().astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        return vec

    def embed_video_keyframes(
        self, video_path: Path, num_frames: int = 3,
    ) -> list[np.ndarray]:
        """Extract keyframes and embed each. Returns list of normalized 1152d vectors."""
        frames = extract_frames(video_path, num_frames=num_frames)
        return [self.embed_image(frame) for frame in frames]

    def embed_video_representative(self, video_path: Path) -> np.ndarray:
        """Embed 3 keyframes, return the one closest to the mean (medoid).

        The mean of embedding-space vectors is a blurry representation that
        matches nothing well. The medoid preserves a real frame's semantics.
        """
        keyframes = self.embed_video_keyframes(video_path, num_frames=3)
        mean_vec = np.mean(keyframes, axis=0)
        similarities = [float(np.dot(kf, mean_vec)) for kf in keyframes]
        best_idx = int(np.argmax(similarities))
        return keyframes[best_idx]
