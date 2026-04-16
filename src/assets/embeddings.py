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

import warnings

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Style embedding constants
# ---------------------------------------------------------------------------

# HSV histogram bins: 8 hue × 4 saturation × 4 value = 128 bins
HSV_HUE_BINS = 8
HSV_SAT_BINS = 4
HSV_VAL_BINS = 4
HSV_HISTOGRAM_DIM = HSV_HUE_BINS * HSV_SAT_BINS * HSV_VAL_BINS  # 128

# Stats: brightness (mean, std) + saturation (mean, std) + contrast_ratio
#       + dominant_colors (5 × 3 HSV) + color_diversity = 21
STATS_DIM = 2 + 2 + 1 + 15 + 1  # 21

STYLE_VECTOR_DIM = HSV_HISTOGRAM_DIM + STATS_DIM  # 149

# K-means for dominant colors
KMEANS_N_COLORS = 5
# Resize frames to this size before K-means for speed
KMEANS_FRAME_SIZE = (256, 256)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AssetEmbeddings:
    """Combined embeddings for a single video asset."""

    content_embedding: np.ndarray  # 1152d SigLIP 2 (mean of keyframes)
    style_embedding: np.ndarray  # 149d HSV histogram + stats (mean of keyframes)
    keyframe_embeddings: list[np.ndarray]  # per-frame SigLIP embeddings
    keyframe_style_embeddings: list[np.ndarray] = field(default_factory=list)  # per-frame 149d style
    keyframe_timestamps: list[float] = field(default_factory=list)  # per-frame timestamps in seconds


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
    try:
        return float(data["format"]["duration"])
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            f"ffprobe returned no duration for {path} — file may be corrupt or empty"
        ) from exc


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


def extract_frames_with_timestamps(
    video_path: Path, num_frames: int = 3,
) -> tuple[list[Image.Image], list[float]]:
    """Extract frames and return (frames, timestamps_in_seconds).

    Uses a single ``_probe_duration`` call so that timestamps are guaranteed
    to match the seek positions used by ``extract_frames``.
    """
    duration = _probe_duration(video_path)
    timestamps = [duration * (i + 1) / (num_frames + 1) for i in range(num_frames)]
    frames = extract_frames(video_path, num_frames=num_frames)
    return frames, timestamps


# ---------------------------------------------------------------------------
# Model singleton — lazy-loaded on first use
# ---------------------------------------------------------------------------

_model = None
_processor = None

SIGLIP_MODEL_ID = "google/siglip2-so400m-patch14-384"


def _get_model_and_processor():
    """Lazy-load and cache SigLIP 2 model and processor."""
    import torch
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
    def _extract_tensor(output):
        """Extract a (batch, hidden) tensor from a model output.

        Handles both raw tensors and ModelOutput dataclasses by preferring
        pooler_output (already pooled), then mean-pooling last_hidden_state.
        """
        import torch
        if isinstance(output, torch.Tensor):
            tensor = output
        elif hasattr(output, "pooler_output") and output.pooler_output is not None:
            tensor = output.pooler_output  # (batch, hidden)
        elif hasattr(output, "last_hidden_state"):
            tensor = output.last_hidden_state  # (batch, seq, hidden)
        else:
            raise TypeError(
                f"Cannot extract embedding tensor from {type(output).__name__}. "
                f"Expected torch.Tensor or ModelOutput with pooler_output/last_hidden_state."
            )

        if tensor.ndim == 3:
            tensor = tensor.mean(dim=1)  # mean-pool → (batch, hidden)
        return tensor

    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Embed a PIL Image into a normalized 1152d SigLIP 2 vector."""
        import torch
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
        import torch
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

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Batch-embed multiple texts in a single forward pass."""
        if not texts:
            return []
        import torch
        model, processor = _get_model_and_processor()
        inputs = processor(text=texts, return_tensors="pt", padding="max_length").to(
            model.device
        )
        with torch.no_grad():
            output = model.get_text_features(**inputs)
        features = self._extract_tensor(output)
        vecs = features.cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vecs = vecs / norms
        return [vecs[i] for i in range(len(texts))]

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

    @staticmethod
    def _hsv_histogram(pixels_hsv: np.ndarray) -> np.ndarray:
        """Compute a binned HSV histogram (128 bins) from an (N, 3) HSV pixel array.

        Pillow HSV ranges: H=0-255, S=0-255, V=0-255.
        Bins: 8 hue × 4 saturation × 4 value.
        """
        h, s, v = pixels_hsv[:, 0], pixels_hsv[:, 1], pixels_hsv[:, 2]
        h_bins = np.clip((h / 256 * HSV_HUE_BINS).astype(int), 0, HSV_HUE_BINS - 1)
        s_bins = np.clip((s / 256 * HSV_SAT_BINS).astype(int), 0, HSV_SAT_BINS - 1)
        v_bins = np.clip((v / 256 * HSV_VAL_BINS).astype(int), 0, HSV_VAL_BINS - 1)

        flat_idx = h_bins * (HSV_SAT_BINS * HSV_VAL_BINS) + s_bins * HSV_VAL_BINS + v_bins
        histogram = np.bincount(flat_idx, minlength=HSV_HISTOGRAM_DIM).astype(np.float32)
        histogram = histogram / histogram.sum()
        return histogram

    @staticmethod
    def _frame_stats(pixels_hsv: np.ndarray, frame: Image.Image) -> np.ndarray:
        """Compute per-frame statistics (21d) from HSV pixel values.

        *pixels_hsv* is the full-resolution (N, 3) float32 array.
        *frame* is the original PIL Image (needed for K-means resize).

        Returns: [mean_brightness, brightness_std, mean_saturation, saturation_std,
                  contrast_ratio, dominant_color_0_h, _s, _v, ..., dominant_color_4_h,
                  _s, _v, color_diversity]
        """
        from sklearn.cluster import KMeans

        h, s, v = pixels_hsv[:, 0], pixels_hsv[:, 1], pixels_hsv[:, 2]

        # Brightness and saturation stats (normalized to 0-1)
        mean_brightness = float(v.mean() / 255.0)
        brightness_std = float(v.std() / 255.0)
        mean_saturation = float(s.mean() / 255.0)
        saturation_std = float(s.std() / 255.0)

        # Contrast ratio: V_p95 / V_p5, normalized to 0-1 via log scale
        # Raw ratio can be 1.0–255.0; log1p normalizes to comparable range
        v_p5 = float(np.percentile(v, 5))
        v_p95 = float(np.percentile(v, 95))
        raw_contrast = v_p95 / max(v_p5, 1.0)
        contrast_ratio = float(np.log1p(raw_contrast) / np.log1p(255.0))

        # Dominant colors via K-means (resize for speed)
        small = frame.resize(KMEANS_FRAME_SIZE, Image.Resampling.LANCZOS)
        small_hsv = np.array(small.convert("HSV")).reshape(-1, 3).astype(np.float32)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Number of distinct clusters.*")
            kmeans = KMeans(n_clusters=KMEANS_N_COLORS, n_init=3, random_state=42)
            kmeans.fit(small_hsv)
        # Sort clusters by size (largest first)
        _, counts = np.unique(kmeans.labels_, return_counts=True)
        sorted_indices = np.argsort(-counts)
        centers = kmeans.cluster_centers_[sorted_indices]
        # Pad to KMEANS_N_COLORS rows if fewer clusters were found (e.g. solid-color frames)
        if len(centers) < KMEANS_N_COLORS:
            pad = np.zeros((KMEANS_N_COLORS - len(centers), 3), dtype=np.float32)
            centers = np.vstack([centers, pad])
        # Normalize to 0-1
        dominant_colors = (centers / 255.0).flatten()  # 5 × 3 = 15 values

        # Color diversity: number of hue bins with >2% of pixels
        h_bin_indices = np.clip((h / 256 * HSV_HUE_BINS).astype(int), 0, HSV_HUE_BINS - 1)
        h_hist = np.bincount(h_bin_indices, minlength=HSV_HUE_BINS).astype(np.float32)
        h_hist = h_hist / h_hist.sum()
        color_diversity = float(np.sum(h_hist > 0.02)) / HSV_HUE_BINS  # normalized 0-1

        stats = np.array(
            [mean_brightness, brightness_std, mean_saturation, saturation_std, contrast_ratio]
            + dominant_colors.tolist()
            + [color_diversity],
            dtype=np.float32,
        )
        return stats

    def compute_style_vector(
        self, video_path: Path, sample_frames: int = 5,
    ) -> np.ndarray:
        """Compute a 149d style embedding from a video.

        Steps:
        1. Extract sample_frames evenly-spaced frames.
        2. Convert each frame to HSV once (shared by histogram and stats).
        3. Compute HSV histogram (128d) per frame, average across frames.
        4. Compute per-frame statistics (21d), average across frames.
        5. L2-normalize histogram and stats independently (equal weighting).
        6. Concatenate and L2-normalize the final vector.
        """
        frames = extract_frames(video_path, num_frames=sample_frames)

        histograms: list[np.ndarray] = []
        stats_list: list[np.ndarray] = []
        for frame in frames:
            # Single HSV conversion per frame, shared by histogram and stats
            pixels_hsv = np.array(frame.convert("HSV")).reshape(-1, 3).astype(np.float32)
            histograms.append(self._hsv_histogram(pixels_hsv))
            stats_list.append(self._frame_stats(pixels_hsv, frame))

        avg_histogram = np.mean(histograms, axis=0)
        avg_stats = np.mean(stats_list, axis=0)

        # Normalize each part independently before concatenation so that
        # the histogram (128d) and stats (21d) contribute equally.
        # Without this, stats values (~0.1–0.5) dominate the tiny histogram
        # bins (~0.008) and the histogram signal is lost after L2-norm.
        hist_norm = np.linalg.norm(avg_histogram)
        stats_norm = np.linalg.norm(avg_stats)
        if hist_norm > 0:
            avg_histogram = avg_histogram / hist_norm
        if stats_norm > 0:
            avg_stats = avg_stats / stats_norm

        vec = np.concatenate([avg_histogram, avg_stats])
        vec = vec / np.linalg.norm(vec)
        return vec

    def compute_style_from_frame(self, frame: Image.Image) -> np.ndarray:
        """Compute a 149d style embedding from a single PIL Image frame.

        Same formula as compute_style_vector but for one frame instead of
        averaging across multiple frames.
        """
        pixels_hsv = np.array(frame.convert("HSV")).reshape(-1, 3).astype(np.float32)
        histogram = self._hsv_histogram(pixels_hsv)
        stats = self._frame_stats(pixels_hsv, frame)

        hist_norm = np.linalg.norm(histogram)
        stats_norm = np.linalg.norm(stats)
        if hist_norm > 0:
            histogram = histogram / hist_norm
        if stats_norm > 0:
            stats = stats / stats_norm

        vec = np.concatenate([histogram, stats])
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_asset(self, video_path: Path) -> AssetEmbeddings:
        """Compute all embeddings for a video asset.

        Returns an AssetEmbeddings with:
        - content_embedding: 1152d SigLIP 2 representative vector (medoid)
        - style_embedding: 149d HSV histogram + stats vector
        - keyframe_embeddings: per-frame SigLIP 2 vectors (for debugging/inspection)
        """
        keyframes = self.embed_video_keyframes(video_path, num_frames=3)

        # Representative = medoid (closest to mean)
        mean_vec = np.mean(keyframes, axis=0)
        similarities = [float(np.dot(kf, mean_vec)) for kf in keyframes]
        best_idx = int(np.argmax(similarities))
        content = keyframes[best_idx]

        style = self.compute_style_vector(video_path)

        return AssetEmbeddings(
            content_embedding=content,
            style_embedding=style,
            keyframe_embeddings=keyframes,
        )

    def embed_asset_full(
        self, video_path: Path, num_frames: int = 5,
    ) -> AssetEmbeddings:
        """Extract frames once, compute all embeddings in a single pass.

        Returns AssetEmbeddings with:
        - content_embedding: L2-normalized mean of keyframe content vectors
        - style_embedding: L2-normalized mean of keyframe style vectors
        - keyframe_embeddings: list of per-frame content vectors (1152d each)
        - keyframe_style_embeddings: list of per-frame style vectors (149d each)
        - keyframe_timestamps: list of per-frame timestamps in seconds
        """
        frames, timestamps = extract_frames_with_timestamps(video_path, num_frames=num_frames)

        keyframe_embeddings = [self.embed_image(frame) for frame in frames]
        keyframe_style_embeddings = [
            self.compute_style_from_frame(frame) for frame in frames
        ]

        mean_content = np.mean(keyframe_embeddings, axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_content)
        if norm > 0:
            mean_content = mean_content / norm

        mean_style = np.mean(keyframe_style_embeddings, axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_style)
        if norm > 0:
            mean_style = mean_style / norm

        return AssetEmbeddings(
            content_embedding=mean_content,
            style_embedding=mean_style,
            keyframe_embeddings=keyframe_embeddings,
            keyframe_style_embeddings=keyframe_style_embeddings,
            keyframe_timestamps=timestamps,
        )

    @staticmethod
    def style_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Cosine similarity between two style vectors."""
        return float(np.dot(vec_a, vec_b))
