# Asset Embeddings Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create an EmbeddingService with semantic content embeddings (SigLIP 2) and lightweight style embeddings (HSV histograms + stats) for asset retrieval and visual consistency filtering.

**Architecture:** Single `EmbeddingService` class in `src/assets/embeddings.py` with two embedding types: (1) SigLIP 2 content embeddings (1152d) for semantic search via `transformers`, and (2) style embeddings (149d) capturing color/brightness/contrast via Pillow HSV analysis and scikit-learn K-means. Frame extraction uses ffmpeg subprocess calls (consistent with ADR-001). Model is lazy-loaded as a module-level singleton.

**Tech Stack:** `transformers` + `torch` (SigLIP 2), `Pillow` (HSV color analysis), `scikit-learn` (K-means clustering), `numpy`, ffmpeg (frame extraction), Python 3.11+, pytest.

**Spec:** User-provided prompt (validated 2026-03-19). Key corrections applied: SigLIP v2 instead of v1, Pillow consistently (no OpenCV), 149d style vector (skip PCA for MVP), resize to 256x256 before K-means.

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Modify | `pyproject.toml` | Add torch, transformers, Pillow, scikit-learn, numpy dependencies |
| Create | `src/assets/embeddings.py` | EmbeddingService — content embeddings (SigLIP 2), style embeddings (HSV+stats), combined interface |
| Create | `tests/test_embeddings.py` | Unit + integration tests for all embedding methods |
| Modify | `docs/ARCHITECTURE.md` | Document embeddings module |

---

### Task 1: Dependencies and Dataclasses

Add ML dependencies to pyproject.toml. Create the module with dataclasses and frame extraction utility.

**Files:**
- Modify: `pyproject.toml:9-15`
- Create: `src/assets/embeddings.py`
- Create: `tests/test_embeddings.py`

- [ ] **Step 1: Write failing test for frame extraction**

```python
# tests/test_embeddings.py
"""Tests for src/assets/embeddings.py — asset embedding service."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Skip all tests if ffmpeg is not installed
requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)


def _make_test_video(path: Path, duration: float = 3.0, color: str = "red") -> Path:
    """Create a solid-color test video using ffmpeg lavfi."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"color=c={color}:s=320x240:d={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return path


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------


@requires_ffmpeg
class TestFrameExtraction:
    def test_extract_frames_count(self, tmp_path):
        """extract_frames returns the requested number of PIL images."""
        video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
        from src.assets.embeddings import extract_frames

        frames = extract_frames(video, num_frames=3)
        assert len(frames) == 3

    def test_extract_frames_are_pil_images(self, tmp_path):
        """Each extracted frame is a PIL Image."""
        from PIL import Image

        video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
        from src.assets.embeddings import extract_frames

        frames = extract_frames(video, num_frames=2)
        for frame in frames:
            assert isinstance(frame, Image.Image)

    def test_extract_frames_single(self, tmp_path):
        """Extracting a single frame works."""
        video = _make_test_video(tmp_path / "test.mp4", duration=2.0)
        from src.assets.embeddings import extract_frames

        frames = extract_frames(video, num_frames=1)
        assert len(frames) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_embeddings.py::TestFrameExtraction -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Add dependencies to pyproject.toml**

Add to `[tool.poetry.dependencies]` in `pyproject.toml`:

```toml
torch = ">=2.0.0"
transformers = ">=4.45.0"
Pillow = ">=10.0.0"
scikit-learn = ">=1.3.0"
numpy = ">=1.24.0"
```

Run: `poetry install`

- [ ] **Step 4: Write dataclasses and frame extraction**

```python
# src/assets/embeddings.py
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `poetry run pytest tests/test_embeddings.py::TestFrameExtraction -v`
Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml poetry.lock src/assets/embeddings.py tests/test_embeddings.py
git commit -m "feat: add embeddings module scaffold with frame extraction"
```

---

### Task 2: SigLIP 2 Content Embedding — Image and Text

Lazy-load SigLIP 2 model, implement image and text embedding methods.

**Files:**
- Modify: `src/assets/embeddings.py`
- Modify: `tests/test_embeddings.py`

**Context:** SigLIP 2 (`google/siglip2-so400m-patch14-384`) produces 1152d embeddings for both images and text in the same vector space. Use `transformers.AutoModel` and `AutoProcessor`. The model is ~1.6GB — lazy-load on first use and cache as a module-level singleton. Use `model.get_image_features()` and `model.get_text_features()` API.

- [ ] **Step 1: Write failing tests for image and text embedding**

```python
# tests/test_embeddings.py — add to existing file

# Skip if transformers/torch not available (CI without GPU)
requires_ml = pytest.mark.skipif(
    not _has_ml_deps(),
    reason="torch/transformers not available",
)


def _has_ml_deps() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Content embedding (SigLIP 2)
# ---------------------------------------------------------------------------


@requires_ml
class TestContentEmbedding:
    def test_embed_image_shape(self):
        """Image embedding returns a 1152d vector."""
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        img = Image.new("RGB", (256, 256), color="red")
        vec = service.embed_image(img)
        assert vec.shape == (1152,)

    def test_embed_image_normalized(self):
        """Image embedding is L2-normalized."""
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        img = Image.new("RGB", (256, 256), color="blue")
        vec = service.embed_image(img)
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    def test_embed_text_shape(self):
        """Text embedding returns a 1152d vector."""
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vec = service.embed_text("a red square")
        assert vec.shape == (1152,)

    def test_embed_text_normalized(self):
        """Text embedding is L2-normalized."""
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vec = service.embed_text("a blue ocean")
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    def test_text_image_similarity_sanity(self):
        """Red image should be more similar to 'red square' than 'blue ocean'."""
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        red_img = Image.new("RGB", (256, 256), color="red")
        img_vec = service.embed_image(red_img)
        red_text_vec = service.embed_text("a red square")
        blue_text_vec = service.embed_text("a blue ocean")

        sim_red = float(np.dot(img_vec, red_text_vec))
        sim_blue = float(np.dot(img_vec, blue_text_vec))
        assert sim_red > sim_blue
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_embeddings.py::TestContentEmbedding -v`
Expected: FAIL with `AttributeError: ... has no attribute 'embed_image'`

- [ ] **Step 3: Implement EmbeddingService with SigLIP 2**

Add to `src/assets/embeddings.py`:

```python
import torch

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


# ---------------------------------------------------------------------------
# EmbeddingService
# ---------------------------------------------------------------------------


class EmbeddingService:
    """Asset embedding service — content (SigLIP 2) and style (HSV+stats)."""

    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Embed a PIL Image into a normalized 1152d SigLIP 2 vector."""
        model, processor = _get_model_and_processor()
        inputs = processor(images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            features = model.get_image_features(**inputs)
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
            features = model.get_text_features(**inputs)
        vec = features[0].cpu().numpy().astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        return vec
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_embeddings.py::TestContentEmbedding -v`
Expected: 5 passed (first run will download ~1.6GB model, subsequent runs use cache)

- [ ] **Step 5: Commit**

```bash
git add src/assets/embeddings.py tests/test_embeddings.py
git commit -m "feat: add SigLIP 2 content embedding (image + text)"
```

---

### Task 3: Video Keyframe and Representative Embedding

Build on Task 1 (frame extraction) and Task 2 (image embedding) to embed videos.

**Files:**
- Modify: `src/assets/embeddings.py`
- Modify: `tests/test_embeddings.py`

**Context:** `embed_video_keyframes` extracts N frames and embeds each. `embed_video_representative` picks the frame whose embedding is closest to the mean of all keyframe embeddings (the "medoid" — NOT the mean vector itself, because averaging in embedding space produces a blurry vector that matches nothing well).

- [ ] **Step 1: Write failing tests for video embedding**

```python
# tests/test_embeddings.py — add to existing file


@requires_ffmpeg
@requires_ml
class TestVideoEmbedding:
    def test_embed_video_keyframes_count(self, tmp_path):
        """embed_video_keyframes returns one embedding per requested frame."""
        video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vecs = service.embed_video_keyframes(video, num_frames=3)
        assert len(vecs) == 3

    def test_embed_video_keyframes_shape(self, tmp_path):
        """Each keyframe embedding is 1152d and normalized."""
        video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vecs = service.embed_video_keyframes(video, num_frames=2)
        for vec in vecs:
            assert vec.shape == (1152,)
            assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    def test_embed_video_representative_is_real_frame(self, tmp_path):
        """Representative embedding must be one of the keyframe embeddings, not their mean."""
        video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        keyframes = service.embed_video_keyframes(video, num_frames=3)
        representative = service.embed_video_representative(video)

        # Must match one of the keyframes exactly
        matches = [np.allclose(representative, kf, atol=1e-6) for kf in keyframes]
        assert any(matches), "Representative must be one of the actual keyframe embeddings"

    def test_embed_video_representative_shape(self, tmp_path):
        """Representative embedding is 1152d and normalized."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vec = service.embed_video_representative(video)
        assert vec.shape == (1152,)
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_embeddings.py::TestVideoEmbedding -v`
Expected: FAIL with `AttributeError`

- [ ] **Step 3: Implement video embedding methods**

Add to `EmbeddingService` class in `src/assets/embeddings.py`:

```python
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
        # Find the keyframe closest to the mean (medoid)
        similarities = [float(np.dot(kf, mean_vec)) for kf in keyframes]
        best_idx = int(np.argmax(similarities))
        return keyframes[best_idx]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_embeddings.py::TestVideoEmbedding -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/assets/embeddings.py tests/test_embeddings.py
git commit -m "feat: add video keyframe and representative embedding"
```

---

### Task 4: Style Embedding — HSV Histogram and Statistics

Compute a lightweight, non-neural embedding capturing HOW a clip looks.

**Files:**
- Modify: `src/assets/embeddings.py`
- Modify: `tests/test_embeddings.py`

**Context:** The style embedding is 149d: 128d HSV histogram (8 hue × 4 saturation × 4 value bins) + 21d statistics (brightness mean/std, saturation mean/std, contrast ratio, 5 dominant colors × 3 HSV values, color diversity). Uses Pillow for HSV conversion (Pillow HSV range: H=0-255, S=0-255, V=0-255 — different from OpenCV). Frames resized to 256×256 before K-means to keep it fast.

- [ ] **Step 1: Write failing tests for style embedding**

```python
# tests/test_embeddings.py — add to existing file

from src.assets.embeddings import STYLE_VECTOR_DIM


# ---------------------------------------------------------------------------
# Style embedding
# ---------------------------------------------------------------------------


@requires_ffmpeg
class TestStyleEmbedding:
    def test_compute_style_vector_shape(self, tmp_path):
        """Style vector has correct dimensionality (149d)."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="orange")
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vec = service.compute_style_vector(video)
        assert vec.shape == (STYLE_VECTOR_DIM,)

    def test_compute_style_vector_normalized(self, tmp_path):
        """Style vector is L2-normalized."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="green")
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vec = service.compute_style_vector(video)
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    def test_style_similarity_same_video(self, tmp_path):
        """Same video should have high style self-similarity."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="blue")
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vec = service.compute_style_vector(video)
        sim = service.style_similarity(vec, vec)
        assert sim == pytest.approx(1.0, abs=1e-5)

    def test_style_similarity_different_colors(self, tmp_path):
        """Visually different videos should have lower style similarity."""
        warm_video = _make_test_video(tmp_path / "warm.mp4", duration=3.0, color="0xFF8800")
        cold_video = _make_test_video(tmp_path / "cold.mp4", duration=3.0, color="0x0044FF")
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        warm_vec = service.compute_style_vector(warm_video)
        cold_vec = service.compute_style_vector(cold_video)
        sim = service.style_similarity(warm_vec, cold_vec)
        # Different solid colors should not be identical
        assert sim < 0.95

    def test_style_similarity_range(self, tmp_path):
        """style_similarity returns a value between -1 and 1."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="red")
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        vec = service.compute_style_vector(video)
        # Create a slightly different vector
        other = vec.copy()
        other[0] += 0.1
        other = other / np.linalg.norm(other)
        sim = service.style_similarity(vec, other)
        assert -1.0 <= sim <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_embeddings.py::TestStyleEmbedding -v`
Expected: FAIL with `ImportError` (STYLE_VECTOR_DIM not defined)

- [ ] **Step 3: Implement style embedding**

Add to `src/assets/embeddings.py`:

```python
from sklearn.cluster import KMeans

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
```

Add methods to `EmbeddingService`:

```python
    def _compute_hsv_histogram(self, frame: Image.Image) -> np.ndarray:
        """Compute a binned HSV histogram (128 bins) from a PIL Image.

        Pillow HSV ranges: H=0-255, S=0-255, V=0-255.
        Bins: 8 hue × 4 saturation × 4 value.
        """
        hsv = frame.convert("HSV")
        pixels = np.array(hsv).reshape(-1, 3).astype(np.float32)

        h, s, v = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        h_bins = np.clip((h / 256 * HSV_HUE_BINS).astype(int), 0, HSV_HUE_BINS - 1)
        s_bins = np.clip((s / 256 * HSV_SAT_BINS).astype(int), 0, HSV_SAT_BINS - 1)
        v_bins = np.clip((v / 256 * HSV_VAL_BINS).astype(int), 0, HSV_VAL_BINS - 1)

        flat_idx = h_bins * (HSV_SAT_BINS * HSV_VAL_BINS) + s_bins * HSV_VAL_BINS + v_bins
        histogram = np.bincount(flat_idx, minlength=HSV_HISTOGRAM_DIM).astype(np.float32)
        histogram = histogram / histogram.sum()
        return histogram

    def _compute_frame_stats(self, frame: Image.Image) -> np.ndarray:
        """Compute per-frame statistics (21d) from HSV pixel values.

        Returns: [mean_brightness, brightness_std, mean_saturation, saturation_std,
                  contrast_ratio, dominant_color_0_h, _s, _v, ..., dominant_color_4_h,
                  _s, _v, color_diversity]
        """
        hsv = frame.convert("HSV")
        pixels = np.array(hsv).reshape(-1, 3).astype(np.float32)
        h, s, v = pixels[:, 0], pixels[:, 1], pixels[:, 2]

        # Brightness and saturation stats (normalized to 0-1)
        mean_brightness = float(v.mean() / 255.0)
        brightness_std = float(v.std() / 255.0)
        mean_saturation = float(s.mean() / 255.0)
        saturation_std = float(s.std() / 255.0)

        # Contrast ratio: V_p95 / V_p5 (avoid division by zero)
        v_p5 = float(np.percentile(v, 5))
        v_p95 = float(np.percentile(v, 95))
        contrast_ratio = v_p95 / max(v_p5, 1.0)

        # Dominant colors via K-means (resize for speed)
        small = frame.resize(KMEANS_FRAME_SIZE, Image.Resampling.LANCZOS)
        small_hsv = np.array(small.convert("HSV")).reshape(-1, 3).astype(np.float32)
        kmeans = KMeans(n_clusters=KMEANS_N_COLORS, n_init=3, random_state=42)
        kmeans.fit(small_hsv)
        # Sort clusters by size (largest first)
        labels, counts = np.unique(kmeans.labels_, return_counts=True)
        sorted_indices = np.argsort(-counts)
        centers = kmeans.cluster_centers_[sorted_indices]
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
        2. Compute HSV histogram (128d) per frame, average across frames.
        3. Compute per-frame statistics (21d), average across frames.
        4. Concatenate histogram + stats, L2-normalize.
        """
        frames = extract_frames(video_path, num_frames=sample_frames)

        histograms = [self._compute_hsv_histogram(f) for f in frames]
        avg_histogram = np.mean(histograms, axis=0)

        stats_list = [self._compute_frame_stats(f) for f in frames]
        avg_stats = np.mean(stats_list, axis=0)

        vec = np.concatenate([avg_histogram, avg_stats])
        vec = vec / np.linalg.norm(vec)
        return vec

    @staticmethod
    def style_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Cosine similarity between two style vectors."""
        return float(np.dot(vec_a, vec_b))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_embeddings.py::TestStyleEmbedding -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/assets/embeddings.py tests/test_embeddings.py
git commit -m "feat: add style embedding (HSV histogram + stats)"
```

---

### Task 5: Combined Interface — embed_asset

Wire content and style embeddings into a single `embed_asset()` method returning `AssetEmbeddings`.

**Files:**
- Modify: `src/assets/embeddings.py`
- Modify: `tests/test_embeddings.py`

- [ ] **Step 1: Write failing tests for embed_asset**

```python
# tests/test_embeddings.py — add to existing file


@requires_ffmpeg
@requires_ml
class TestEmbedAsset:
    def test_embed_asset_returns_dataclass(self, tmp_path):
        """embed_asset returns an AssetEmbeddings dataclass."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
        from src.assets.embeddings import AssetEmbeddings, EmbeddingService

        service = EmbeddingService()
        result = service.embed_asset(video)
        assert isinstance(result, AssetEmbeddings)

    def test_embed_asset_content_shape(self, tmp_path):
        """Content embedding is 1152d."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        result = service.embed_asset(video)
        assert result.content_embedding.shape == (1152,)
        assert np.linalg.norm(result.content_embedding) == pytest.approx(1.0, abs=1e-5)

    def test_embed_asset_style_shape(self, tmp_path):
        """Style embedding is 149d."""
        video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        result = service.embed_asset(video)
        assert result.style_embedding.shape == (STYLE_VECTOR_DIM,)
        assert np.linalg.norm(result.style_embedding) == pytest.approx(1.0, abs=1e-5)

    def test_embed_asset_keyframes(self, tmp_path):
        """Keyframe embeddings are included for inspection."""
        video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
        from src.assets.embeddings import EmbeddingService

        service = EmbeddingService()
        result = service.embed_asset(video)
        assert len(result.keyframe_embeddings) == 3
        for kf in result.keyframe_embeddings:
            assert kf.shape == (1152,)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_embeddings.py::TestEmbedAsset -v`
Expected: FAIL with `AttributeError: ... has no attribute 'embed_asset'`

- [ ] **Step 3: Implement embed_asset**

Add to `EmbeddingService` class in `src/assets/embeddings.py`:

```python
    def embed_asset(self, video_path: Path) -> AssetEmbeddings:
        """Compute all embeddings for a video asset.

        Returns an AssetEmbeddings with:
        - content_embedding: 1152d SigLIP 2 representative vector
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_embeddings.py::TestEmbedAsset -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/assets/embeddings.py tests/test_embeddings.py
git commit -m "feat: add combined embed_asset interface"
```

---

### Task 6: Documentation — ARCHITECTURE.md

Update architecture docs to document the new embeddings module.

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Add embeddings module to ARCHITECTURE.md**

Add after the `### assets` section (currently a skeleton):

```markdown
### assets/embeddings

- **Path:** `src/assets/embeddings.py`
- **Status:** Implemented
- **Purpose:** Compute semantic content and visual style embeddings for video assets, enabling text-to-image retrieval and visual consistency filtering.
- **Key classes:**
  - `EmbeddingService` — Main class. `embed_image(image)` and `embed_text(text)` return normalized 1152d SigLIP 2 vectors. `embed_video_keyframes(video_path, num_frames)` extracts and embeds keyframes. `embed_video_representative(video_path)` returns the medoid keyframe embedding. `compute_style_vector(video_path, sample_frames)` returns a 149d HSV histogram + statistics vector. `style_similarity(vec_a, vec_b)` computes cosine similarity between style vectors. `embed_asset(video_path)` returns an `AssetEmbeddings` dataclass with all embeddings.
  - `AssetEmbeddings` — Dataclass: `content_embedding` (1152d), `style_embedding` (149d), `keyframe_embeddings` (list of 1152d vectors).
  - `extract_frames(video_path, num_frames)` — Module-level utility: extracts evenly-spaced frames as PIL Images via ffmpeg.
- **Content embedding:** SigLIP 2 (`google/siglip2-so400m-patch14-384`) via `transformers`. Model lazy-loaded as module singleton, GPU if available, CPU fallback. Both image and text embed into the same 1152d space.
- **Style embedding (149d):** 128d HSV histogram (8 hue × 4 sat × 4 val bins, averaged across sampled frames) + 21d statistics (brightness mean/std, saturation mean/std, contrast ratio, 5 dominant colors via K-means on 256×256 resized frames, color diversity). L2-normalized.
- **Why two embeddings:** SigLIP entangles content and style. Separating style into a cheap vector enables: (1) search by CONTENT via SigLIP cosine, (2) filter by STYLE via style_similarity threshold, ensuring visual coherence without manual tagging.
- **Dependencies:** torch, transformers, Pillow, scikit-learn, numpy.
```

Update the assets section status from "Skeleton" to note that embeddings is implemented:

```markdown
### assets

- **Path:** `src/assets/`
- **Status:** Partially implemented (embeddings module)
- **Purpose:** Manage source assets (images, clips, fonts, audio) -- fetching, caching, organizing, and embedding them for the pipeline.
```

Add to the Key Files table:

```markdown
| `src/assets/embeddings.py` | EmbeddingService — SigLIP 2 content + HSV style embeddings |
| `tests/test_embeddings.py` | Tests for embedding service (unit + integration) |
```

Add to the Dependencies table:

```markdown
| torch | >=2.0.0 | GPU-accelerated tensor computation (SigLIP inference) |
| transformers | >=4.45.0 | SigLIP 2 model loading and inference |
| Pillow | >=10.0.0 | Image loading, HSV color space conversion |
| scikit-learn | >=1.3.0 | K-means clustering for dominant color extraction |
| numpy | >=1.24.0 | Numerical computation for embeddings |
```

Add test coverage entry:

```markdown
- `src/assets/embeddings.py` — covered by `tests/test_embeddings.py`:
  - Unit: frame extraction (count, type, single frame), content embedding (shape, normalization, text-image similarity sanity), style embedding (shape, normalization, self-similarity, cross-video dissimilarity), combined interface (dataclass, shapes, keyframes).
  - Integration tests require ffmpeg (marked with `@requires_ffmpeg`) and ML dependencies (marked with `@requires_ml`).
```

- [ ] **Step 2: Run all tests to verify nothing broken**

Run: `poetry run pytest -v`
Expected: All existing tests pass + new embedding tests pass

- [ ] **Step 3: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: add embeddings module to ARCHITECTURE.md"
```

---

## Test Summary

| Test Class | Tests | Requires |
|------------|-------|----------|
| `TestFrameExtraction` | 3 | ffmpeg |
| `TestContentEmbedding` | 5 | torch, transformers |
| `TestVideoEmbedding` | 4 | ffmpeg, torch, transformers |
| `TestStyleEmbedding` | 5 | ffmpeg |
| `TestEmbedAsset` | 4 | ffmpeg, torch, transformers |
| **Total** | **21** | |
