"""Tests for src/assets/embeddings.py — asset embedding service."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Skip all tests if ffmpeg is not installed
requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)


def _has_ml_deps() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


requires_ml = pytest.mark.skipif(
    not _has_ml_deps(),
    reason="torch/transformers not available",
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
def test_extract_frames_count(tmp_path):
    """extract_frames returns the requested number of PIL images."""
    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import extract_frames

    frames = extract_frames(video, num_frames=3)
    assert len(frames) == 3


@requires_ffmpeg
def test_extract_frames_are_pil_images(tmp_path):
    """Each extracted frame is a PIL Image."""
    from PIL import Image

    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import extract_frames

    frames = extract_frames(video, num_frames=2)
    for frame in frames:
        assert isinstance(frame, Image.Image)


@requires_ffmpeg
def test_extract_frames_single(tmp_path):
    """Extracting a single frame works."""
    video = _make_test_video(tmp_path / "test.mp4", duration=2.0)
    from src.assets.embeddings import extract_frames

    frames = extract_frames(video, num_frames=1)
    assert len(frames) == 1


# ---------------------------------------------------------------------------
# Content embedding (SigLIP 2)
# ---------------------------------------------------------------------------


@requires_ml
def test_embed_image_shape():
    """Image embedding returns a 1152d vector."""
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    img = Image.new("RGB", (256, 256), color="red")
    vec = service.embed_image(img)
    assert vec.shape == (1152,)


@requires_ml
def test_embed_image_normalized():
    """Image embedding is L2-normalized."""
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    img = Image.new("RGB", (256, 256), color="blue")
    vec = service.embed_image(img)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)


@requires_ml
def test_embed_text_shape():
    """Text embedding returns a 1152d vector."""
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    vec = service.embed_text("a red square")
    assert vec.shape == (1152,)


@requires_ml
def test_embed_text_normalized():
    """Text embedding is L2-normalized."""
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    vec = service.embed_text("a blue ocean")
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)


@requires_ml
def test_text_image_similarity_sanity():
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


# ---------------------------------------------------------------------------
# Video embedding
# ---------------------------------------------------------------------------


@requires_ffmpeg
@requires_ml
def test_embed_video_keyframes_count(tmp_path):
    """embed_video_keyframes returns one embedding per requested frame."""
    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    vecs = service.embed_video_keyframes(video, num_frames=3)
    assert len(vecs) == 3


@requires_ffmpeg
@requires_ml
def test_embed_video_keyframes_shape(tmp_path):
    """Each keyframe embedding is 1152d and normalized."""
    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    vecs = service.embed_video_keyframes(video, num_frames=2)
    for vec in vecs:
        assert vec.shape == (1152,)
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)


@requires_ffmpeg
@requires_ml
def test_embed_video_representative_is_real_frame(tmp_path):
    """Representative embedding must be one of the keyframe embeddings, not their mean."""
    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    keyframes = service.embed_video_keyframes(video, num_frames=3)
    representative = service.embed_video_representative(video)

    matches = [np.allclose(representative, kf, atol=1e-6) for kf in keyframes]
    assert any(matches), "Representative must be one of the actual keyframe embeddings"


@requires_ffmpeg
@requires_ml
def test_embed_video_representative_shape(tmp_path):
    """Representative embedding is 1152d and normalized."""
    video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    vec = service.embed_video_representative(video)
    assert vec.shape == (1152,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)
