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


# ---------------------------------------------------------------------------
# Style embedding
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_compute_style_vector_shape(tmp_path):
    """Style vector has correct dimensionality (149d)."""
    from src.assets.embeddings import STYLE_VECTOR_DIM, EmbeddingService

    video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="orange")
    service = EmbeddingService()
    vec = service.compute_style_vector(video)
    assert vec.shape == (STYLE_VECTOR_DIM,)


@requires_ffmpeg
def test_compute_style_vector_normalized(tmp_path):
    """Style vector is L2-normalized."""
    from src.assets.embeddings import EmbeddingService

    video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="green")
    service = EmbeddingService()
    vec = service.compute_style_vector(video)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)


@requires_ffmpeg
def test_style_similarity_same_video(tmp_path):
    """Same video should have high style self-similarity."""
    from src.assets.embeddings import EmbeddingService

    video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="blue")
    service = EmbeddingService()
    vec = service.compute_style_vector(video)
    sim = service.style_similarity(vec, vec)
    assert sim == pytest.approx(1.0, abs=1e-5)


@requires_ffmpeg
def test_style_similarity_different_colors(tmp_path):
    """Visually different videos should have lower style similarity."""
    from src.assets.embeddings import EmbeddingService

    warm_video = _make_test_video(tmp_path / "warm.mp4", duration=3.0, color="0xFF8800")
    cold_video = _make_test_video(tmp_path / "cold.mp4", duration=3.0, color="0x0044FF")
    service = EmbeddingService()
    warm_vec = service.compute_style_vector(warm_video)
    cold_vec = service.compute_style_vector(cold_video)
    sim = service.style_similarity(warm_vec, cold_vec)
    assert sim < 0.95


@requires_ffmpeg
def test_style_similarity_range(tmp_path):
    """style_similarity returns a value between -1 and 1."""
    from src.assets.embeddings import EmbeddingService

    video = _make_test_video(tmp_path / "test.mp4", duration=3.0, color="red")
    service = EmbeddingService()
    vec = service.compute_style_vector(video)
    other = vec.copy()
    other[0] += 0.1
    other = other / np.linalg.norm(other)
    sim = service.style_similarity(vec, other)
    assert -1.0 <= sim <= 1.0


# ---------------------------------------------------------------------------
# Combined embed_asset interface
# ---------------------------------------------------------------------------


@requires_ffmpeg
@requires_ml
def test_embed_asset_returns_dataclass(tmp_path):
    """embed_asset returns an AssetEmbeddings dataclass."""
    video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
    from src.assets.embeddings import AssetEmbeddings, EmbeddingService

    service = EmbeddingService()
    result = service.embed_asset(video)
    assert isinstance(result, AssetEmbeddings)


@requires_ffmpeg
@requires_ml
def test_embed_asset_content_shape(tmp_path):
    """Content embedding is 1152d."""
    video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    result = service.embed_asset(video)
    assert result.content_embedding.shape == (1152,)
    assert np.linalg.norm(result.content_embedding) == pytest.approx(1.0, abs=1e-5)


@requires_ffmpeg
@requires_ml
def test_embed_asset_style_shape(tmp_path):
    """Style embedding is 149d."""
    from src.assets.embeddings import STYLE_VECTOR_DIM, EmbeddingService

    video = _make_test_video(tmp_path / "test.mp4", duration=3.0)
    service = EmbeddingService()
    result = service.embed_asset(video)
    assert result.style_embedding.shape == (STYLE_VECTOR_DIM,)
    assert np.linalg.norm(result.style_embedding) == pytest.approx(1.0, abs=1e-5)


@requires_ffmpeg
@requires_ml
def test_embed_asset_keyframes(tmp_path):
    """Keyframe embeddings are included for inspection."""
    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import EmbeddingService

    service = EmbeddingService()
    result = service.embed_asset(video)
    assert len(result.keyframe_embeddings) == 3
    for kf in result.keyframe_embeddings:
        assert kf.shape == (1152,)


# ---------------------------------------------------------------------------
# embed_asset_full interface
# ---------------------------------------------------------------------------


@requires_ffmpeg
@requires_ml
class TestEmbedAssetFull:
    def test_returns_five_keyframe_content_embeddings(self, tmp_path):
        video = _make_test_video(tmp_path / "full.mp4", duration=5.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        assert len(result.keyframe_embeddings) == 5
        for kf in result.keyframe_embeddings:
            assert kf.shape == (1152,)
            assert abs(np.linalg.norm(kf) - 1.0) < 1e-4

    def test_returns_five_keyframe_style_embeddings(self, tmp_path):
        video = _make_test_video(tmp_path / "full_style.mp4", duration=5.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        assert len(result.keyframe_style_embeddings) == 5
        for sv in result.keyframe_style_embeddings:
            assert sv.shape == (149,)
            assert abs(np.linalg.norm(sv) - 1.0) < 1e-4

    def test_aggregate_is_normalized_mean(self, tmp_path):
        video = _make_test_video(tmp_path / "full_mean.mp4", duration=5.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        expected_mean = np.mean(result.keyframe_embeddings, axis=0)
        expected_mean = expected_mean / np.linalg.norm(expected_mean)
        np.testing.assert_allclose(result.content_embedding, expected_mean, atol=1e-5)

    def test_timestamps_are_correct(self, tmp_path):
        video = _make_test_video(tmp_path / "full_ts.mp4", duration=6.0)
        from src.assets.embeddings import EmbeddingService
        service = EmbeddingService()
        result = service.embed_asset_full(video, num_frames=5)
        assert len(result.keyframe_timestamps) == 5
        for i, ts in enumerate(result.keyframe_timestamps):
            expected = 6.0 * (i + 1) / 6
            assert abs(ts - expected) < 0.1


@requires_ffmpeg
@requires_ml
class TestComputeStyleFromFrame:
    def test_single_frame_style_vector(self, tmp_path):
        video = _make_test_video(tmp_path / "style_frame.mp4", duration=2.0, color="blue")
        from src.assets.embeddings import EmbeddingService, extract_frames
        frames = extract_frames(video, num_frames=1)
        service = EmbeddingService()
        style_vec = service.compute_style_from_frame(frames[0])
        assert style_vec.shape == (149,)
        assert abs(np.linalg.norm(style_vec) - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# auto_tag with pre-computed embeddings
# ---------------------------------------------------------------------------


@requires_ffmpeg
@requires_ml
class TestAutoTagPrecomputed:
    def test_auto_tag_with_precomputed_matches_fresh(self, tmp_path):
        """auto_tag with pre-computed embeddings returns same tags as fresh extraction."""
        video = _make_test_video(tmp_path / "autotag.mp4", duration=3.0, color="green")
        from src.assets.database import AssetDatabase
        from src.assets.embeddings import EmbeddingService, extract_frames
        from src.assets.ingest import AssetIngestor
        from unittest.mock import MagicMock

        mock_db = MagicMock(spec=AssetDatabase)
        service = EmbeddingService()
        ingestor = AssetIngestor(mock_db, service, tmp_path)

        # Fresh tags (extracts frames internally)
        tags_fresh = ingestor.auto_tag(video_path=video)

        # Pre-computed embeddings
        frames = extract_frames(video, num_frames=3)
        frame_embeddings = [service.embed_image(f) for f in frames]
        tags_precomputed = ingestor.auto_tag(frame_embeddings=frame_embeddings)

        assert tags_fresh == tags_precomputed

    def test_auto_tag_precomputed_skips_frame_extraction(self, tmp_path):
        """When frame_embeddings is provided, no ffmpeg calls are made."""
        from src.assets.database import AssetDatabase
        from src.assets.embeddings import EmbeddingService
        from src.assets.ingest import AssetIngestor
        from unittest.mock import MagicMock, patch

        mock_db = MagicMock(spec=AssetDatabase)
        service = EmbeddingService()
        ingestor = AssetIngestor(mock_db, service, tmp_path)

        fake_embeddings = [np.random.randn(1152).astype(np.float32) for _ in range(3)]
        for i in range(len(fake_embeddings)):
            fake_embeddings[i] = fake_embeddings[i] / np.linalg.norm(fake_embeddings[i])

        with patch("src.assets.embeddings.extract_frames") as mock_extract:
            ingestor.auto_tag(frame_embeddings=fake_embeddings)
            mock_extract.assert_not_called()


# ---------------------------------------------------------------------------
# embed_texts batch method
# ---------------------------------------------------------------------------


@requires_ml
def test_embed_texts_batch_matches_sequential():
    from src.assets.embeddings import EmbeddingService
    svc = EmbeddingService()
    texts = ["a red car", "sunset over ocean", "product close-up"]
    batch_results = svc.embed_texts(texts)
    sequential_results = [svc.embed_text(t) for t in texts]
    assert len(batch_results) == 3
    for b, s in zip(batch_results, sequential_results):
        assert b.shape == (1152,)
        assert np.allclose(b, s, atol=1e-5)


@requires_ml
def test_embed_texts_empty_list():
    from src.assets.embeddings import EmbeddingService
    svc = EmbeddingService()
    assert svc.embed_texts([]) == []


@requires_ml
def test_embed_texts_single_matches_embed_text():
    from src.assets.embeddings import EmbeddingService
    svc = EmbeddingService()
    batch = svc.embed_texts(["hello world"])
    single = svc.embed_text("hello world")
    assert np.allclose(batch[0], single, atol=1e-5)
