"""Tests for src/assets/face_detector.py — face detection, matching, clustering."""
from __future__ import annotations

import uuid

import numpy as np
import pytest

from src.assets.database import CharacterRecord


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    """Deterministic unit vector from a seed."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    v /= np.linalg.norm(v)
    return v


def _near(base: np.ndarray, noise_scale: float, seed: int) -> np.ndarray:
    """Return a vector close to base but offset by noise, re-normalized."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(base.shape).astype(np.float32) * noise_scale
    v = base + noise
    v /= np.linalg.norm(v)
    return v


class _StubBackend:
    """Backend that returns caller-configured DetectedFace lists keyed by frame id."""

    def __init__(self, results_by_shape: dict[tuple[int, int], list] | None = None):
        from src.assets.face_detector import DetectedFace  # noqa: F401
        self._results: list[list] = []

    def queue(self, faces: list) -> None:
        self._results.append(faces)

    def detect(self, frame):  # noqa: ANN001, D401 — matches FaceBackend protocol
        if not self._results:
            return []
        return self._results.pop(0)


# ---------------------------------------------------------------------------
# DetectedFace dataclass
# ---------------------------------------------------------------------------


def test_detected_face_defaults():
    from src.assets.face_detector import DetectedFace
    emb = _unit_vec(1)
    face = DetectedFace(bbox=(0, 0, 100, 100), confidence=0.95, embedding=emb)
    assert face.bbox == (0, 0, 100, 100)
    assert face.confidence == 0.95
    assert np.array_equal(face.embedding, emb)


# ---------------------------------------------------------------------------
# match_to_characters
# ---------------------------------------------------------------------------


class TestMatchToCharacters:
    def test_returns_best_match_above_threshold(self):
        from src.assets.face_detector import FaceDetector
        char_emb = _unit_vec(1)
        query = _near(char_emb, noise_scale=0.02, seed=99)  # high similarity
        char = CharacterRecord(
            id=uuid.uuid4(), name="Sarah", face_embedding=char_emb,
        )
        detector = FaceDetector(backend=_StubBackend(), match_threshold=0.55)
        result = detector.match_to_characters(query, [char])
        assert result is not None
        matched, score = result
        assert matched.id == char.id
        assert score > 0.55

    def test_returns_none_below_threshold(self):
        from src.assets.face_detector import FaceDetector
        char = CharacterRecord(
            id=uuid.uuid4(), name="Sarah", face_embedding=_unit_vec(1),
        )
        query = _unit_vec(9999)  # orthogonal-ish, low similarity
        detector = FaceDetector(backend=_StubBackend(), match_threshold=0.55)
        assert detector.match_to_characters(query, [char]) is None

    def test_picks_best_of_multiple(self):
        from src.assets.face_detector import FaceDetector
        base = _unit_vec(1)
        near_char = CharacterRecord(
            id=uuid.uuid4(), name="Near", face_embedding=_near(base, 0.02, 2),
        )
        far_char = CharacterRecord(
            id=uuid.uuid4(), name="Far", face_embedding=_unit_vec(500),
        )
        detector = FaceDetector(backend=_StubBackend(), match_threshold=0.3)
        result = detector.match_to_characters(base, [far_char, near_char])
        assert result is not None
        matched, _ = result
        assert matched.id == near_char.id

    def test_skips_characters_without_embedding(self):
        from src.assets.face_detector import FaceDetector
        char = CharacterRecord(id=uuid.uuid4(), name="NoEmb", face_embedding=None)
        detector = FaceDetector(backend=_StubBackend(), match_threshold=0.1)
        assert detector.match_to_characters(_unit_vec(1), [char]) is None

    def test_empty_character_list_returns_none(self):
        from src.assets.face_detector import FaceDetector
        detector = FaceDetector(backend=_StubBackend())
        assert detector.match_to_characters(_unit_vec(1), []) is None


# ---------------------------------------------------------------------------
# cluster_faces
# ---------------------------------------------------------------------------


class TestClusterFaces:
    def test_groups_similar_embeddings(self):
        from src.assets.face_detector import FaceDetector
        a = _unit_vec(1)
        cluster_a = [a, _near(a, 0.02, 2), _near(a, 0.02, 3)]
        b = _unit_vec(500)
        cluster_b = [b, _near(b, 0.02, 501)]
        all_vecs = cluster_a + cluster_b
        detector = FaceDetector(backend=_StubBackend(), cluster_distance=0.55)
        clusters = detector.cluster_faces(all_vecs)
        # Expect 2 clusters: indices {0,1,2} and {3,4}
        assert len(clusters) == 2
        sorted_clusters = sorted([sorted(c) for c in clusters], key=len, reverse=True)
        assert sorted_clusters[0] == [0, 1, 2]
        assert sorted_clusters[1] == [3, 4]

    def test_single_embedding_one_cluster(self):
        from src.assets.face_detector import FaceDetector
        detector = FaceDetector(backend=_StubBackend())
        clusters = detector.cluster_faces([_unit_vec(1)])
        assert clusters == [[0]]

    def test_empty_input_empty_output(self):
        from src.assets.face_detector import FaceDetector
        detector = FaceDetector(backend=_StubBackend())
        assert detector.cluster_faces([]) == []

    def test_all_distinct_produces_n_clusters(self):
        from src.assets.face_detector import FaceDetector
        vecs = [_unit_vec(s) for s in (1, 500, 9000)]
        detector = FaceDetector(backend=_StubBackend(), cluster_distance=0.2)
        clusters = detector.cluster_faces(vecs)
        assert len(clusters) == 3


# ---------------------------------------------------------------------------
# detect_faces — quality filters (confidence, area)
# ---------------------------------------------------------------------------


class TestDetectFacesFilters:
    def test_filters_low_confidence(self):
        from src.assets.face_detector import DetectedFace, FaceDetector
        backend = _StubBackend()
        emb = _unit_vec(1)
        # Frame dims 1000x1000 = 1,000,000 px; face 200x200 = 40,000 px = 4% — below 5%
        # But confidence is the failing criterion here.
        backend.queue([
            DetectedFace(bbox=(0, 0, 500, 500), confidence=0.95, embedding=emb),
            DetectedFace(bbox=(0, 0, 500, 500), confidence=0.4, embedding=emb),
        ])
        detector = FaceDetector(
            backend=backend, min_detection_confidence=0.6, min_face_area_ratio=0.0,
        )
        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        faces = detector.detect_faces(frame)
        assert len(faces) == 1
        assert faces[0].confidence == 0.95

    def test_filters_small_faces(self):
        from src.assets.face_detector import DetectedFace, FaceDetector
        backend = _StubBackend()
        emb = _unit_vec(1)
        # 1000x1000 frame; big face 500x500 = 25%; small face 100x100 = 1%
        backend.queue([
            DetectedFace(bbox=(0, 0, 500, 500), confidence=0.95, embedding=emb),
            DetectedFace(bbox=(0, 0, 100, 100), confidence=0.95, embedding=emb),
        ])
        detector = FaceDetector(
            backend=backend, min_detection_confidence=0.0, min_face_area_ratio=0.05,
        )
        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        faces = detector.detect_faces(frame)
        assert len(faces) == 1
        assert faces[0].bbox == (0, 0, 500, 500)

    def test_passes_when_all_quality_filters_satisfied(self):
        from src.assets.face_detector import DetectedFace, FaceDetector
        backend = _StubBackend()
        backend.queue([
            DetectedFace(bbox=(0, 0, 400, 400), confidence=0.9, embedding=_unit_vec(1)),
        ])
        detector = FaceDetector(
            backend=backend, min_detection_confidence=0.6, min_face_area_ratio=0.05,
        )
        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        faces = detector.detect_faces(frame)
        assert len(faces) == 1


# ---------------------------------------------------------------------------
# aggregate_keyframe_faces — average across keyframes for same person
# ---------------------------------------------------------------------------


class TestAggregateKeyframeFaces:
    def test_one_person_across_frames_returns_single_centroid(self):
        from src.assets.face_detector import DetectedFace, FaceDetector
        detector = FaceDetector(backend=_StubBackend(), cluster_distance=0.55)
        base = _unit_vec(1)
        frames = [
            [DetectedFace(bbox=(0, 0, 1, 1), confidence=0.9, embedding=base)],
            [DetectedFace(bbox=(0, 0, 1, 1), confidence=0.9, embedding=_near(base, 0.02, 2))],
            [DetectedFace(bbox=(0, 0, 1, 1), confidence=0.9, embedding=_near(base, 0.02, 3))],
        ]
        result = detector.aggregate_keyframe_faces(frames)
        assert len(result) == 1
        # Embedding is mean of the three; all three are near base.
        np.testing.assert_allclose(result[0], (frames[0][0].embedding
                                               + frames[1][0].embedding
                                               + frames[2][0].embedding) / 3.0, atol=1e-5)

    def test_two_people_produces_two_centroids(self):
        from src.assets.face_detector import DetectedFace, FaceDetector
        detector = FaceDetector(backend=_StubBackend(), cluster_distance=0.55)
        a = _unit_vec(1)
        b = _unit_vec(500)
        frames = [
            [
                DetectedFace(bbox=(0, 0, 1, 1), confidence=0.9, embedding=a),
                DetectedFace(bbox=(0, 0, 1, 1), confidence=0.9, embedding=b),
            ],
            [
                DetectedFace(bbox=(0, 0, 1, 1), confidence=0.9, embedding=_near(a, 0.02, 2)),
                DetectedFace(bbox=(0, 0, 1, 1), confidence=0.9, embedding=_near(b, 0.02, 502)),
            ],
        ]
        result = detector.aggregate_keyframe_faces(frames)
        assert len(result) == 2

    def test_no_faces_returns_empty(self):
        from src.assets.face_detector import FaceDetector
        detector = FaceDetector(backend=_StubBackend())
        assert detector.aggregate_keyframe_faces([[], [], []]) == []
