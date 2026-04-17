"""Face detection, matching, and clustering for character consistency.

Uses ArcFace 512d embeddings. The detection backend is injected via the
``FaceBackend`` protocol so pure logic (matching, clustering, aggregation)
is unit-testable without loading ONNX models.

A ready-to-use backend wrapping InsightFace's ``buffalo_l`` pack is provided
by :class:`InsightFaceBackend`. It is lazy-initialized on first ``detect``
call so importing this module stays cheap.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from src.assets.database import CharacterRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class DetectedFace:
    """A single face detected in a frame with its 512d ArcFace embedding."""

    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (pixel coords)
    confidence: float  # detector confidence, 0..1
    embedding: np.ndarray  # 512d float32, unit-normalized by the backend


class FaceBackend(Protocol):
    """Protocol for swappable face detection backends."""

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:  # noqa: D401
        ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_unit(a), _unit(b)))


# ---------------------------------------------------------------------------
# FaceDetector — backend-agnostic logic
# ---------------------------------------------------------------------------


class FaceDetector:
    """Detect, match, and cluster faces for character consistency.

    Thresholds default to the design spec (match 0.55, cluster distance 0.55,
    min face area 5%, min detection confidence 0.6).
    """

    def __init__(
        self,
        backend: FaceBackend,
        match_threshold: float = 0.55,
        cluster_distance: float = 0.55,
        min_face_area_ratio: float = 0.05,
        min_detection_confidence: float = 0.6,
    ) -> None:
        self._backend = backend
        self.match_threshold = match_threshold
        self.cluster_distance = cluster_distance
        self.min_face_area_ratio = min_face_area_ratio
        self.min_detection_confidence = min_detection_confidence

    # ------------------------------------------------------------------ detect
    def detect_faces(self, frame: np.ndarray) -> list[DetectedFace]:
        """Run the backend, drop low-confidence and small faces."""
        raw = self._backend.detect(frame)
        if not raw:
            return []
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        filtered: list[DetectedFace] = []
        for f in raw:
            if f.confidence < self.min_detection_confidence:
                continue
            x0, y0, x1, y1 = f.bbox
            face_area = max(0, x1 - x0) * max(0, y1 - y0)
            if frame_area <= 0 or (face_area / frame_area) < self.min_face_area_ratio:
                continue
            filtered.append(f)
        return filtered

    # ------------------------------------------------------------------ match
    def match_to_characters(
        self,
        face_embedding: np.ndarray,
        characters: list[CharacterRecord],
        threshold: float | None = None,
    ) -> tuple[CharacterRecord, float] | None:
        """Return the best-matching character if similarity ≥ threshold, else None."""
        if threshold is None:
            threshold = self.match_threshold
        q = _unit(face_embedding)
        best: tuple[CharacterRecord, float] | None = None
        for char in characters:
            if char.face_embedding is None:
                continue
            sim = float(np.dot(q, _unit(np.asarray(char.face_embedding, dtype=np.float32))))
            if sim >= threshold and (best is None or sim > best[1]):
                best = (char, sim)
        return best

    # ------------------------------------------------------------------ cluster
    def cluster_faces(
        self,
        face_embeddings: list[np.ndarray],
        distance_threshold: float | None = None,
    ) -> list[list[int]]:
        """Agglomerative clustering on cosine distance. Returns indices per cluster."""
        if not face_embeddings:
            return []
        if len(face_embeddings) == 1:
            return [[0]]
        if distance_threshold is None:
            distance_threshold = self.cluster_distance

        # sklearn only imported here to keep top-level import cheap.
        from sklearn.cluster import AgglomerativeClustering

        vecs = np.stack([_unit(np.asarray(v, dtype=np.float32)) for v in face_embeddings])
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_threshold,
        )
        labels = clustering.fit_predict(vecs)
        groups: dict[int, list[int]] = {}
        for idx, label in enumerate(labels):
            groups.setdefault(int(label), []).append(idx)
        return list(groups.values())

    # ------------------------------------------------------------- aggregate
    def aggregate_keyframe_faces(
        self,
        faces_per_frame: list[list[DetectedFace]],
    ) -> list[np.ndarray]:
        """Collapse faces across keyframes of one clip into one centroid per person.

        Clusters every detected face across all keyframes. Each resulting cluster
        becomes one distinct person represented by the mean of its embeddings.
        """
        flat: list[np.ndarray] = []
        for frame_faces in faces_per_frame:
            for f in frame_faces:
                flat.append(np.asarray(f.embedding, dtype=np.float32))
        if not flat:
            return []
        clusters = self.cluster_faces(flat)
        centroids: list[np.ndarray] = []
        for group in clusters:
            stacked = np.stack([flat[i] for i in group])
            centroid = stacked.mean(axis=0).astype(np.float32)
            centroids.append(centroid)
        return centroids


# ---------------------------------------------------------------------------
# InsightFace backend
# ---------------------------------------------------------------------------


class InsightFaceBackend:
    """Face detection + ArcFace embedding via insightface buffalo_l on CPU.

    Models (~280MB) auto-download to ``~/.insightface/models/`` on first use.
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        det_size: tuple[int, int] = (640, 640),
    ) -> None:
        self._model_name = model_name
        self._providers = list(providers)
        self._det_size = det_size
        self._app = None  # lazy

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name=self._model_name, providers=self._providers)
        app.prepare(ctx_id=-1, det_size=self._det_size)
        self._app = app
        logger.info("InsightFace %s ready (providers=%s)", self._model_name, self._providers)

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:
        """Run detection + embedding on a BGR numpy frame."""
        self._ensure_loaded()
        assert self._app is not None
        faces = self._app.get(frame)
        out: list[DetectedFace] = []
        for face in faces:
            bbox = tuple(int(v) for v in face.bbox)  # type: ignore[assignment]
            emb = np.asarray(face.normed_embedding, dtype=np.float32)
            conf = float(getattr(face, "det_score", 0.0))
            out.append(DetectedFace(bbox=bbox, confidence=conf, embedding=emb))  # type: ignore[arg-type]
        return out
