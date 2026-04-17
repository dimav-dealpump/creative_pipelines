"""Unit tests for face-processing helpers on AssetIngestor.

These exercise the per-scene face detect-and-link flow and the end-of-ingest
cluster-and-create-unknown-character flow without requiring SigLIP, ffmpeg,
or real image data. A stub ``FaceDetector`` short-circuits the backend so the
test asserts behavior of the orchestration, not the model.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
import pytest

from src.assets.database import CharacterRecord

requires_db = pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="TEST_DATABASE_URL not set or not PostgreSQL",
)


def _unit(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    v /= np.linalg.norm(v)
    return v


class _FakeFaceDetector:
    """Stand-in for ``FaceDetector`` with scripted per-scene face lists."""

    match_threshold = 0.55
    cluster_distance = 0.55

    def __init__(
        self,
        faces_by_path: dict[Path, list[np.ndarray]],
        match_result=None,
    ):
        self._by_path = {Path(p): v for p, v in faces_by_path.items()}
        # match_result is a callable(embedding, characters) -> (char, sim) | None
        self._match_result = match_result or (lambda emb, chars: None)

    def detect_and_aggregate(self, scene_path: Path) -> list[np.ndarray]:
        return list(self._by_path.get(Path(scene_path), []))

    def match_to_characters(self, embedding, characters):
        return self._match_result(embedding, characters)

    def cluster_faces(self, embeddings):
        # Simple stub: group all into one cluster. Individual tests override via init arg.
        if not embeddings:
            return []
        return [list(range(len(embeddings)))]


@pytest.fixture
def db():
    from src.assets.database import AssetDatabase
    test_url = os.environ.get("TEST_DATABASE_URL", "")
    prod_url = os.environ.get("DATABASE_URL", "")
    if test_url and prod_url and test_url == prod_url:
        raise RuntimeError(
            "TEST_DATABASE_URL must differ from DATABASE_URL — refusing to run."
        )
    database = AssetDatabase(test_url)
    database.migrate()
    yield database
    with database._conn() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM character_face_samples;")
        cur.execute("DELETE FROM asset_characters;")
        cur.execute("DELETE FROM asset_keyframes;")
        cur.execute("DELETE FROM assets;")
        cur.execute("DELETE FROM source_videos;")
        cur.execute("DELETE FROM characters;")
    database.close()


class TestProcessFacesForScene:
    @requires_db
    def test_matched_face_links_asset_and_adds_sample(self, db, tmp_path):
        from src.assets.database import AssetRecord, SourceVideoRecord
        from src.assets.ingest import AssetIngestor

        # Seed existing character with a known embedding
        char_emb = _unit(1)
        char_id = db.insert_character(
            CharacterRecord(name="Sarah", face_embedding=char_emb)
        )
        # Create source video + asset to link
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path=str(tmp_path / "v.mp4"), filename="v.mp4")
        )
        asset_id = db.insert_asset(
            AssetRecord(
                file_path=str(tmp_path / "scene.mp4"),
                filename="scene.mp4",
                source_video_id=video_id,
            )
        )

        # The detector returns a face very close to char_emb for this scene
        face_emb = char_emb.copy()
        fake_detector = _FakeFaceDetector(
            faces_by_path={tmp_path / "scene.mp4": [face_emb]},
            match_result=lambda e, chars: (chars[0], 0.98) if chars else None,
        )

        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=fake_detector,
        )
        unmatched: list[tuple[uuid.UUID, np.ndarray]] = []
        ingestor._process_faces_for_scene(
            asset_id=asset_id,
            scene_path=tmp_path / "scene.mp4",
            all_characters=db.list_characters(),
            unmatched_acc=unmatched,
        )

        # Asset is linked to existing character; one sample added
        links = db.get_characters_for_asset(asset_id)
        assert len(links) == 1
        assert links[0][0].id == char_id
        assert links[0][1] == pytest.approx(0.98)
        samples = db.get_face_samples(char_id)
        assert len(samples) == 1
        assert unmatched == []

    @requires_db
    def test_unmatched_face_accumulates_and_does_not_link(self, db, tmp_path):
        from src.assets.database import AssetRecord, SourceVideoRecord
        from src.assets.ingest import AssetIngestor

        video_id = db.insert_source_video(
            SourceVideoRecord(file_path=str(tmp_path / "v.mp4"), filename="v.mp4")
        )
        asset_id = db.insert_asset(
            AssetRecord(
                file_path=str(tmp_path / "scene.mp4"),
                filename="scene.mp4",
                source_video_id=video_id,
            )
        )

        face_emb = _unit(500)
        fake_detector = _FakeFaceDetector(
            faces_by_path={tmp_path / "scene.mp4": [face_emb]},
            match_result=lambda e, chars: None,  # no match
        )

        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=fake_detector,
        )
        unmatched: list[tuple[uuid.UUID, np.ndarray]] = []
        ingestor._process_faces_for_scene(
            asset_id=asset_id,
            scene_path=tmp_path / "scene.mp4",
            all_characters=[],
            unmatched_acc=unmatched,
        )

        assert db.get_characters_for_asset(asset_id) == []
        assert len(unmatched) == 1
        assert unmatched[0][0] == asset_id
        np.testing.assert_allclose(unmatched[0][1], face_emb)

    @requires_db
    def test_no_faces_skipped(self, db, tmp_path):
        from src.assets.database import AssetRecord, SourceVideoRecord
        from src.assets.ingest import AssetIngestor

        video_id = db.insert_source_video(
            SourceVideoRecord(file_path=str(tmp_path / "v.mp4"), filename="v.mp4")
        )
        asset_id = db.insert_asset(
            AssetRecord(
                file_path=str(tmp_path / "scene.mp4"),
                filename="scene.mp4",
                source_video_id=video_id,
            )
        )
        fake_detector = _FakeFaceDetector(faces_by_path={})
        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=fake_detector,
        )
        unmatched: list[tuple[uuid.UUID, np.ndarray]] = []
        ingestor._process_faces_for_scene(
            asset_id=asset_id,
            scene_path=tmp_path / "scene.mp4",
            all_characters=[],
            unmatched_acc=unmatched,
        )
        assert db.get_characters_for_asset(asset_id) == []
        assert unmatched == []


class TestBackfillFaces:
    @requires_db
    def test_backfill_links_matching_creates_unknown_skips_no_face(self, db, tmp_path):
        """End-to-end backfill: matched → linked; unmatched → new character; no-face → skipped."""
        from src.assets.database import AssetRecord, SourceVideoRecord
        from src.assets.ingest import AssetIngestor

        # Pre-existing character with known embedding
        char_emb = _unit(1)
        char_id = db.insert_character(
            CharacterRecord(name="Sarah", face_embedding=char_emb)
        )

        video_id = db.insert_source_video(
            SourceVideoRecord(file_path=str(tmp_path / "v.mp4"), filename="v.mp4")
        )
        a1 = db.insert_asset(AssetRecord(
            file_path=str(tmp_path / "a1.mp4"), filename="a1.mp4", source_video_id=video_id,
        ))
        a2 = db.insert_asset(AssetRecord(
            file_path=str(tmp_path / "a2.mp4"), filename="a2.mp4", source_video_id=video_id,
        ))
        a3 = db.insert_asset(AssetRecord(
            file_path=str(tmp_path / "a3.mp4"), filename="a3.mp4", source_video_id=video_id,
        ))
        # Make the scene files actually exist on disk so the backfill loop's
        # existence check passes.
        for fname in ("a1.mp4", "a2.mp4", "a3.mp4"):
            (tmp_path / fname).write_bytes(b"")

        match_emb = char_emb.copy()  # asset 1 matches Sarah
        unknown_emb = _unit(500)     # asset 2 is unknown
        # asset 3: no face

        fake_detector = _FakeFaceDetector(
            faces_by_path={
                tmp_path / "a1.mp4": [match_emb],
                tmp_path / "a2.mp4": [unknown_emb],
                # a3 omitted = no faces detected
            },
            match_result=lambda emb, chars: (
                (chars[0], 0.97) if chars and np.allclose(emb, char_emb) else None
            ),
        )

        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=fake_detector,
        )

        result = ingestor.backfill_faces()

        # a1 linked to existing Sarah
        a1_links = db.get_characters_for_asset(a1)
        assert len(a1_links) == 1
        assert a1_links[0][0].id == char_id
        # a2 linked to a NEW unknown character (created by clustering pass)
        a2_links = db.get_characters_for_asset(a2)
        assert len(a2_links) == 1
        new_char_id = a2_links[0][0].id
        assert new_char_id != char_id
        # a3 has no link
        assert db.get_characters_for_asset(a3) == []
        # New character has 1 sample, Sarah has 1 sample
        assert len(db.get_face_samples(char_id)) == 1
        assert len(db.get_face_samples(new_char_id)) == 1
        # Result reports counts
        assert result["assets_processed"] == 3
        assert result["assets_with_faces"] == 2
        assert result["new_characters_created"] == 1

    @requires_db
    def test_backfill_skips_assets_already_linked(self, db, tmp_path):
        """Assets already linked to a character must be skipped."""
        from src.assets.database import AssetRecord, SourceVideoRecord
        from src.assets.ingest import AssetIngestor

        char_id = db.insert_character(CharacterRecord(name="Existing"))
        video_id = db.insert_source_video(
            SourceVideoRecord(file_path=str(tmp_path / "v.mp4"), filename="v.mp4")
        )
        already_linked = db.insert_asset(AssetRecord(
            file_path=str(tmp_path / "linked.mp4"), filename="linked.mp4",
            source_video_id=video_id,
        ))
        db.link_asset_to_character(already_linked, char_id, confidence=0.9)
        (tmp_path / "linked.mp4").write_bytes(b"")

        # Detector would return a face if asked — but it shouldn't be asked.
        called_paths: list[Path] = []

        class _SpyDetector(_FakeFaceDetector):
            def detect_and_aggregate(self, scene_path: Path):
                called_paths.append(Path(scene_path))
                return [_unit(99)]

            def cluster_faces(self, embeddings):
                return [list(range(len(embeddings)))] if embeddings else []

        spy = _SpyDetector(faces_by_path={})
        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=spy,
        )

        result = ingestor.backfill_faces()
        assert called_paths == [], f"already-linked asset should not be re-processed: {called_paths}"
        assert result["assets_processed"] == 0


class TestFlushUnmatchedCharacters:
    @requires_db
    def test_creates_one_character_per_cluster(self, db, tmp_path):
        from src.assets.database import AssetRecord, SourceVideoRecord
        from src.assets.ingest import AssetIngestor

        video_id = db.insert_source_video(
            SourceVideoRecord(file_path=str(tmp_path / "v.mp4"), filename="v.mp4")
        )
        a1 = db.insert_asset(
            AssetRecord(file_path=str(tmp_path / "s1.mp4"), filename="s1.mp4",
                        source_video_id=video_id)
        )
        a2 = db.insert_asset(
            AssetRecord(file_path=str(tmp_path / "s2.mp4"), filename="s2.mp4",
                        source_video_id=video_id)
        )
        a3 = db.insert_asset(
            AssetRecord(file_path=str(tmp_path / "s3.mp4"), filename="s3.mp4",
                        source_video_id=video_id)
        )

        e1 = _unit(1)
        e2 = _unit(2)
        e3 = _unit(3)

        class _Clusterer(_FakeFaceDetector):
            def cluster_faces(self, embeddings):
                # Group first two into one cluster, third alone.
                return [[0, 1], [2]]

        fake = _Clusterer(faces_by_path={})
        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=fake,
        )
        ingestor._flush_unmatched_characters([(a1, e1), (a2, e2), (a3, e3)])

        chars = db.list_characters()
        assert len(chars) == 2
        # Assets are linked to exactly one character each
        assert len(db.get_characters_for_asset(a1)) == 1
        assert len(db.get_characters_for_asset(a2)) == 1
        assert len(db.get_characters_for_asset(a3)) == 1
        # Face samples totaling 3 across characters
        total_samples = sum(len(db.get_face_samples(c.id)) for c in chars)
        assert total_samples == 3

    @requires_db
    def test_empty_unmatched_does_nothing(self, db, tmp_path):
        from src.assets.ingest import AssetIngestor

        fake = _FakeFaceDetector(faces_by_path={})
        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=fake,
        )
        ingestor._flush_unmatched_characters([])
        assert db.list_characters() == []


class TestIngestorWithoutFaceDetector:
    @requires_db
    def test_no_face_detector_is_no_op(self, db, tmp_path):
        """When face_detector is None, face processing must not run or error."""
        from src.assets.database import AssetRecord, SourceVideoRecord
        from src.assets.ingest import AssetIngestor

        video_id = db.insert_source_video(
            SourceVideoRecord(file_path=str(tmp_path / "v.mp4"), filename="v.mp4")
        )
        asset_id = db.insert_asset(
            AssetRecord(
                file_path=str(tmp_path / "scene.mp4"),
                filename="scene.mp4",
                source_video_id=video_id,
            )
        )
        ingestor = AssetIngestor(
            db=db,
            embedding_service=None,  # type: ignore[arg-type]
            assets_dir=tmp_path,
            face_detector=None,
        )
        unmatched: list[tuple[uuid.UUID, np.ndarray]] = []
        ingestor._process_faces_for_scene(
            asset_id=asset_id,
            scene_path=tmp_path / "scene.mp4",
            all_characters=[],
            unmatched_acc=unmatched,
        )
        ingestor._flush_unmatched_characters(unmatched)
        assert db.get_characters_for_asset(asset_id) == []
        assert db.list_characters() == []
