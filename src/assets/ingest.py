"""Asset ingestor — scene detection, splitting, embedding, and database storage.

Implements Option C hybrid storage:
- Original videos copied to ASSETS_DIR/originals/ and tracked in source_videos table.
- Scene clips split to ASSETS_DIR/scenes/ and tracked in assets table with embeddings.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from typing import TYPE_CHECKING

from src.assets.database import (
    AssetDatabase,
    AssetRecord,
    CharacterFaceSampleRecord,
    CharacterRecord,
    KeyframeRecord,
    SourceVideoRecord,
)
from src.assets.embeddings import EmbeddingService

if TYPE_CHECKING:
    from src.assets.captioner import AssetCaptioner
    from src.assets.drive import DriveConnector, DriveVideoInfo
    from src.assets.face_detector import FaceDetector

logger = logging.getLogger(__name__)

# Predefined scene description tags for auto-tagging
# TODO: Standardize into a canonical tag registry (dict/enum) to prevent
# semantic duplicates (e.g. "fashion" vs "fashion_style" vs "clothing").
# See docs/superpowers/specs/2026-03-25-tag-filtering-design.md "Out of scope".
AUTO_TAG_DESCRIPTIONS = [
    "product_closeup",
    "lifestyle_outdoor",
    "lifestyle_indoor",
    "abstract_motion",
    "transition",
    "talking_head",
    "food",
    "beauty",
    "app_screen",
    "urban",
    "nature",
    "fitness",
    "fashion",
    "unboxing",
    "testimonial",
]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}


def _ffprobe_metadata(path: Path) -> dict:
    """Extract video metadata via ffprobe.

    Returns dict with: duration_seconds, resolution_w, resolution_h, fps, file_size_bytes.
    """
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr}")

    data = json.loads(result.stdout)

    # Find video stream
    video_stream = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break

    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    # Parse fps from r_frame_rate (e.g. "30/1" or "30000/1001")
    fps_str = video_stream.get("r_frame_rate", "0/1")
    num, den = fps_str.split("/")
    fps = float(num) / float(den) if float(den) > 0 else 0.0

    return {
        "duration_seconds": float(data["format"]["duration"]),
        "resolution_w": int(video_stream["width"]),
        "resolution_h": int(video_stream["height"]),
        "fps": fps,
        "file_size_bytes": int(data["format"]["size"]),
    }


def _detect_scenes(video_path: Path, threshold: float = 27.0) -> list[tuple[float, float]]:
    """Detect scene boundaries using PySceneDetect ContentDetector.

    Returns list of (start_sec, end_sec) tuples. If no cuts detected,
    returns a single scene spanning the whole video.
    """
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(str(video_path))
    try:
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=threshold))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            duration = video.duration.get_seconds()
            return [(0.0, duration)]

        return [(s[0].get_seconds(), s[1].get_seconds()) for s in scene_list]
    finally:
        if hasattr(video, 'release'):
            video.release()


def _enforce_max_duration(
    scenes: list[tuple[float, float]],
    max_duration: float,
) -> list[tuple[float, float]]:
    """Split any scene longer than max_duration into equal chunks <= max_duration."""
    if max_duration <= 0:
        return scenes
    result: list[tuple[float, float]] = []
    for start, end in scenes:
        duration = end - start
        if duration <= max_duration:
            result.append((start, end))
        else:
            num_chunks = math.ceil(duration / max_duration)
            chunk_dur = duration / num_chunks
            for i in range(num_chunks):
                chunk_start = start + i * chunk_dur
                chunk_end = start + (i + 1) * chunk_dur
                result.append((chunk_start, min(chunk_end, end)))
    return result


def _merge_short_scenes(
    scenes: list[tuple[float, float]],
    min_duration: float,
) -> list[tuple[float, float]]:
    """Merge any scene shorter than min_duration into its neighbor."""
    if min_duration <= 0 or not scenes:
        return scenes
    result: list[tuple[float, float]] = []
    for start, end in scenes:
        duration = end - start
        if duration >= min_duration or not result:
            result.append((start, end))
        else:
            # Merge into previous scene by extending its end
            prev_start, _prev_end = result[-1]
            result[-1] = (prev_start, end)
    return result


def _has_audio_stream(path: Path) -> bool:
    """Check if a video file has an audio stream via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            str(path),
        ],
        capture_output=True, text=True,
    )
    return bool(result.stdout.strip())


def _split_and_reencode(
    input_path: Path,
    output_path: Path,
    start_sec: float,
    end_sec: float,
) -> None:
    """Split a segment from input and re-encode to uniform format.

    Output: 1080x1920 (vertical), 30fps, libx264, aac.
    Videos without audio get a silent audio track injected.
    """
    duration = end_sec - start_sec
    has_audio = _has_audio_stream(input_path)

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(input_path),
    ]

    # Inject silent audio if input has none
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]

    cmd += [
        "-t", f"{duration:.3f}",
        "-vf", "scale=1080:1920:force_original_aspect_ratio=decrease,"
               "pad=1080:1920:(ow-iw)/2:(oh-ih)/2",
        "-r", "30",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]

    if not has_audio:
        cmd += ["-shortest"]

    cmd.append(str(output_path))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg re-encode failed: {result.stderr}")


@dataclass
class IngestResult:
    """Result of ingesting a single video file."""

    source_video_id: uuid.UUID
    asset_ids: list[uuid.UUID] = field(default_factory=list)
    scene_count: int = 0
    skipped: bool = False


class AssetIngestor:
    """Ingest video files: copy originals, split scenes, embed, store in database."""

    def __init__(
        self,
        db: AssetDatabase,
        embedding_service: EmbeddingService,
        assets_dir: Path | str,
        drive_connector: DriveConnector | None = None,
        face_detector: FaceDetector | None = None,
        captioner: "AssetCaptioner | None" = None,
    ) -> None:
        self.db = db
        self.embedding_service = embedding_service
        self.assets_dir = Path(assets_dir)
        self.originals_dir = self.assets_dir / "originals"
        self.scenes_dir = self.assets_dir / "scenes"
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.scenes_dir.mkdir(parents=True, exist_ok=True)
        self._desc_embeddings: dict[str, np.ndarray] | None = None
        self.drive = drive_connector
        self.face_detector = face_detector
        self.captioner = captioner

    def _get_desc_embeddings(self) -> dict[str, np.ndarray]:
        """Lazily compute and cache description embeddings for auto-tagging."""
        if self._desc_embeddings is None:
            self._desc_embeddings = {
                desc: self.embedding_service.embed_text(desc)
                for desc in AUTO_TAG_DESCRIPTIONS
            }
        return self._desc_embeddings

    # -- face detection helpers --------------------------------------------

    def _extract_keyframes_as_bgr(
        self, scene_path: Path, num_frames: int = 3,
    ) -> list[np.ndarray]:
        """Extract keyframes as BGR numpy arrays for InsightFace."""
        from src.assets.embeddings import extract_frames

        frames = extract_frames(scene_path, num_frames=num_frames)
        # PIL Image is RGB; InsightFace expects BGR (OpenCV convention).
        return [np.asarray(img)[:, :, ::-1].copy() for img in frames]

    def _process_faces_for_scene(
        self,
        asset_id: uuid.UUID,
        scene_path: Path,
        all_characters: list[CharacterRecord],
        unmatched_acc: list[tuple[uuid.UUID, np.ndarray]],
    ) -> None:
        """Detect faces in the scene, link matches to characters, accumulate unmatched.

        When ``face_detector`` is None this is a no-op. Test doubles may provide a
        ``detect_and_aggregate`` shortcut (scene_path -> [embedding]) to skip frame
        extraction; the real detector uses ``detect_faces`` + ``aggregate_keyframe_faces``.
        """
        if self.face_detector is None:
            return

        centroids = self._detect_and_aggregate(scene_path)
        if not centroids:
            return

        for centroid in centroids:
            match = self.face_detector.match_to_characters(centroid, all_characters)
            if match is not None:
                char, confidence = match
                assert char.id is not None
                self.db.link_asset_to_character(
                    asset_id, char.id, confidence=confidence,
                )
                self.db.insert_face_sample(
                    CharacterFaceSampleRecord(
                        character_id=char.id,
                        face_embedding=centroid,
                        source_asset_id=asset_id,
                    )
                )
            else:
                unmatched_acc.append((asset_id, centroid))

    def _detect_and_aggregate(self, scene_path: Path) -> list[np.ndarray]:
        """Run the face detector on scene keyframes and return per-person centroids."""
        assert self.face_detector is not None
        # Prefer a direct hook (used by test doubles); otherwise run full pipeline.
        hook = getattr(self.face_detector, "detect_and_aggregate", None)
        if callable(hook):
            return list(hook(scene_path))
        try:
            frames = self._extract_keyframes_as_bgr(scene_path, num_frames=3)
        except Exception as exc:  # ffmpeg failure — log and skip faces, don't abort ingest
            logger.warning("Keyframe extraction for faces failed on %s: %s", scene_path, exc)
            return []
        faces_per_frame = [self.face_detector.detect_faces(f) for f in frames]
        return self.face_detector.aggregate_keyframe_faces(faces_per_frame)

    def _flush_unmatched_characters(
        self, unmatched: list[tuple[uuid.UUID, np.ndarray]],
    ) -> None:
        """Cluster unmatched face embeddings into new unknown characters."""
        if self.face_detector is None or not unmatched:
            return

        embeddings = [e for _, e in unmatched]
        clusters = self.face_detector.cluster_faces(embeddings)
        for cluster_idx, indices in enumerate(clusters):
            cluster_vecs = np.stack([embeddings[i] for i in indices])
            centroid = cluster_vecs.mean(axis=0).astype(np.float32)
            centroid_unit = centroid / (np.linalg.norm(centroid) or 1.0)
            char_id = self.db.insert_character(
                CharacterRecord(name="Unknown Character", source_type="unknown")
            )
            for i in indices:
                asset_id, emb = unmatched[i]
                emb_unit = emb / (np.linalg.norm(emb) or 1.0)
                confidence = float(np.dot(emb_unit, centroid_unit))
                self.db.link_asset_to_character(
                    asset_id, char_id, confidence=confidence,
                )
                self.db.insert_face_sample(
                    CharacterFaceSampleRecord(
                        character_id=char_id,
                        face_embedding=emb,
                        source_asset_id=asset_id,
                    )
                )
            logger.info(
                "Created Unknown Character %s from %d unmatched face(s)",
                char_id, len(indices),
            )

    def _caption_and_embed(
        self,
        keyframes_pil: list,
        metadata: dict,
    ) -> "tuple[str | None, np.ndarray | None]":
        """Run captioner + embed_text on the resulting caption.

        Returns (None, None) if captioner is unset OR if the captioner
        raises OR if embed_text raises. Failures are logged, not raised,
        so ingest never aborts over a caption miss (Invariant #2).
        """
        if self.captioner is None:
            return None, None
        try:
            caption_text = self.captioner.caption_asset(keyframes_pil, metadata)
        except Exception:
            logger.exception("captioner failed for asset at metadata=%s", metadata)
            return None, None
        try:
            caption_embedding = self.embedding_service.embed_text(caption_text)
        except Exception:
            logger.exception("embed_text failed for caption %r", caption_text)
            return None, None
        return caption_text, caption_embedding

    def auto_tag(
        self,
        video_path: Path | None = None,
        frame_embeddings: list[np.ndarray] | None = None,
    ) -> list[str]:
        """Auto-tag a video by matching frames against predefined scene descriptions.

        If frame_embeddings are provided, uses them directly (no frame extraction).
        Otherwise, samples 3 frames from video_path, embeds each with SigLIP.
        Returns top-3 tags with avg similarity > 0.15.
        """
        if frame_embeddings is None:
            if video_path is None:
                raise ValueError("Either video_path or frame_embeddings must be provided")
            from src.assets.embeddings import extract_frames
            frames = extract_frames(video_path, num_frames=3)
            frame_embeddings = [self.embedding_service.embed_image(f) for f in frames]

        desc_embeddings = self._get_desc_embeddings()

        scores: dict[str, float] = {}
        for desc, desc_vec in desc_embeddings.items():
            sims = [float(np.dot(fv, desc_vec)) for fv in frame_embeddings]
            scores[desc] = sum(sims) / len(sims)

        filtered = [(desc, score) for desc, score in scores.items() if score > 0.15]
        filtered.sort(key=lambda x: x[1], reverse=True)
        return [desc for desc, _ in filtered[:3]]

    def ingest_file(
        self,
        video_path: Path,
        scene_type: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        scene_threshold: float = 27.0,
        max_scene_duration: float = 5.0,
        min_scene_duration: float = 1.0,
    ) -> IngestResult:
        """Ingest a video file: copy original, detect scenes, split, embed, store.

        Steps:
        1. Compute file hash for dedup metadata.
        2. Copy original to originals/ (skip if already there).
        3. Extract metadata via ffprobe.
        4. Insert source_video record.
        5. Detect scenes via PySceneDetect.
        6. Split into scene clips (re-encoded to uniform format).
        7. For each scene: extract metadata, embed, auto-tag, insert asset.
        8. Update source_video scene_count.
        """
        video_path = Path(video_path)
        filename = video_path.name

        # Step 1: Compute file hash for dedup (chunked to avoid loading large files)
        h = hashlib.sha256()
        with open(video_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        file_hash = h.hexdigest()[:16]

        # Check for duplicate by file hash
        existing = self.db.find_source_by_hash(file_hash)
        if existing:
            logger.info("Skipping already-ingested file: %s (hash %s)", filename, file_hash)
            return IngestResult(
                source_video_id=existing.id,
                skipped=True,
            )

        # Step 2: Copy original (skip if already in originals/)
        if video_path.resolve().parent == self.originals_dir.resolve():
            original_dest = video_path
        else:
            original_id = uuid.uuid4()
            original_dest = self.originals_dir / f"{original_id}_{filename}"
            shutil.copy2(video_path, original_dest)
            logger.info("Copied original to %s", original_dest)

        # Step 3: Extract metadata
        meta = _ffprobe_metadata(video_path)

        # Step 4: Insert source_video
        source_record = SourceVideoRecord(
            file_path=str(original_dest),
            filename=filename,
            duration_seconds=meta["duration_seconds"],
            resolution_w=meta["resolution_w"],
            resolution_h=meta["resolution_h"],
            fps=meta["fps"],
            file_size_bytes=meta["file_size_bytes"],
            scene_threshold=scene_threshold,
            metadata={"original_path": str(video_path), "file_hash": file_hash},
        )
        source_video_id = self.db.insert_source_video(source_record)
        logger.info("Inserted source_video %s for %s", source_video_id, filename)

        # Step 5: Detect scenes
        scenes = _detect_scenes(video_path, threshold=scene_threshold)
        scenes = _enforce_max_duration(scenes, max_scene_duration)
        scenes = _merge_short_scenes(scenes, min_scene_duration)
        logger.info("Detected %d scene(s) in %s", len(scenes), filename)

        # Step 6-7: Split and process each scene
        asset_ids: list[uuid.UUID] = []
        unmatched_faces: list[tuple[uuid.UUID, np.ndarray]] = []
        # Snapshot existing characters once per ingest so face matches use the
        # same pool for every scene in this source video.
        all_characters = self.db.list_characters() if self.face_detector else []
        for i, (start_sec, end_sec) in enumerate(scenes):
            scene_filename = f"{source_video_id}_scene_{i:03d}.mp4"
            scene_path = self.scenes_dir / scene_filename

            # Split and re-encode
            _split_and_reencode(video_path, scene_path, start_sec, end_sec)

            # Extract scene metadata
            scene_meta = _ffprobe_metadata(scene_path)

            # Single-pass embedding: content + style + keyframes
            embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

            # Auto-tag using pre-computed content embeddings (no extra frame extraction)
            auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings[:3])
            all_tags = list(set((tags or []) + auto_tags))

            # Dense-caption generation (opt-in via injected captioner; no-op when None).
            caption_text, caption_embedding = None, None
            if self.captioner is not None:
                from src.assets.embeddings import extract_frames
                cap_frames = extract_frames(scene_path, num_frames=3)
                caption_text, caption_embedding = self._caption_and_embed(
                    cap_frames,
                    metadata={
                        "scene_type": scene_type,
                        "tags": all_tags,
                        "duration_sec": scene_meta["duration_seconds"],
                    },
                )

            # Create asset record with aggregate embeddings
            asset_record = AssetRecord(
                file_path=str(scene_path),
                filename=scene_filename,
                source_video_id=source_video_id,
                scene_index=i,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_seconds=scene_meta["duration_seconds"],
                resolution_w=scene_meta["resolution_w"],
                resolution_h=scene_meta["resolution_h"],
                fps=scene_meta["fps"],
                file_size_bytes=scene_meta["file_size_bytes"],
                content_embedding=embeddings.content_embedding,
                style_embedding=embeddings.style_embedding,
                scene_type=scene_type,
                tags=all_tags,
                source=source,
                caption_text=caption_text,
                caption_embedding=caption_embedding,
            )
            asset_id = self.db.insert_asset(asset_record)

            # Store per-keyframe embeddings
            keyframes = [
                KeyframeRecord(
                    id=None,
                    asset_id=asset_id,
                    frame_index=fi,
                    timestamp_sec=embeddings.keyframe_timestamps[fi],
                    content_embedding=embeddings.keyframe_embeddings[fi],
                    style_embedding=embeddings.keyframe_style_embeddings[fi],
                )
                for fi in range(len(embeddings.keyframe_embeddings))
            ]
            self.db.insert_keyframes(keyframes)

            # Face detection / character linking (no-op when face_detector is None)
            self._process_faces_for_scene(
                asset_id=asset_id,
                scene_path=scene_path,
                all_characters=all_characters,
                unmatched_acc=unmatched_faces,
            )

            asset_ids.append(asset_id)
            logger.info("Inserted asset %s (scene %d/%d)", asset_id, i + 1, len(scenes))

        # Step 8: Update scene_count
        self.db.update_scene_count(source_video_id, len(scenes))

        # Cluster any faces that didn't match existing characters into new unknowns
        self._flush_unmatched_characters(unmatched_faces)

        return IngestResult(
            source_video_id=source_video_id,
            asset_ids=asset_ids,
            scene_count=len(scenes),
            skipped=False,
        )

    def ingest_from_drive(
        self,
        file_id: str,
        scene_type: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        scene_threshold: float = 27.0,
        max_scene_duration: float = 5.0,
        min_scene_duration: float = 1.0,
        force: bool = False,
    ) -> IngestResult:
        """Ingest a video from Google Drive: download to temp, process, cleanup."""
        if self.drive is None:
            raise ValueError("DriveConnector not configured — pass drive_connector to __init__")

        existing = self.db.get_source_by_drive_id(file_id)
        if existing and not force:
            logger.info("Skipping already-ingested Drive file: %s", file_id)
            return IngestResult(source_video_id=existing.id, skipped=True)
        if existing and force:
            logger.info("Force re-ingesting Drive file: %s (deleting old data)", file_id)
            self.db.delete_source_video(existing.id, cascade=True)

        drive_info = self.drive.get_file_info(file_id)
        temp_path = self.drive.download_to_temp(file_id, filename=drive_info.name)
        try:
            return self._process_drive_download(
                temp_path=temp_path, file_id=file_id, drive_info=drive_info,
                scene_type=scene_type, tags=tags, source=source,
                scene_threshold=scene_threshold,
                max_scene_duration=max_scene_duration,
                min_scene_duration=min_scene_duration,
            )
        finally:
            temp_dir = temp_path.parent
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
                logger.info("Cleaned up temp dir: %s", temp_dir)

    def _process_drive_download(
        self,
        temp_path: Path,
        file_id: str,
        drive_info: DriveVideoInfo,
        scene_type: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        scene_threshold: float = 27.0,
        max_scene_duration: float = 5.0,
        min_scene_duration: float = 1.0,
    ) -> IngestResult:
        """Process a downloaded Drive video: ffprobe, scene detect, embed, store."""
        h = hashlib.sha256()
        with open(temp_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        file_hash = h.hexdigest()[:16]

        meta = _ffprobe_metadata(temp_path)

        source_record = SourceVideoRecord(
            file_path=f"drive://{file_id}",
            filename=drive_info.name,
            duration_seconds=meta["duration_seconds"],
            resolution_w=meta["resolution_w"],
            resolution_h=meta["resolution_h"],
            fps=meta["fps"],
            file_size_bytes=meta["file_size_bytes"],
            scene_threshold=scene_threshold,
            metadata={"file_hash": file_hash},
            drive_file_id=file_id,
            drive_folder_id=drive_info.folder_id,
            drive_folder_path=drive_info.folder_path,
            drive_filename=drive_info.name,
            drive_modified_at=drive_info.modified_time,
            drive_size_bytes=drive_info.size_bytes,
        )
        source_video_id = self.db.insert_source_video(source_record)
        logger.info("Inserted source_video %s for Drive file %s", source_video_id, file_id)

        try:
            scenes = _detect_scenes(temp_path, threshold=scene_threshold)
            scenes = _enforce_max_duration(scenes, max_scene_duration)
            scenes = _merge_short_scenes(scenes, min_scene_duration)
            logger.info("Detected %d scene(s) in Drive file %s", len(scenes), drive_info.name)

            asset_ids: list[uuid.UUID] = []
            unmatched_faces: list[tuple[uuid.UUID, np.ndarray]] = []
            all_characters = self.db.list_characters() if self.face_detector else []
            for i, (start_sec, end_sec) in enumerate(scenes):
                scene_filename = f"{source_video_id}_scene_{i:03d}.mp4"
                scene_path = self.scenes_dir / scene_filename
                _split_and_reencode(temp_path, scene_path, start_sec, end_sec)
                scene_meta = _ffprobe_metadata(scene_path)

                # Single-pass embedding
                embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

                # Auto-tag using pre-computed embeddings
                auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings[:3])
                all_tags = list(set((tags or []) + auto_tags))

                # Dense-caption generation (opt-in via injected captioner; no-op when None).
                caption_text, caption_embedding = None, None
                if self.captioner is not None:
                    from src.assets.embeddings import extract_frames
                    cap_frames = extract_frames(scene_path, num_frames=3)
                    caption_text, caption_embedding = self._caption_and_embed(
                        cap_frames,
                        metadata={
                            "scene_type": scene_type,
                            "tags": all_tags,
                            "duration_sec": scene_meta["duration_seconds"],
                        },
                    )

                asset_record = AssetRecord(
                    file_path=str(scene_path), filename=scene_filename,
                    source_video_id=source_video_id, scene_index=i,
                    start_sec=start_sec, end_sec=end_sec,
                    duration_seconds=scene_meta["duration_seconds"],
                    resolution_w=scene_meta["resolution_w"], resolution_h=scene_meta["resolution_h"],
                    fps=scene_meta["fps"], file_size_bytes=scene_meta["file_size_bytes"],
                    content_embedding=embeddings.content_embedding,
                    style_embedding=embeddings.style_embedding,
                    scene_type=scene_type, tags=all_tags, source=source,
                    caption_text=caption_text,
                    caption_embedding=caption_embedding,
                )
                asset_id = self.db.insert_asset(asset_record)

                # Store keyframes
                keyframes = [
                    KeyframeRecord(
                        id=None, asset_id=asset_id, frame_index=fi,
                        timestamp_sec=embeddings.keyframe_timestamps[fi],
                        content_embedding=embeddings.keyframe_embeddings[fi],
                        style_embedding=embeddings.keyframe_style_embeddings[fi],
                    )
                    for fi in range(len(embeddings.keyframe_embeddings))
                ]
                self.db.insert_keyframes(keyframes)

                self._process_faces_for_scene(
                    asset_id=asset_id,
                    scene_path=scene_path,
                    all_characters=all_characters,
                    unmatched_acc=unmatched_faces,
                )

                asset_ids.append(asset_id)
                logger.info("Inserted asset %s (scene %d/%d)", asset_id, i + 1, len(scenes))

            self.db.update_scene_count(source_video_id, len(scenes))
            self._flush_unmatched_characters(unmatched_faces)
        except Exception:
            # Clean up the partially-ingested source and any assets
            self.db.delete_source_video(source_video_id, cascade=True)
            raise

        return IngestResult(
            source_video_id=source_video_id, asset_ids=asset_ids,
            scene_count=len(scenes), skipped=False,
        )

    def ingest_drive_folder(
        self, folder_id: str | None = None, recursive: bool = True, **kwargs,
    ) -> list[IngestResult]:
        """Ingest all new videos from a Google Drive folder."""
        if self.drive is None:
            raise ValueError("DriveConnector not configured — pass drive_connector to __init__")
        from tqdm import tqdm
        videos = self.drive.list_videos(folder_id, recursive=recursive)
        new_videos = [v for v in videos if not v.already_ingested]
        logger.info("Drive folder: %d total, %d new, %d already ingested",
                     len(videos), len(new_videos), len(videos) - len(new_videos))
        results: list[IngestResult] = []
        for video in tqdm(new_videos, desc="Ingesting from Drive"):
            try:
                result = self.ingest_from_drive(video.file_id, **kwargs)
                results.append(result)
            except Exception:
                logger.exception("Failed to ingest Drive file %s (%s)", video.file_id, video.name)
        ingested = sum(1 for r in results if not r.skipped)
        total_scenes = sum(r.scene_count for r in results)
        logger.info("Drive folder complete: %d ingested, %d scenes, %d failed",
                     ingested, total_scenes, len(new_videos) - len(results))
        return results

    def reingest_from_drive(
        self, source_video_id: uuid.UUID, scene_threshold: float = 27.0,
        max_scene_duration: float = 5.0, min_scene_duration: float = 1.0,
    ) -> IngestResult:
        """Re-ingest a Drive-sourced video with a new scene threshold."""
        if self.drive is None:
            raise ValueError("DriveConnector not configured — pass drive_connector to __init__")
        source = self.db.get_source_video(source_video_id)
        if source is None:
            raise ValueError(f"Source video {source_video_id} not found")
        if source.drive_file_id is None:
            raise ValueError(
                f"Source video {source_video_id} is local-only (no drive_file_id). "
                "Use reingest_source() instead.")
        old_scene_type = None
        old_tags: list[str] = []
        old_source_field: str | None = None
        old_assets = self.db.get_scenes_for_source(source_video_id)
        if old_assets:
            old_scene_type = old_assets[0].scene_type
            old_tags = old_assets[0].tags
            old_source_field = old_assets[0].source
        self.db.delete_source_video(source_video_id, cascade=True)
        logger.info("Deleted old source_video %s for re-ingestion from Drive", source_video_id)
        return self.ingest_from_drive(
            source.drive_file_id, scene_type=old_scene_type, tags=old_tags,
            source=old_source_field, scene_threshold=scene_threshold,
            max_scene_duration=max_scene_duration,
            min_scene_duration=min_scene_duration,
            force=False,  # Old data already deleted above; no need to force-delete again
        )

    def reingest_source(
        self,
        source_video_id: uuid.UUID,
        scene_threshold: float = 27.0,
        max_scene_duration: float = 5.0,
        min_scene_duration: float = 1.0,
    ) -> IngestResult:
        """Re-ingest a source video with a new scene detection threshold.

        Deletes all existing scene clips and asset rows, then re-runs scene
        detection and embedding on the original file in originals/.
        """
        source = self.db.get_source_video(source_video_id)
        if source is None:
            raise ValueError(f"Source video {source_video_id} not found")

        original_path = Path(source.file_path)
        if not original_path.exists():
            raise FileNotFoundError(
                f"Original file not found: {original_path}"
            )

        # Preserve metadata from the old assets before deleting
        old_scene_type = None
        old_tags: list[str] = []
        old_source_field: str | None = None

        # Get old assets to preserve scene_type/tags/source
        old_assets = self.db.get_scenes_for_source(source_video_id)
        if old_assets:
            old_scene_type = old_assets[0].scene_type
            old_tags = old_assets[0].tags
            old_source_field = old_assets[0].source

        # Delete old scene clips from disk + DB rows (cascade)
        self.db.delete_source_video(source_video_id, cascade=True)
        logger.info("Deleted old source_video %s and its scenes", source_video_id)

        # Re-ingest from the original file (already in originals/, no re-copy needed)
        return self.ingest_file(
            original_path,
            scene_type=old_scene_type,
            tags=old_tags,
            source=old_source_field,
            scene_threshold=scene_threshold,
            max_scene_duration=max_scene_duration,
            min_scene_duration=min_scene_duration,
        )

    def ingest_precut_clips(
        self,
        dir_path: Path,
        source: str | None = None,
        tags: list[str] | None = None,
        max_scene_duration: float = 5.0,
        min_scene_duration: float = 1.0,
    ) -> list[uuid.UUID]:
        """Ingest pre-cut clips — no scene detection, but clips > max_scene_duration are sub-split.

        Copies original to originals/, re-encodes to scenes/ in uniform format,
        embeds, and stores. Clips exceeding max_scene_duration are split into
        equal chunks. Faster path for pre-cut stock footage.
        """
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            raise ValueError(f"Not a directory: {dir_path}")

        clip_files = sorted(
            f for f in dir_path.iterdir()
            if f.suffix.lower() in VIDEO_EXTENSIONS
        )

        asset_ids: list[uuid.UUID] = []
        for clip_path in clip_files:
            # Dedup by file hash
            h = hashlib.sha256()
            with open(clip_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            file_hash = h.hexdigest()[:16]

            existing = self.db.find_source_by_hash(file_hash)
            if existing:
                logger.info("Skipping already-ingested clip: %s", clip_path.name)
                continue

            # Copy original
            original_id = uuid.uuid4()
            original_dest = self.originals_dir / f"{original_id}_{clip_path.name}"
            shutil.copy2(clip_path, original_dest)

            # Extract metadata
            meta = _ffprobe_metadata(clip_path)

            # Insert source_video (each clip is its own source)
            source_record = SourceVideoRecord(
                file_path=str(original_dest),
                filename=clip_path.name,
                duration_seconds=meta["duration_seconds"],
                resolution_w=meta["resolution_w"],
                resolution_h=meta["resolution_h"],
                fps=meta["fps"],
                file_size_bytes=meta["file_size_bytes"],
                scene_count=1,
                metadata={"original_path": str(clip_path), "precut": True, "file_hash": file_hash},
            )
            source_video_id = self.db.insert_source_video(source_record)

            # Sub-split if clip exceeds max_scene_duration
            scenes = [(0.0, meta["duration_seconds"])]
            if max_scene_duration > 0:
                scenes = _enforce_max_duration(scenes, max_scene_duration)
            scenes = _merge_short_scenes(scenes, min_scene_duration)

            for i, (start_sec, end_sec) in enumerate(scenes):
                scene_filename = f"{source_video_id}_scene_{i:03d}.mp4"
                scene_path = self.scenes_dir / scene_filename
                _split_and_reencode(clip_path, scene_path, start_sec, end_sec)

                scene_meta = _ffprobe_metadata(scene_path)

                # Single-pass embedding
                embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=5)

                # Auto-tag using pre-computed embeddings
                auto_tags = self.auto_tag(frame_embeddings=embeddings.keyframe_embeddings[:3])
                all_tags = list(set((tags or []) + auto_tags))

                # Dense-caption generation (opt-in via injected captioner; no-op when None).
                caption_text, caption_embedding = None, None
                if self.captioner is not None:
                    from src.assets.embeddings import extract_frames
                    cap_frames = extract_frames(scene_path, num_frames=3)
                    caption_text, caption_embedding = self._caption_and_embed(
                        cap_frames,
                        metadata={
                            "scene_type": None,
                            "tags": all_tags,
                            "duration_sec": scene_meta["duration_seconds"],
                        },
                    )

                asset_record = AssetRecord(
                    file_path=str(scene_path),
                    filename=scene_filename,
                    source_video_id=source_video_id,
                    scene_index=i,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    duration_seconds=scene_meta["duration_seconds"],
                    resolution_w=scene_meta["resolution_w"],
                    resolution_h=scene_meta["resolution_h"],
                    fps=scene_meta["fps"],
                    file_size_bytes=scene_meta["file_size_bytes"],
                    content_embedding=embeddings.content_embedding,
                    style_embedding=embeddings.style_embedding,
                    tags=all_tags,
                    source=source,
                    caption_text=caption_text,
                    caption_embedding=caption_embedding,
                )
                asset_id = self.db.insert_asset(asset_record)

                # Store keyframes
                keyframes = [
                    KeyframeRecord(
                        id=None, asset_id=asset_id, frame_index=fi,
                        timestamp_sec=embeddings.keyframe_timestamps[fi],
                        content_embedding=embeddings.keyframe_embeddings[fi],
                        style_embedding=embeddings.keyframe_style_embeddings[fi],
                    )
                    for fi in range(len(embeddings.keyframe_embeddings))
                ]
                self.db.insert_keyframes(keyframes)

                asset_ids.append(asset_id)
                logger.info("Ingested precut clip %s (scene %d/%d) -> asset %s",
                            clip_path.name, i + 1, len(scenes), asset_id)

            self.db.update_scene_count(source_video_id, len(scenes))

        return asset_ids

    def get_storage_stats(self) -> dict:
        """Return storage statistics for originals and scenes directories.

        Returns dict with: originals_count, originals_size_gb, scenes_count,
        scenes_size_gb, total_size_gb, avg_scenes_per_source.
        """
        originals_files = [f for f in self.originals_dir.iterdir() if f.is_file()]
        scenes_files = [f for f in self.scenes_dir.iterdir() if f.is_file()]

        originals_size = sum(f.stat().st_size for f in originals_files)
        scenes_size = sum(f.stat().st_size for f in scenes_files)

        originals_count = len(originals_files)
        scenes_count = len(scenes_files)

        return {
            "originals_count": originals_count,
            "originals_size_gb": originals_size / (1024**3),
            "scenes_count": scenes_count,
            "scenes_size_gb": scenes_size / (1024**3),
            "total_size_gb": (originals_size + scenes_size) / (1024**3),
            "avg_scenes_per_source": scenes_count / max(originals_count, 1),
        }

    def backfill_keyframes(
        self,
        num_frames: int = 5,
    ) -> int:
        """Backfill keyframe embeddings for assets that don't have them.

        Also updates aggregate embeddings (content_embedding, style_embedding)
        to be the L2-normalized mean of keyframes.

        Returns the number of assets backfilled.
        """
        from tqdm import tqdm

        assets_to_backfill = self.db.find_assets_without_keyframes()

        if not assets_to_backfill:
            logger.info("No assets need keyframe backfill")
            return 0

        logger.info("Backfilling keyframes for %d assets", len(assets_to_backfill))
        count = 0
        for asset_id, file_path in tqdm(assets_to_backfill, desc="Backfilling keyframes"):
            scene_path = Path(file_path)
            if not scene_path.exists():
                logger.warning("Skipping asset %s: file not found at %s", asset_id, file_path)
                continue

            try:
                embeddings = self.embedding_service.embed_asset_full(scene_path, num_frames=num_frames)

                # Insert keyframes
                keyframes = [
                    KeyframeRecord(
                        id=None, asset_id=asset_id, frame_index=fi,
                        timestamp_sec=embeddings.keyframe_timestamps[fi],
                        content_embedding=embeddings.keyframe_embeddings[fi],
                        style_embedding=embeddings.keyframe_style_embeddings[fi],
                    )
                    for fi in range(len(embeddings.keyframe_embeddings))
                ]
                self.db.insert_keyframes(keyframes)

                # Update aggregate embeddings on asset
                self.db.update_asset_embeddings(
                    asset_id, embeddings.content_embedding, embeddings.style_embedding,
                )

                count += 1
            except Exception:
                logger.exception("Failed to backfill asset %s", asset_id)

        logger.info("Backfilled %d/%d assets", count, len(assets_to_backfill))
        return count

    def _backfill_extract_frames(
        self,
        asset_id: "uuid.UUID",
        file_path: str,
        n: int = 3,
    ) -> list:
        """Extract n PIL keyframes from an asset's clip for captioning.

        Uses the existing extract_frames helper from embeddings.py so behavior
        matches ingest-time captioning. Tests override this method to avoid
        hitting ffmpeg.
        """
        from src.assets.embeddings import extract_frames
        return extract_frames(Path(file_path), num_frames=n)

    def backfill_captions(
        self,
        limit: int | None = None,
        batch_size: int = 50,
        dry_run: bool = False,
    ) -> int:
        """Backfill captions for assets where both caption fields are NULL.

        Args:
            limit: if set, only process the first N candidate assets.
            batch_size: progress-bar granularity; no transactional meaning.
            dry_run: print count + estimated cost, do not call the LLM, do not UPDATE.

        Returns:
            Number of assets successfully filled.

        Contract:
            Never overwrites an existing caption (Invariant #1). The underlying
            UPDATE is guarded by `WHERE caption_text IS NULL`.
        """
        from tqdm import tqdm

        if self.captioner is None:
            raise RuntimeError(
                "backfill_captions requires a captioner on the AssetIngestor; "
                "ensure enable_caption_retrieval + gemini_api_key are set."
            )

        candidates = self.db.find_assets_without_captions()
        if limit is not None:
            candidates = candidates[:limit]

        if not candidates:
            logger.info("No assets need caption backfill")
            return 0

        if dry_run:
            logger.info(
                "[dry-run] Would caption %d assets (est. cost ~$%.3f at $0.0002/asset)",
                len(candidates), len(candidates) * 0.0002,
            )
            return 0

        logger.info("Backfilling captions for %d assets", len(candidates))
        filled = 0
        for batch_start in range(0, len(candidates), batch_size):
            batch = candidates[batch_start:batch_start + batch_size]
            for asset_id, file_path in tqdm(batch, desc=f"Captions {batch_start}+"):
                try:
                    rec = self.db.get_by_id(asset_id)
                    if rec is None:
                        continue
                    frames = self._backfill_extract_frames(asset_id, file_path, n=3)
                    caption_text = self.captioner.caption_asset(
                        frames,
                        metadata={
                            "scene_type": rec.scene_type,
                            "tags": rec.tags or [],
                            "duration_sec": rec.duration_seconds,
                        },
                    )
                    caption_embedding = self.embedding_service.embed_text(caption_text)
                    updated = self.db.update_asset_captions(
                        asset_id, caption_text, caption_embedding,
                    )
                    if updated:
                        filled += 1
                except Exception:
                    logger.exception("Caption backfill failed for asset %s", asset_id)

            logger.info(
                "Backfill batch done; filled=%d total so far; captioner cost=$%.4f",
                filled, self.captioner.total_cost_usd,
            )

        logger.info(
            "Caption backfill complete: %d/%d filled. Total captioner cost=$%.4f",
            filled, len(candidates), self.captioner.total_cost_usd,
        )
        return filled

    def backfill_faces(self) -> dict:
        """Run face detection on all assets that have no character link yet.

        Mirrors the per-scene + end-of-batch flow used during ingest:
          1. List assets with no asset_characters row
          2. For each, run face detection — match to existing characters or buffer
          3. Cluster all unmatched embeddings into new "Unknown Character" rows

        Returns a dict with per-batch counts. No-op when face_detector is None.
        """
        if self.face_detector is None:
            logger.warning("backfill_faces called but face_detector is None — skipping")
            return {"assets_processed": 0, "assets_with_faces": 0, "new_characters_created": 0}

        from tqdm import tqdm

        candidates = self.db.find_assets_without_character_links()
        if not candidates:
            logger.info("No assets need face backfill")
            return {"assets_processed": 0, "assets_with_faces": 0, "new_characters_created": 0}

        chars_before = {c.id for c in self.db.list_characters()}
        unmatched: list[tuple[uuid.UUID, np.ndarray]] = []
        assets_with_faces = 0

        for asset_id, file_path in tqdm(candidates, desc="Backfilling faces"):
            scene_path = Path(file_path)
            if not scene_path.exists():
                logger.warning("Skipping asset %s: file not found at %s", asset_id, file_path)
                continue
            try:
                # Re-read characters each iteration so newly-added matches are visible
                all_characters = self.db.list_characters()
                pre_unmatched = len(unmatched)
                pre_links = len(self.db.get_characters_for_asset(asset_id))
                self._process_faces_for_scene(
                    asset_id=asset_id,
                    scene_path=scene_path,
                    all_characters=all_characters,
                    unmatched_acc=unmatched,
                )
                if (len(unmatched) > pre_unmatched
                        or len(self.db.get_characters_for_asset(asset_id)) > pre_links):
                    assets_with_faces += 1
            except Exception:
                logger.exception("backfill_faces: failed on asset %s", asset_id)

        # Cluster the unmatched
        self._flush_unmatched_characters(unmatched)

        chars_after = {c.id for c in self.db.list_characters()}
        new_chars = len(chars_after - chars_before)

        result = {
            "assets_processed": len(candidates),
            "assets_with_faces": assets_with_faces,
            "new_characters_created": new_chars,
        }
        logger.info(
            "Face backfill done: %d assets processed, %d had faces, %d new characters",
            result["assets_processed"], result["assets_with_faces"], result["new_characters_created"],
        )
        return result

    def ingest_directory(
        self,
        dir_path: Path,
        recursive: bool = True,
        **kwargs,
    ) -> list[IngestResult]:
        """Walk a directory and ingest all video files.

        Skips non-video files. Prints progress with tqdm.
        """
        from tqdm import tqdm

        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            raise ValueError(f"Not a directory: {dir_path}")

        # Collect video files
        video_files: list[Path] = []
        if recursive:
            for ext in VIDEO_EXTENSIONS:
                video_files.extend(dir_path.rglob(f"*{ext}"))
        else:
            for ext in VIDEO_EXTENSIONS:
                video_files.extend(dir_path.glob(f"*{ext}"))

        video_files.sort()
        logger.info("Found %d video files in %s", len(video_files), dir_path)

        results: list[IngestResult] = []
        for video_path in tqdm(video_files, desc="Ingesting"):
            try:
                result = self.ingest_file(video_path, **kwargs)
                results.append(result)
            except Exception:
                logger.exception("Failed to ingest %s", video_path)

        total_scenes = sum(r.scene_count for r in results)
        skipped = sum(1 for r in results if r.skipped)
        logger.info(
            "Ingested %d/%d files (%d scenes, %d skipped)",
            len(results) - skipped, len(video_files), total_scenes, skipped,
        )
        return results
