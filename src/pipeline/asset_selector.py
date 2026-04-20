"""AssetSelector: matches video clips to script segments via embedding similarity."""
from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import numpy as np

from src.assets.database import (
    AssetDatabase,
    AssetRecord,
    KeyframeRecord,
    keyframe_content_score,
    keyframe_content_score_with_match,
    keyframe_style_score,
)
from src.assets.embeddings import EmbeddingService
from src.pipeline.brief_processor import ScriptSegment, StyleConfig
from src.pipeline.shot_planner import Shot, ShotPlan

logger = logging.getLogger(__name__)

MIN_TAG_CANDIDATES = 10
MIN_FILL_DURATION = 0.3
MAX_FILL_CLIPS = 8
MIN_CHARACTER_CANDIDATES = 3
MIN_CHARACTER_TOP_SCORE = 0.15


class ZeroClipsError(ValueError):
    """Raised when the shot-plan path picks 0 clips for a segment."""

    def __init__(self, segment_id: str, segment_text: str) -> None:
        super().__init__(
            f"ShotPlan path picked 0 clips for segment '{segment_text[:40]}'"
        )
        self.segment_id = segment_id
        self.segment_text = segment_text


@dataclass
class TrimSpec:
    """Instruction for how to trim a picked asset clip.

    Used by the cut-rhythm fill strategy to express keyframe-anchored trims
    without re-using the legacy single-last-clip trimming path.
    """
    start_sec: float
    duration_sec: float
    anchor_keyframe_ts: float | None  # timestamp of the matched keyframe, for debug/logging


@dataclass
class _ShotClipResult:
    """One clip selected for a shot (internal to AssetSelector)."""
    asset: AssetRecord
    content_score: float
    style_score: float
    anchor_ts: float | None
    trim_spec: TrimSpec
    judge_score: float | None
    alternatives: list[AssetRecord]
    alt_content_scores: list[float]
    alt_style_scores: list[float]


@dataclass
class SegmentAssets:
    """Selected assets for one script segment."""
    segment: ScriptSegment
    assets: list[AssetRecord]
    total_duration: float
    needs_trimming: bool
    avg_content_score: float
    avg_style_score: float
    per_asset_content_scores: list[float] = field(default_factory=list)
    per_asset_style_scores: list[float] = field(default_factory=list)
    alternatives: list[list[AssetRecord]] = field(default_factory=list)
    per_alternative_content_scores: list[list[float]] = field(default_factory=list)
    per_alternative_style_scores: list[list[float]] = field(default_factory=list)
    clip_duration_overrides: list[float | None] = field(default_factory=list)
    initial_clip_durations: list[float] = field(default_factory=list)
    clip_trim_specs: list[TrimSpec] = field(default_factory=list)
    per_asset_judge_scores: list[float] = field(default_factory=list)
    shots: list[Shot] | None = None  # Phase 2a: originating Shot per clip slot (shot-plan path only)
    rewritten_segments: set[int] | None = None  # Phase 2c schema; populated by Phase 2d
    original_narration: str | None = None   # Phase 2d: text before rewrite
    needs_review: bool = False              # Phase 2d: exhausted all rewrites
    fallback_used: bool = False             # Phase 4: character filter dropped to generic


@dataclass
class SelectionResult:
    """Output of AssetSelector.select()."""
    segment_assets: list[SegmentAssets]
    style_anchor_asset_id: UUID | None
    style_coherence_score: float
    anchor_mode: str
    reference_path: Path | None = None
    query_embeddings_per_segment: list = field(default_factory=list)
    style_anchor_embedding: object | None = None


class AssetSelector:
    """Matches video clips from the asset database to script segments."""

    def __init__(
        self,
        candidates_per_query: int = 10,
        content_style_budget: float = 0.8,
        duration_weight: float = 0.1,
        variety_weight: float = 0.1,
        max_asset_duration: float = 5.0,
        target_cut_duration: float | None = None,
        top_k_per_query: int = 24,
        vision_judge=None,
        vision_judge_top_k: int = 12,
    ) -> None:
        total = content_style_budget + duration_weight + variety_weight
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.2f} "
                f"(content_style_budget={content_style_budget}, "
                f"duration_weight={duration_weight}, variety_weight={variety_weight})"
            )
        if target_cut_duration is not None and not 0.3 <= target_cut_duration <= 5.0:
            raise ValueError(
                f"target_cut_duration must be between 0.3 and 5.0, got {target_cut_duration}"
            )
        self.target_cut_duration = target_cut_duration
        self.candidates_per_query = candidates_per_query
        self.top_k_per_query = top_k_per_query
        self.content_style_budget = content_style_budget
        self.duration_weight = duration_weight
        self._vision_judge = vision_judge
        self.vision_judge_top_k = vision_judge_top_k
        self.variety_weight = variety_weight
        self.max_asset_duration = max_asset_duration
        self._judge_fallback_count: int = 0
        self._judge_fallback_lock = threading.Lock()

    def _compute_coherence(self, assets: list[AssetRecord]) -> float:
        """Compute mean pairwise style similarity across all assets."""
        style_vecs = [
            a.style_embedding for a in assets
            if a.style_embedding is not None
        ]
        if len(style_vecs) <= 1:
            return 1.0

        similarities = []
        for i in range(len(style_vecs)):
            for j in range(i + 1, len(style_vecs)):
                similarities.append(float(np.dot(style_vecs[i], style_vecs[j])))

        mean = sum(similarities) / len(similarities) if similarities else 1.0
        return max(0.0, min(1.0, mean))

    def _score_candidate(
        self,
        asset: AssetRecord,
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        style_consistency: float,
        segment_target_duration: float,
        selected_asset_ids: set[UUID],
        keyframes: list[KeyframeRecord] | None = None,
    ) -> tuple[float, float | None]:
        """Score a candidate asset with composite formula.

        Returns (composite_score, anchor_keyframe_ts). The anchor timestamp is
        the timestamp of the keyframe that produced the best content match, or
        None if there were no keyframes (fallback aggregate embedding used).
        """
        if asset.content_embedding is None:
            return 0.0, None
        if not query_embeddings:
            return 0.0, None

        content_weight = (1 - style_consistency) * self.content_style_budget
        style_weight = style_consistency * self.content_style_budget

        content_score, anchor_ts = keyframe_content_score_with_match(
            query_embeddings, keyframes, asset.content_embedding
        )
        style_score = keyframe_style_score(style_anchor, keyframes, asset.style_embedding)

        dur = asset.duration_seconds or 0.0
        if segment_target_duration > 0:
            duration_fit = max(
                0.0, 1.0 - abs(dur - segment_target_duration) / segment_target_duration
            )
        else:
            duration_fit = 0.0

        variety_score = -0.7 if asset.id in selected_asset_ids else 0.0

        composite = (
            content_weight * content_score
            + style_weight * style_score
            + self.duration_weight * duration_fit
            + self.variety_weight * variety_score
        )
        return composite, anchor_ts

    def _fetch_candidates(
        self,
        query_embeddings: list[np.ndarray],
        database: AssetDatabase,
        limit: int,
        tags: list[str] | None = None,
        segment_target_duration: float = 0.0,
        character_id: UUID | None = None,
    ) -> tuple[dict[UUID, AssetRecord], bool]:
        """Fetch candidate assets via content search, with optional tag/character filters + fallbacks.

        Returns ``(candidates, character_fallback_used)``. ``character_fallback_used``
        is True when the character filter was dropped due to insufficient candidates
        or low content match (Phase 4 — surfaces in UI as a "fallback" indicator).

        When target_cut_duration is active, the limit is scaled up proportionally
        to cuts_needed so the scored pool has enough distinct clips for fast pacing.
        """
        filters: dict = {}
        if tags:
            filters["tags"] = tags
        if self.max_asset_duration > 0:
            filters["max_duration"] = self.max_asset_duration
        filters = filters or None

        effective_limit = limit
        if self.target_cut_duration and segment_target_duration > 0:
            cuts_needed = math.ceil(segment_target_duration / self.target_cut_duration)
            effective_limit = max(limit, cuts_needed * self.candidates_per_query)

        def _query(use_character_id: UUID | None) -> dict[UUID, AssetRecord]:
            from src.config import settings
            from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion

            acc: dict[UUID, AssetRecord] = {}
            for q_emb in query_embeddings:
                visual_kwargs: dict = {
                    "embedding": q_emb,
                    "limit": effective_limit,
                    "filters": filters,
                }
                if use_character_id is not None:
                    visual_kwargs["character_id"] = use_character_id
                visual = database.search_by_content(**visual_kwargs)

                # Hybrid branch: only when enabled, and only when caption search is
                # available. Character filter NOT applied to caption search for this
                # iteration (spec §8.1 deliberate scope limit).
                caption: list = []
                if settings.enable_caption_retrieval and use_character_id is None:
                    try:
                        caption = database.search_by_caption_text(
                            embedding=q_emb, limit=effective_limit, filters=filters,
                        )
                    except Exception as e:
                        logger.warning(
                            "caption retrieval failed, falling back to visual-only: %s",
                            e,
                        )
                        caption = []

                fused = reciprocal_rank_fusion(
                    visual, caption, k=settings.caption_retrieval_k,
                )[:effective_limit]

                for asset in fused:
                    if asset.id is not None and asset.id not in acc:
                        acc[asset.id] = asset
            return acc

        candidates = _query(character_id)
        character_fallback_used = False

        # Character fallback (runs first — it's the more restrictive filter).
        if character_id is not None:
            top_score = 0.0
            if candidates and query_embeddings:
                q0 = query_embeddings[0]
                q0_norm = float(np.linalg.norm(q0))
                if q0_norm > 0:
                    for asset in candidates.values():
                        if asset.content_embedding is None:
                            continue
                        emb_norm = float(np.linalg.norm(asset.content_embedding))
                        if emb_norm <= 0:
                            continue
                        sim = float(np.dot(q0, asset.content_embedding) / (q0_norm * emb_norm))
                        if sim > top_score:
                            top_score = sim
            if len(candidates) < MIN_CHARACTER_CANDIDATES or top_score < MIN_CHARACTER_TOP_SCORE:
                logger.warning(
                    "Character filter returned %d candidates (top score %.2f) — "
                    "falling back to generic clips",
                    len(candidates), top_score,
                )
                candidates = _query(None)
                character_fallback_used = True

        # Soft fallback: if tags were used but too few candidates, retry without filter
        if tags and len(candidates) >= MIN_TAG_CANDIDATES:
            logger.info("Tag filter %s returned %d candidates", tags, len(candidates))
        elif tags and len(candidates) < MIN_TAG_CANDIDATES:
            logger.warning(
                "Tag filter %s returned only %d candidates (need %d), falling back to unfiltered search",
                tags, len(candidates), MIN_TAG_CANDIDATES,
            )
            candidates.clear()
            fallback_filters: dict | None = None
            if self.max_asset_duration > 0:
                fallback_filters = {"max_duration": self.max_asset_duration}
            # Honor hybrid retrieval on the fallback path too — same pattern as _query,
            # just with the unfiltered filter set. Without this, a sparse-tag brief
            # silently reverts to visual-only even when enable_caption_retrieval=True.
            from src.config import settings
            from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
            for q_emb in query_embeddings:
                visual = database.search_by_content(
                    embedding=q_emb, limit=effective_limit, filters=fallback_filters,
                )
                caption_fb: list = []
                if settings.enable_caption_retrieval and character_id is None:
                    try:
                        caption_fb = database.search_by_caption_text(
                            embedding=q_emb, limit=effective_limit, filters=fallback_filters,
                        )
                    except Exception as e:
                        logger.warning(
                            "caption retrieval failed during tag fallback, using visual-only: %s",
                            e,
                        )
                        caption_fb = []
                fused = reciprocal_rank_fusion(
                    visual, caption_fb, k=settings.caption_retrieval_k,
                )[:effective_limit]
                for asset in fused:
                    if asset.id is not None and asset.id not in candidates:
                        candidates[asset.id] = asset

        return candidates, character_fallback_used

    def _select_for_segment(
        self,
        segment: ScriptSegment,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        selected_asset_ids: set[UUID],
        candidates_per_query: int,
        tags: list[str] | None = None,
        character_id: UUID | None = None,
    ) -> SegmentAssets:
        """Select assets for a single segment, filling target duration."""
        if not segment.visual_search_queries:
            raise ValueError(
                f"Segment '{segment.segment_text[:50]}' has no visual_search_queries"
            )
        query_embeddings = [
            embedding_service.embed_text(q) for q in segment.visual_search_queries
        ]
        effective_cid = character_id if segment.requires_character else None
        candidates, fallback_used = self._fetch_candidates(
            query_embeddings=query_embeddings,
            database=database,
            limit=max(self.top_k_per_query, candidates_per_query * 3),
            tags=tags,
            segment_target_duration=segment.target_duration,
            character_id=effective_cid,
        )

        valid: list[AssetRecord] = []
        for asset in candidates.values():
            if asset.content_embedding is None:
                logger.warning("Skipping asset %s: missing content_embedding", asset.id)
                continue
            valid.append(asset)

        if not valid:
            raise ValueError(
                f"No assets found for segment '{segment.segment_text[:50]}'"
            )

        # Batch-fetch keyframes for candidates
        candidate_ids = [a.id for a in valid if a.id is not None]
        keyframes_map = database.get_keyframes_for_assets(candidate_ids)

        scored = [
            (self._score_candidate(
                asset=a, query_embeddings=query_embeddings, style_anchor=style_anchor,
                style_consistency=style_consistency,
                segment_target_duration=segment.target_duration,
                selected_asset_ids=selected_asset_ids,
                keyframes=keyframes_map.get(a.id),
            ), a)
            for a in valid
        ]
        # scored is list[tuple[tuple[float, float | None], AssetRecord]] — sort by composite score
        scored.sort(key=lambda x: x[0][0], reverse=True)

        return self._fill_duration(
            segment, scored, query_embeddings, style_anchor,
            keyframes_map=keyframes_map, fallback_used=fallback_used,
        )

    def _select_all_shot_plan(
        self,
        segments: list[ScriptSegment],
        shot_plan: ShotPlan,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_config: StyleConfig,
        character_id: UUID | None = None,
    ) -> SelectionResult:
        """Dispatch per-shot retrieval for all segments using a ShotPlan.

        Style anchor handling mirrors the segment-level modes:
          * reference_clip: compute anchor from external reference file up-front
          * first_clip:     pick hook segment first, derive anchor from its first asset
          * average:        not yet supported with shot plan — proceeds without anchor
          * none:           no style anchoring
        """
        anchor_mode = style_config.anchor_mode
        selected_asset_ids: set[UUID] = set()
        segment_assets_map: dict[str, SegmentAssets] = {}
        style_anchor: np.ndarray | None = None
        style_anchor_asset_id: UUID | None = None

        if anchor_mode == "reference_clip":
            if style_config.reference_path is None:
                raise ValueError("reference_clip mode requires reference_path, got None")
            if not style_config.reference_path.exists():
                raise FileNotFoundError(
                    f"Reference clip not found: {style_config.reference_path}"
                )
            style_anchor = embedding_service.compute_style_vector(style_config.reference_path)

        def _select_one(seg, style_anchor_for_seg):
            shots = shot_plan.shots_for_segment(seg.segment_id)
            if shots:
                return self._select_for_shot_plan(
                    segment=seg, shots=shots,
                    database=database, embedding_service=embedding_service,
                    style_anchor=style_anchor_for_seg,
                    style_consistency=style_config.consistency,
                    selected_asset_ids=selected_asset_ids,
                    tags=style_config.tags,
                    character_id=character_id,
                )
            return self._select_for_segment(
                segment=seg, database=database, embedding_service=embedding_service,
                style_anchor=style_anchor_for_seg, style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids,
                candidates_per_query=self.candidates_per_query,
                tags=style_config.tags,
                character_id=character_id,
            )

        if anchor_mode == "first_clip":
            hook_idx = 0
            for i, seg in enumerate(segments):
                if seg.segment_type == "hook":
                    hook_idx = i
                    break
            hook_seg = segments[hook_idx]
            hook_sa = _select_one(hook_seg, None)
            segment_assets_map[hook_seg.segment_id] = hook_sa
            for a in hook_sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)
                if style_anchor is None and a.style_embedding is not None:
                    style_anchor = a.style_embedding
                    style_anchor_asset_id = a.id
            if style_anchor is None:
                logger.warning(
                    "No style_embedding on hook assets; shot-plan path proceeds without style anchor"
                )
            for seg in segments:
                if seg.segment_id == hook_seg.segment_id:
                    continue
                sa = _select_one(seg, style_anchor)
                segment_assets_map[seg.segment_id] = sa
                for a in sa.assets:
                    if a.id:
                        selected_asset_ids.add(a.id)
        else:
            for seg in segments:
                sa = _select_one(seg, style_anchor)
                segment_assets_map[seg.segment_id] = sa
                for a in sa.assets:
                    if a.id:
                        selected_asset_ids.add(a.id)

        segment_assets_list = [segment_assets_map[seg.segment_id] for seg in segments]

        all_assets = [a for sa in segment_assets_list for a in sa.assets]

        all_query_embeddings = [
            embedding_service.embed_texts(seg.visual_search_queries)
            for seg in segments
        ]

        effective_mode = anchor_mode if anchor_mode in ("first_clip", "reference_clip") else "none"
        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=style_anchor_asset_id,
            style_coherence_score=self._compute_coherence(all_assets),
            anchor_mode=effective_mode,
            reference_path=style_config.reference_path if anchor_mode == "reference_clip" else None,
            query_embeddings_per_segment=all_query_embeddings,
            style_anchor_embedding=style_anchor,
        )

    def _prepare_shot_data(
        self,
        shots: list,  # list[Shot]
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        already_used: set[UUID],
        tags: list[str] | None = None,
        character_id: UUID | None = None,
    ) -> dict:
        """Phase A: bulk I/O for all shots upfront.

        Returns a dict with:
          embeddings_by_shot: list[list[np.ndarray]] — query embeddings per shot
          candidates_by_shot: list[list[AssetRecord]] — valid candidates per shot
          keyframes_map: dict[UUID, list[KeyframeRecord]] — single batch fetch
          scored_by_shot: list[list[tuple[tuple[float, float|None], AssetRecord]]]
          judge_results: dict[int, list[tuple[int, float]]] — shot_idx → [(scored_idx, score), ...]
        """
        from concurrent.futures import ThreadPoolExecutor

        # --- Batch embed all shot visual queries ---
        all_queries: list[str] = []
        query_offsets: list[tuple[int, int]] = []  # (start, end) per shot
        for shot in shots:
            start = len(all_queries)
            all_queries.extend(shot.visual_queries)
            query_offsets.append((start, len(all_queries)))

        all_embeddings = embedding_service.embed_texts(all_queries) if all_queries else []
        embeddings_by_shot = [all_embeddings[s:e] for s, e in query_offsets]

        # --- Fetch DB candidates per shot using pre-computed embeddings ---
        candidates_by_shot: list[list[AssetRecord]] = []
        all_candidate_ids: set[UUID] = set()
        any_fallback_used = False
        for shot_idx, shot in enumerate(shots):
            candidates, shot_fallback = self._fetch_candidates(
                query_embeddings=embeddings_by_shot[shot_idx],
                database=database,
                limit=self.top_k_per_query,
                tags=tags,
                segment_target_duration=shot.duration,
                character_id=character_id,
            )
            if shot_fallback:
                any_fallback_used = True
            valid = [a for a in candidates.values() if a.content_embedding is not None]
            candidates_by_shot.append(valid)
            for a in valid:
                if a.id is not None:
                    all_candidate_ids.add(a.id)

        # --- Single batch keyframe fetch for ALL candidate IDs ---
        keyframes_map = database.get_keyframes_for_assets(list(all_candidate_ids))

        # --- Score all candidates per shot (CPU-only, uses pre-fetched data) ---
        scored_by_shot: list[list[tuple[tuple[float, float | None], AssetRecord]]] = []
        for shot_idx, shot in enumerate(shots):
            scored = []
            for a in candidates_by_shot[shot_idx]:
                if a.id in already_used:
                    continue
                score, anchor_ts = self._score_candidate(
                    asset=a, query_embeddings=embeddings_by_shot[shot_idx],
                    style_anchor=style_anchor, style_consistency=style_consistency,
                    segment_target_duration=shot.duration,
                    selected_asset_ids=already_used,
                    keyframes=keyframes_map.get(a.id, []),
                )
                scored.append(((score, anchor_ts), a))
            scored.sort(key=lambda x: x[0][0], reverse=True)
            scored_by_shot.append(scored)

        # --- Vision judge: parallel keyframe extraction + parallel judge calls ---
        judge_results: dict[int, list[tuple[int, float]]] = {}  # shot_idx → [(scored_idx, score), ...]

        if self._vision_judge is not None:
            from src.pipeline.keyframe_cache import extract_keyframe
            from src.pipeline.vision_judge import JudgeCandidate

            # Collect keyframe extraction tasks across all shots
            kf_tasks: list[tuple[int, int, UUID, Path, float]] = []  # (shot_idx, cand_idx, asset_id, path, ts)
            shot_judge_data: dict[int, list[tuple[tuple[float, float | None], AssetRecord]]] = {}

            for shot_idx, scored in enumerate(scored_by_shot):
                if len(scored) < 2:
                    continue
                top_k = scored[: self.vision_judge_top_k]
                shot_judge_data[shot_idx] = top_k
                for cand_idx, (score_tuple, asset) in enumerate(top_k):
                    _score, anchor_ts_top = score_tuple
                    kfs = keyframes_map.get(asset.id, [])
                    if kfs and anchor_ts_top is not None:
                        ts = min(kfs, key=lambda k: abs(k.timestamp_sec - anchor_ts_top)).timestamp_sec
                    elif kfs:
                        ts = kfs[0].timestamp_sec
                    else:
                        ts = (asset.duration_seconds or 0.0) / 2.0
                    if asset.file_path:
                        kf_tasks.append((shot_idx, cand_idx, asset.id, Path(asset.file_path), ts))

            # Parallel keyframe JPEG extraction
            kf_paths: dict[tuple[int, int], Path | None] = {}
            if kf_tasks:
                def _extract(task):
                    shot_idx, cand_idx, asset_id, video_path, ts = task
                    return (shot_idx, cand_idx), extract_keyframe(
                        asset_id=asset_id, video_path=video_path, timestamp_sec=ts,
                    )
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for key, path in pool.map(_extract, kf_tasks):
                        kf_paths[key] = path

            # Build judge candidates per shot and run judge in parallel
            def _run_judge_for_shot(shot_idx: int):
                shot = shots[shot_idx]
                top_k = shot_judge_data[shot_idx]
                candidates_for_judge = []
                for cand_idx, (_score_tuple, asset) in enumerate(top_k):
                    kf_path = kf_paths.get((shot_idx, cand_idx))
                    candidates_for_judge.append(JudgeCandidate(
                        asset_id=str(asset.id),
                        keyframe_paths=[kf_path] if kf_path else [],
                    ))
                try:
                    verdicts = self._vision_judge.rank(
                        narration_excerpt=shot.narration_excerpt,
                        visual_queries=shot.visual_queries,
                        candidates=candidates_for_judge,
                    )
                except Exception as _judge_exc:
                    from google.genai.errors import ClientError as _ClientError, ServerError as _ServerError
                    if not isinstance(_judge_exc, (_ServerError, _ClientError)):
                        raise
                    from src.config import settings as _settings
                    if _settings.vision_judge_on_error == "fail":
                        raise
                    logger.warning(
                        "VisionJudge.rank failed (code=%s); falling back to scorer top-1",
                        getattr(_judge_exc, "code", "?"),
                    )
                    with self._judge_fallback_lock:
                        self._judge_fallback_count += 1
                    verdicts = []

                scored = scored_by_shot[shot_idx]
                matched: list[tuple[int, float]] = []
                for verdict in verdicts:
                    for idx, (sc, a) in enumerate(scored):
                        if str(a.id) == verdict.asset_id:
                            matched.append((idx, verdict.score / 100.0))
                            break
                return shot_idx, matched

            if shot_judge_data:
                with ThreadPoolExecutor(max_workers=5) as pool:
                    for shot_idx, result in pool.map(_run_judge_for_shot, shot_judge_data.keys()):
                        if result:
                            judge_results[shot_idx] = result

        return {
            "embeddings_by_shot": embeddings_by_shot,
            "keyframes_map": keyframes_map,
            "scored_by_shot": scored_by_shot,
            "judge_results": judge_results,
            "fallback_used": any_fallback_used,
        }

    def _select_for_shot_plan(
        self,
        segment: ScriptSegment,
        shots: list,  # list[Shot]
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        selected_asset_ids: set[UUID],
        tags: list[str] | None = None,
        character_id: UUID | None = None,
    ) -> SegmentAssets:
        """Two-phase per-shot retrieval: bulk I/O then sequential fill."""

        effective_cid = character_id if segment.requires_character else None

        # --- Phase A: bulk I/O ---
        data = self._prepare_shot_data(
            shots=shots, database=database, embedding_service=embedding_service,
            style_anchor=style_anchor, style_consistency=style_consistency,
            already_used=selected_asset_ids, tags=tags,
            character_id=effective_cid,
        )
        embeddings_by_shot = data["embeddings_by_shot"]
        keyframes_map = data["keyframes_map"]
        scored_by_shot = data["scored_by_shot"]
        judge_results = data["judge_results"]
        fallback_used = bool(data.get("fallback_used", False))

        # --- Phase B: sequential fill loop (maintains already_used dedup) ---
        picked: list[AssetRecord] = []
        trim_specs: list[TrimSpec] = []
        used: set[UUID] = set(selected_asset_ids)
        per_content: list[float] = []
        per_style: list[float] = []
        per_judge: list[float] = []
        shots_for_picked: list = []  # list[Shot]
        alternatives_per_slot: list[list[AssetRecord]] = []
        alt_content_per_slot: list[list[float]] = []
        alt_style_per_slot: list[list[float]] = []

        def _make_trim_spec(asset: AssetRecord, anchor_ts: float | None, usable: float) -> TrimSpec:
            clip_dur = asset.duration_seconds or 0.0
            anchor = anchor_ts if anchor_ts is not None else clip_dur / 2.0
            raw_start = anchor - usable / 2.0
            start = max(0.0, min(max(0.0, clip_dur - usable), raw_start))
            return TrimSpec(start_sec=start, duration_sec=usable, anchor_keyframe_ts=anchor_ts)

        for shot_idx, shot in enumerate(shots):
            scored = scored_by_shot[shot_idx]
            query_embeddings = embeddings_by_shot[shot_idx]

            # Re-filter scored against used (may have grown from prior shots' fills)
            scored = [(sc, a) for (sc, a) in scored if a.id not in used]
            if not scored:
                continue

            # Determine primary candidate index
            primary_idx = 0
            primary_judge_score: float | None = None

            if shot_idx in judge_results:
                original_scored = scored_by_shot[shot_idx]
                for judge_orig_idx, judge_score in judge_results[shot_idx]:
                    if judge_orig_idx < len(original_scored):
                        judge_asset_id = original_scored[judge_orig_idx][1].id
                        for i, (_, a) in enumerate(scored):
                            if a.id == judge_asset_id:
                                primary_idx = i
                                primary_judge_score = judge_score
                                break
                    if primary_judge_score is not None:
                        break

            # Remember primary asset before any further filtering
            primary_asset_id = scored[primary_idx][1].id

            def _build_alts(picked_ids: set[UUID], _scored=scored, _qe=query_embeddings):
                alts = [a for (_s, a) in _scored if a.id not in picked_ids][:5]
                alt_cs, alt_ss = [], []
                for alt in alts:
                    kfs = keyframes_map.get(alt.id, [])
                    alt_cs.append(keyframe_content_score(_qe, kfs, alt.content_embedding))
                    alt_ss.append(keyframe_style_score(style_anchor, kfs, alt.style_embedding))
                return alts, alt_cs, alt_ss

            # Fill loop: pick clips starting with the primary until shot is filled
            remaining = shot.duration
            shot_results: list[_ShotClipResult] = []
            picked_ids: set[UUID] = set()

            # Relocate primary_idx (may have shifted from re-filter)
            primary_idx = next(
                (i for i, (_, a) in enumerate(scored) if a.id == primary_asset_id),
                0,
            )

            ordered_indices = [primary_idx] + [i for i in range(len(scored)) if i != primary_idx]

            for idx in ordered_indices:
                if remaining < MIN_FILL_DURATION or len(shot_results) >= MAX_FILL_CLIPS:
                    break
                (score_val, anchor_ts), asset = scored[idx]
                clip_dur = asset.duration_seconds or 0.0
                usable = min(clip_dur, remaining)
                if usable < MIN_FILL_DURATION:
                    if idx != primary_idx:
                        continue
                    if not shot_results:
                        break  # primary too short, no clips yet — skip shot
                    break

                picked_ids.add(asset.id)
                is_primary = (idx == primary_idx)

                content_score = keyframe_content_score(
                    query_embeddings, keyframes_map.get(asset.id, []), asset.content_embedding
                )
                style_score = keyframe_style_score(
                    style_anchor, keyframes_map.get(asset.id, []), asset.style_embedding
                )

                trim_spec = _make_trim_spec(asset, anchor_ts, usable)

                if is_primary:
                    alts, alt_cs, alt_ss = _build_alts(picked_ids)
                    shot_results.append(_ShotClipResult(
                        asset=asset, content_score=content_score,
                        style_score=style_score, anchor_ts=anchor_ts,
                        trim_spec=trim_spec, judge_score=primary_judge_score,
                        alternatives=alts, alt_content_scores=alt_cs, alt_style_scores=alt_ss,
                    ))
                else:
                    shot_results.append(_ShotClipResult(
                        asset=asset, content_score=content_score,
                        style_score=style_score, anchor_ts=anchor_ts,
                        trim_spec=trim_spec, judge_score=None,
                        alternatives=[], alt_content_scores=[], alt_style_scores=[],
                    ))

                remaining -= usable

            # Re-query: when the candidate pool is exhausted but a gap remains,
            # extract the narration text for the unfilled portion and search
            # for fresh clips matching that text.
            if remaining >= MIN_FILL_DURATION and len(shot_results) < MAX_FILL_CLIPS:
                covered = shot.duration - remaining
                words = shot.narration_excerpt.split()
                if words:
                    # Proportional slice: which words play during the unfilled tail
                    word_start = max(0, int(len(words) * covered / shot.duration))
                    gap_text = " ".join(words[word_start:]) or shot.narration_excerpt
                else:
                    gap_text = shot.narration_excerpt

                gap_embedding = embedding_service.embed_text(gap_text)
                gap_candidates, gap_fallback = self._fetch_candidates(
                    query_embeddings=[gap_embedding],
                    database=database,
                    limit=self.top_k_per_query,
                    tags=tags,
                    segment_target_duration=remaining,
                    character_id=effective_cid,
                )
                if gap_fallback:
                    fallback_used = True
                gap_valid = [
                    a for a in gap_candidates.values()
                    if a.content_embedding is not None
                    and a.id not in used
                    and a.id not in picked_ids
                ]
                # Fetch keyframes for new candidates
                gap_ids = [a.id for a in gap_valid if a.id is not None]
                gap_kf_map = database.get_keyframes_for_assets(gap_ids) if gap_ids else {}

                gap_scored = []
                for a in gap_valid:
                    score, anchor_ts = self._score_candidate(
                        asset=a,
                        query_embeddings=[gap_embedding],
                        style_anchor=style_anchor,
                        style_consistency=style_consistency,
                        segment_target_duration=remaining,
                        selected_asset_ids=used | picked_ids,
                        keyframes=gap_kf_map.get(a.id, []),
                    )
                    gap_scored.append(((score, anchor_ts), a))
                gap_scored.sort(key=lambda x: x[0][0], reverse=True)

                for (score_val, anchor_ts), asset in gap_scored:
                    if remaining < MIN_FILL_DURATION or len(shot_results) >= MAX_FILL_CLIPS:
                        break
                    clip_dur = asset.duration_seconds or 0.0
                    usable = min(clip_dur, remaining)
                    if usable < MIN_FILL_DURATION:
                        continue
                    picked_ids.add(asset.id)
                    content_score = keyframe_content_score(
                        [gap_embedding], gap_kf_map.get(asset.id, []), asset.content_embedding
                    )
                    style_score = keyframe_style_score(
                        style_anchor, gap_kf_map.get(asset.id, []), asset.style_embedding
                    )
                    shot_results.append(_ShotClipResult(
                        asset=asset, content_score=content_score,
                        style_score=style_score, anchor_ts=anchor_ts,
                        trim_spec=_make_trim_spec(asset, anchor_ts, usable),
                        judge_score=None,
                        alternatives=[], alt_content_scores=[], alt_style_scores=[],
                    ))
                    remaining -= usable

                if remaining >= MIN_FILL_DURATION:
                    logger.warning(
                        "Shot %d has %.2fs unfilled gap after re-query (gap text: '%s')",
                        shot.index, remaining, gap_text[:60],
                    )
            elif remaining >= MIN_FILL_DURATION:
                logger.warning(
                    "Shot %d has %.2fs unfilled gap (candidates exhausted, fill limit reached)",
                    shot.index, remaining,
                )

            # Tail-filler: when the main fill loop terminates with a sub-
            # MIN_FILL_DURATION residual, the loop's threshold check silently
            # drops it. Across 8-13 shots in an aligned brief, that compounds
            # to multi-second tpad freezes at the end. Pick the next-best
            # unused candidate and use it for exactly `remaining` seconds.
            if 0 < remaining < MIN_FILL_DURATION and shot_results and len(shot_results) < MAX_FILL_CLIPS:
                for (_tail_score, tail_anchor_ts), tail_asset in scored:
                    if tail_asset.id in picked_ids or tail_asset.id in used:
                        continue
                    if (tail_asset.duration_seconds or 0.0) < remaining:
                        continue
                    kfs = keyframes_map.get(tail_asset.id, [])
                    tail_content = keyframe_content_score(
                        query_embeddings, kfs, tail_asset.content_embedding
                    )
                    tail_style = keyframe_style_score(
                        style_anchor, kfs, tail_asset.style_embedding
                    )
                    picked_ids.add(tail_asset.id)
                    shot_results.append(_ShotClipResult(
                        asset=tail_asset, content_score=tail_content,
                        style_score=tail_style, anchor_ts=tail_anchor_ts,
                        trim_spec=_make_trim_spec(tail_asset, tail_anchor_ts, remaining),
                        judge_score=None,
                        alternatives=[], alt_content_scores=[], alt_style_scores=[],
                    ))
                    remaining = 0.0
                    break
                if remaining > 0.01:
                    logger.warning(
                        "Shot %d has %.2fs unabsorbed residual (no unused candidate fits)",
                        shot.index, remaining,
                    )

            # Collect results for this shot
            for cr in shot_results:
                used.add(cr.asset.id)
                picked.append(cr.asset)
                per_content.append(cr.content_score)
                per_style.append(cr.style_score)
                if cr.judge_score is not None:
                    per_judge.append(cr.judge_score)
                shots_for_picked.append(shot)
                alternatives_per_slot.append(cr.alternatives)
                alt_content_per_slot.append(cr.alt_content_scores)
                alt_style_per_slot.append(cr.alt_style_scores)
                trim_specs.append(cr.trim_spec)

        if not picked:
            raise ZeroClipsError(
                segment_id=segment.segment_id,
                segment_text=segment.segment_text,
            )

        return SegmentAssets(
            segment=segment,
            assets=picked,
            total_duration=sum(t.duration_sec for t in trim_specs),
            needs_trimming=False,
            avg_content_score=sum(per_content) / len(per_content) if per_content else 0.0,
            avg_style_score=sum(per_style) / len(per_style) if per_style else 0.0,
            per_asset_content_scores=per_content,
            per_asset_style_scores=per_style,
            alternatives=alternatives_per_slot,
            per_alternative_content_scores=alt_content_per_slot,
            per_alternative_style_scores=alt_style_per_slot,
            clip_trim_specs=trim_specs,
            per_asset_judge_scores=per_judge,
            shots=shots_for_picked,
            fallback_used=fallback_used,
        )

    def _fill_duration(
        self,
        segment: ScriptSegment,
        scored: list[tuple[tuple[float, float | None], AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
        fallback_used: bool = False,
    ) -> SegmentAssets:
        """Dispatch to the appropriate fill strategy based on target_cut_duration."""
        if self.target_cut_duration is None:
            return self._fill_by_duration(
                segment, scored, query_embeddings, style_anchor,
                keyframes_map=keyframes_map, fallback_used=fallback_used,
            )
        return self._fill_by_cut_count(
            segment, scored, query_embeddings, style_anchor,
            keyframes_map=keyframes_map, fallback_used=fallback_used,
        )

    def _compute_per_asset_scores(
        self,
        assets: list[AssetRecord],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None,
    ) -> tuple[list[float], list[float]]:
        """Compute (content_scores, style_scores) for each asset using its keyframes."""
        content_scores: list[float] = []
        style_scores: list[float] = []
        for asset in assets:
            kfs = keyframes_map.get(asset.id) if keyframes_map else None
            content_scores.append(
                keyframe_content_score(query_embeddings, kfs, asset.content_embedding)
            )
            style_scores.append(
                keyframe_style_score(style_anchor, kfs, asset.style_embedding)
            )
        return content_scores, style_scores

    def _build_alternatives(
        self,
        picked: list[AssetRecord],
        scored: list[tuple[tuple[float, float | None], AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None,
        max_alternatives: int = 5,
    ) -> tuple[list[list[AssetRecord]], list[list[float]], list[list[float]]]:
        """Capture runner-up alternatives with per-alternative content + style scores.

        Returns (alternatives, alt_content_scores, alt_style_scores), each a
        list-per-picked-slot. The alternative pool is shared across slots.
        """
        picked_ids = {a.id for a in picked}
        unpicked = [a for _score, a in scored if a.id not in picked_ids][:max_alternatives]
        alt_content_per_slot: list[list[float]] = []
        alt_style_per_slot: list[list[float]] = []
        for _ in picked:
            cs: list[float] = []
            ss: list[float] = []
            for alt in unpicked:
                kfs = keyframes_map.get(alt.id) if keyframes_map else None
                cs.append(
                    keyframe_content_score(query_embeddings, kfs, alt.content_embedding)
                )
                ss.append(
                    keyframe_style_score(style_anchor, kfs, alt.style_embedding)
                )
            alt_content_per_slot.append(cs)
            alt_style_per_slot.append(ss)
        alternatives: list[list[AssetRecord]] = [unpicked for _ in picked]
        return alternatives, alt_content_per_slot, alt_style_per_slot

    def _fill_by_cut_count(
        self,
        segment: ScriptSegment,
        scored: list[tuple[tuple[float, float | None], AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
        fallback_used: bool = False,
    ) -> SegmentAssets:
        """Cut-rhythm fill strategy: pick N clips, each trimmed to ~target_cut_duration.

        Trim windows are centered on the keyframe that won the content match
        (anchor_ts in the score tuple), clamped to clip bounds. When no
        keyframes exist, centers on the clip midpoint.

        Falls back to _fill_by_duration when no candidate is long enough for
        a single cut — this keeps small/short libraries from crashing.
        """
        assert self.target_cut_duration is not None  # called only from dispatch
        cuts_needed = max(1, round(segment.target_duration / self.target_cut_duration))
        actual_cut_dur = segment.target_duration / cuts_needed

        picked: list[AssetRecord] = []
        trim_specs: list[TrimSpec] = []
        used: set[UUID] = set()

        for (_score, anchor_ts), asset in scored:
            if asset.id in used:
                continue
            clip_dur = asset.duration_seconds or 0.0
            if clip_dur < actual_cut_dur:
                continue  # too short for this cut length

            anchor = anchor_ts if anchor_ts is not None else clip_dur / 2.0
            # Center on anchor, clamp so [start, start+dur] fits inside [0, clip_dur]
            raw_start = anchor - actual_cut_dur / 2.0
            start = max(0.0, min(clip_dur - actual_cut_dur, raw_start))
            trim_specs.append(TrimSpec(
                start_sec=start,
                duration_sec=actual_cut_dur,
                anchor_keyframe_ts=anchor_ts,
            ))
            picked.append(asset)
            used.add(asset.id)
            if len(picked) >= cuts_needed:
                break

        if not picked:
            logger.warning(
                "No assets long enough for cut length %.2fs (segment '%s'); "
                "falling back to legacy duration fill",
                actual_cut_dur, segment.segment_text[:40],
            )
            return self._fill_by_duration(
                segment, scored, query_embeddings, style_anchor,
                keyframes_map=keyframes_map, fallback_used=fallback_used,
            )

        content_scores, style_scores = self._compute_per_asset_scores(
            picked, query_embeddings, style_anchor, keyframes_map,
        )
        alternatives, alt_content, alt_style = self._build_alternatives(
            picked, scored, query_embeddings, style_anchor, keyframes_map,
        )

        total_dur = actual_cut_dur * len(picked)
        return SegmentAssets(
            segment=segment,
            assets=picked,
            total_duration=total_dur,
            needs_trimming=False,  # trimming expressed via clip_trim_specs
            avg_content_score=sum(content_scores) / len(content_scores) if content_scores else 0.0,
            avg_style_score=sum(style_scores) / len(style_scores) if style_scores else 0.0,
            per_asset_content_scores=content_scores,
            per_asset_style_scores=style_scores,
            alternatives=alternatives,
            per_alternative_content_scores=alt_content,
            per_alternative_style_scores=alt_style,
            clip_trim_specs=trim_specs,
            fallback_used=fallback_used,
        )

    def _fill_by_duration(
        self,
        segment: ScriptSegment,
        scored: list[tuple[tuple[float, float | None], AssetRecord]],
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        keyframes_map: dict[UUID, list[KeyframeRecord]] | None = None,
        fallback_used: bool = False,
    ) -> SegmentAssets:
        """Pick top-scored assets until segment duration is filled."""
        picked: list[tuple[float, AssetRecord]] = []
        total_dur = 0.0
        used_in_segment: set[UUID] = set()
        for (score, _anchor_ts), asset in scored:
            if asset.id in used_in_segment:
                continue
            picked.append((score, asset))
            used_in_segment.add(asset.id)
            total_dur += asset.duration_seconds or 0.0
            if total_dur >= segment.target_duration:
                break

        assets = [a for _, a in picked]
        content_scores, style_scores = self._compute_per_asset_scores(
            assets, query_embeddings, style_anchor, keyframes_map,
        )
        alternatives, alt_content, alt_style = self._build_alternatives(
            assets, scored, query_embeddings, style_anchor, keyframes_map,
        )

        return SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=total_dur,
            needs_trimming=total_dur > segment.target_duration,
            avg_content_score=sum(content_scores) / len(content_scores) if content_scores else 0.0,
            avg_style_score=sum(style_scores) / len(style_scores) if style_scores else 0.0,
            per_asset_content_scores=content_scores,
            per_asset_style_scores=style_scores,
            alternatives=alternatives,
            per_alternative_content_scores=alt_content,
            per_alternative_style_scores=alt_style,
            initial_clip_durations=[a.duration_seconds or 0.0 for a in assets],
            fallback_used=fallback_used,
        )

    def select(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        candidates_per_query: int | None = None,
        target_cut_duration: float | None = None,
        shot_plan: ShotPlan | None = None,
        character_id: UUID | None = None,
    ) -> SelectionResult:
        """Select assets for all segments based on style config and anchor mode.

        ``target_cut_duration`` overrides the instance default for this single
        call. Passing None (the default) uses the instance value.

        When ``shot_plan`` is provided, the per-shot retrieval path is used
        regardless of ``anchor_mode``: one clip per shot, trimmed to the shot
        duration. Style anchoring is deferred to a future task; the shot-plan
        path currently ignores ``anchor_mode``'s style implications.
        """
        if not segments:
            raise ValueError("segments list must not be empty")

        k = candidates_per_query if candidates_per_query is not None else self.candidates_per_query

        # Temporarily swap the cut duration if overridden
        original_cut_dur = self.target_cut_duration
        if target_cut_duration is not None:
            if not 0.3 <= target_cut_duration <= 5.0:
                raise ValueError(
                    f"target_cut_duration must be between 0.3 and 5.0, got {target_cut_duration}"
                )
            self.target_cut_duration = target_cut_duration

        try:
            if shot_plan is not None:
                return self._select_all_shot_plan(
                    segments=segments, shot_plan=shot_plan,
                    database=database, embedding_service=embedding_service,
                    style_config=style_config,
                    character_id=character_id,
                )
            if style_config.anchor_mode == "reference_clip":
                return self._select_reference_clip(segments, style_config, database, embedding_service, k, character_id=character_id)
            if style_config.anchor_mode == "first_clip":
                return self._select_first_clip(segments, style_config, database, embedding_service, k, character_id=character_id)
            if style_config.anchor_mode == "average":
                return self._select_average(segments, style_config, database, embedding_service, k, character_id=character_id)
            raise ValueError(f"Unknown anchor_mode: {style_config.anchor_mode}")
        finally:
            self.target_cut_duration = original_cut_dur

    def _select_first_clip(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        k: int,
        character_id: UUID | None = None,
    ) -> SelectionResult:
        """first_clip mode: hook's top asset sets the style anchor."""
        hook_idx = 0
        for i, seg in enumerate(segments):
            if seg.segment_type == "hook":
                hook_idx = i
                break

        selected_asset_ids: set[UUID] = set()
        segment_assets_map: dict[int, SegmentAssets] = {}

        hook_sa = self._select_for_segment(
            segment=segments[hook_idx], database=database, embedding_service=embedding_service,
            style_anchor=None, style_consistency=style_config.consistency,
            selected_asset_ids=selected_asset_ids, candidates_per_query=k,
            tags=style_config.tags,
            character_id=character_id,
        )
        segment_assets_map[hook_idx] = hook_sa
        # Find first hook asset with a style embedding for the anchor
        style_anchor = None
        style_anchor_asset_id = None
        for a in hook_sa.assets:
            if a.style_embedding is not None:
                style_anchor = a.style_embedding
                style_anchor_asset_id = a.id
                break
        if style_anchor is None:
            logger.warning("No style_embedding found on hook assets, proceeding without style anchor")
        for a in hook_sa.assets:
            if a.id:
                selected_asset_ids.add(a.id)

        for i, seg in enumerate(segments):
            if i == hook_idx:
                continue
            sa = self._select_for_segment(
                segment=seg, database=database, embedding_service=embedding_service,
                style_anchor=style_anchor, style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids, candidates_per_query=k,
                tags=style_config.tags,
                character_id=character_id,
            )
            segment_assets_map[i] = sa
            for a in sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)

        segment_assets_list = [segment_assets_map[i] for i in range(len(segments))]
        all_assets = [a for sa in segment_assets_list for a in sa.assets]
        coherence = self._compute_coherence(all_assets)

        # Collect query embeddings for replacement context
        all_query_embeddings = [
            embedding_service.embed_texts(seg.visual_search_queries)
            for seg in segments
        ]

        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=style_anchor_asset_id,
            style_coherence_score=coherence,
            anchor_mode="first_clip",
            query_embeddings_per_segment=all_query_embeddings,
            style_anchor_embedding=style_anchor,
        )

    def _select_reference_clip(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        k: int,
        character_id: UUID | None = None,
    ) -> SelectionResult:
        """reference_clip mode: style anchor from external reference file."""
        if style_config.reference_path is None:
            raise ValueError("reference_clip mode requires reference_path, got None")
        if not style_config.reference_path.exists():
            raise FileNotFoundError(f"Reference clip not found: {style_config.reference_path}")

        style_anchor = embedding_service.compute_style_vector(style_config.reference_path)

        selected_asset_ids: set[UUID] = set()
        segment_assets_list: list[SegmentAssets] = []
        for seg in segments:
            sa = self._select_for_segment(
                segment=seg, database=database, embedding_service=embedding_service,
                style_anchor=style_anchor, style_consistency=style_config.consistency,
                selected_asset_ids=selected_asset_ids, candidates_per_query=k,
                tags=style_config.tags,
                character_id=character_id,
            )
            segment_assets_list.append(sa)
            for a in sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)

        all_assets = [a for sa in segment_assets_list for a in sa.assets]

        # Collect query embeddings for replacement context
        all_query_embeddings = [
            embedding_service.embed_texts(seg.visual_search_queries)
            for seg in segments
        ]

        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=None,
            style_coherence_score=self._compute_coherence(all_assets),
            anchor_mode="reference_clip",
            reference_path=style_config.reference_path,
            query_embeddings_per_segment=all_query_embeddings,
            style_anchor_embedding=style_anchor,
        )

    def preview(self, result: SelectionResult) -> str:
        """Human-readable summary of selection results."""
        lines = ["=== Asset Selection Preview ===", ""]

        all_asset_ids: list[UUID] = []
        for i, sa in enumerate(result.segment_assets, 1):
            seg = sa.segment
            status = f"target: {seg.target_duration:.1f}s, filled: {sa.total_duration:.1f}s"
            if sa.needs_trimming:
                status += " (needs trimming)"
            lines.append(f"Segment {i} [{seg.segment_type}] — {status}")
            for j, asset in enumerate(sa.assets, 1):
                dur = asset.duration_seconds or 0.0
                # Use per-asset scores if available, otherwise fall back to segment averages
                idx = j - 1
                if sa.per_asset_content_scores and idx < len(sa.per_asset_content_scores):
                    cs = sa.per_asset_content_scores[idx]
                    ss = sa.per_asset_style_scores[idx] if sa.per_asset_style_scores and idx < len(sa.per_asset_style_scores) else 0.0
                else:
                    cs = sa.avg_content_score
                    ss = sa.avg_style_score
                lines.append(
                    f"  {j}. {asset.filename} ({dur:.1f}s) "
                    f"content={cs:.2f} style={ss:.2f}"
                )
                if asset.id:
                    all_asset_ids.append(asset.id)
            lines.append("")

        # Style anchor — differentiate by mode
        if result.anchor_mode == "first_clip":
            anchor_name = None
            for sa in result.segment_assets:
                for a in sa.assets:
                    if a.id == result.style_anchor_asset_id:
                        anchor_name = a.filename
                        break
                if anchor_name:
                    break
            lines.append(f"Style anchor: {anchor_name or str(result.style_anchor_asset_id)} (first_clip mode)")
        elif result.anchor_mode == "reference_clip":
            lines.append(f"Style anchor: {result.reference_path} (reference_clip mode)")
        elif result.anchor_mode == "average":
            n = sum(len(sa.assets) for sa in result.segment_assets)
            lines.append(f"Style anchor: computed mean of {n} assets (average mode)")

        # Coherence
        score = result.style_coherence_score
        if score >= 0.8:
            label = "excellent"
        elif score >= 0.7:
            label = "good"
        elif score >= 0.5:
            label = "mixed"
        else:
            label = "inconsistent"
        lines.append(f"Style coherence: {score:.2f} — {label}")

        # Reuse
        unique_ids = set(all_asset_ids)
        total = len(all_asset_ids)
        reused = total - len(unique_ids)
        reuse_note = f" ({reused} reused across segments)" if reused > 0 else ""
        lines.append(f"Total assets: {total}{reuse_note}")

        return "\n".join(lines)

    def _select_average(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        k: int,
        character_id: UUID | None = None,
    ) -> SelectionResult:
        """average mode: content-only first pass, compute mean style, re-rank cached candidates."""
        # First pass: fetch candidates and pick top content-only match per segment
        per_segment_candidates: list[tuple[ScriptSegment, list[np.ndarray], list[AssetRecord]]] = []
        first_pass_picks: list[AssetRecord] = []

        for seg in segments:
            query_embeddings = [
                embedding_service.embed_text(q) for q in seg.visual_search_queries
            ]
            effective_cid = character_id if seg.requires_character else None
            candidates, _avg_fb = self._fetch_candidates(
                query_embeddings=query_embeddings,
                database=database,
                limit=k * 5,
                tags=style_config.tags,
                segment_target_duration=seg.target_duration,
                character_id=effective_cid,
            )
            valid = [a for a in candidates.values() if a.content_embedding is not None]
            if not valid:
                raise ValueError(f"No assets found for segment '{seg.segment_text[:50]}'")

            per_segment_candidates.append((seg, query_embeddings, valid))

            # Content-only scoring: style_consistency=0 so content gets full budget
            scored = [(self._score_candidate(a, query_embeddings, None, 0.0,
                                            seg.target_duration, set()), a) for a in valid]
            scored.sort(key=lambda x: x[0][0], reverse=True)
            first_pass_picks.append(scored[0][1])

        # Compute mean style anchor from first-pass top picks
        style_vecs = [a.style_embedding for a in first_pass_picks if a.style_embedding is not None]
        if style_vecs:
            mean_style = np.mean(style_vecs, axis=0).astype(np.float32)
            norm = np.linalg.norm(mean_style)
            if norm > 0:
                mean_style = mean_style / norm
        else:
            mean_style = None

        # Batch-fetch all keyframes for all candidates across segments
        all_candidate_ids: set[UUID] = set()
        for _, _, valid in per_segment_candidates:
            for a in valid:
                if a.id is not None:
                    all_candidate_ids.add(a.id)
        keyframes_map = database.get_keyframes_for_assets(list(all_candidate_ids))

        # Second pass: re-rank cached candidates with style anchor
        selected_asset_ids: set[UUID] = set()
        segment_assets_list: list[SegmentAssets] = []
        for seg, query_embeddings, valid in per_segment_candidates:
            scored = [(self._score_candidate(a, query_embeddings, mean_style,
                                            style_config.consistency, seg.target_duration,
                                            selected_asset_ids,
                                            keyframes=keyframes_map.get(a.id)), a) for a in valid]
            scored.sort(key=lambda x: x[0][0], reverse=True)

            sa = self._fill_duration(seg, scored, query_embeddings, mean_style, keyframes_map=keyframes_map)
            segment_assets_list.append(sa)
            for a in sa.assets:
                if a.id:
                    selected_asset_ids.add(a.id)

        all_assets = [a for sa in segment_assets_list for a in sa.assets]
        return SelectionResult(
            segment_assets=segment_assets_list,
            style_anchor_asset_id=None,
            style_coherence_score=self._compute_coherence(all_assets),
            anchor_mode="average",
            query_embeddings_per_segment=[qe for _, qe, _ in per_segment_candidates],
            style_anchor_embedding=mean_style,
        )
