"""Thin orchestration layer for the Streamlit UI.

Wraps pipeline components so Streamlit pages never import pipeline internals
directly. Replicates Stage2Pipeline._prepare_clips and _build_render_brief
logic for the UI render flow.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import datetime

import numpy as np
from pathlib import Path
from uuid import UUID

from src.assets.database import AssetDatabase, AssetRecord, GeneratedVideoRecord, SourceVideoRecord
from src.assets.embeddings import EmbeddingService
from src.assets.ingest import AssetIngestor
from src.captions.ass_generator import CAPTION_PRESETS, CaptionStyle
from src.config import settings
from src.ffmpeg.transitions import TransitionEffect, TransitionType, get_available_transitions
from src.pipeline.asset_selector import (
    AssetSelector,
    SegmentAssets,
    SelectionResult,
    TrimSpec,
    ZeroClipsError,
)
from src.pipeline.shot_planner import ShotPlan, ShotPlanner
from src.pipeline.transition_utils import (
    build_transitions_list,
    calculate_transition_overlap,
    suppress_intra_shot_transitions,
)
from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
)
from src.pipeline.intermediates import delete_intermediate, cleanup_stale_intermediates
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline
from src.voiceover.elevenlabs_tts import VoiceoverResult, WordTimestamp
from src.voiceover.segment_mapper import map_words_to_segments

logger = logging.getLogger(__name__)

# Phase 2d: max times we'll attempt to rewrite a failing segment's narration
# before falling back to the non-shot-plan path.
MAX_REWRITE_ATTEMPTS = 2


def recompute_segment_budgets(
    segments: list[ScriptSegment],
    vo_durations: list[float],
) -> list[dict]:
    """Set each segment's target_duration to its actual VO duration.

    Returns a list of warning dicts for segments where VO > original target
    (informational, not blocking).
    """
    if len(segments) != len(vo_durations):
        raise ValueError(
            f"Segment/VO length mismatch: {len(segments)} segments vs {len(vo_durations)} VO durations"
        )
    warnings: list[dict] = []
    for seg, vo_dur in zip(segments, vo_durations):
        old = seg.target_duration
        seg.target_duration = vo_dur
        logger.debug(
            "Segment '%s': target %.1fs -> VO %.1fs",
            seg.segment_type, old, vo_dur,
        )
        if vo_dur > old * 1.1:
            warnings.append({
                "segment_type": seg.segment_type,
                "original": old,
                "actual_vo": vo_dur,
                "overshoot": vo_dur - old,
            })
    return warnings


def _replace_segment_text(processed: ProcessedBrief, segment_id: str, new_text: str) -> ProcessedBrief:
    """Return a new ProcessedBrief with one segment's text replaced.

    Pure function — does not mutate the input. ProcessedBrief and ScriptSegment
    are dataclasses, so we use dataclasses.replace to clone.
    """
    new_segments = []
    for seg in processed.segments:
        if seg.segment_id == segment_id:
            new_segments.append(dataclasses.replace(seg, segment_text=new_text))
        else:
            new_segments.append(seg)
    new_full_script = " ".join(s.segment_text for s in new_segments)
    return dataclasses.replace(processed, segments=new_segments, full_script=new_full_script)


def _find_segment_assets(selection: SelectionResult, segment_id: str) -> SegmentAssets:
    """Locate the SegmentAssets entry for the given segment_id."""
    for sa in selection.segment_assets:
        seg = getattr(sa, "segment", None)
        if seg is not None and getattr(seg, "segment_id", None) == segment_id:
            return sa
    raise KeyError(f"SegmentAssets for segment_id={segment_id} not found")


def _annotate_rewrites(
    selection: SelectionResult,
    updated_processed: ProcessedBrief,
    original_processed: ProcessedBrief,
) -> None:
    """Set ``original_narration`` on SegmentAssets whose segment text was rewritten."""
    original_by_id = {s.segment_id: s.segment_text for s in original_processed.segments}
    updated_by_id = {s.segment_id: s.segment_text for s in updated_processed.segments}
    for seg_id, new_text in updated_by_id.items():
        orig_text = original_by_id.get(seg_id)
        if orig_text is not None and orig_text != new_text:
            try:
                sa = _find_segment_assets(selection, seg_id)
                sa.original_narration = orig_text
            except KeyError:
                pass


def _apply_flagged_review(selection, flagged_segment_ids: set[str]) -> None:
    """Set needs_review=True on segment_assets whose segment_id is flagged.

    Called from run_aligned_selection after the post-TTS selection is built.
    """
    if not flagged_segment_ids:
        return
    for sa in selection.segment_assets:
        seg_id = getattr(getattr(sa, "segment", None), "segment_id", None)
        if seg_id in flagged_segment_ids:
            sa.needs_review = True


def _build_script_aware_rewriter():
    """Construct a ScriptAwareRewriter with the project's Gemini provider.

    Extracted as a helper so integration tests can patch it.
    """
    from src.pipeline.llm_provider import GeminiProvider
    from src.pipeline.script_aware_rewrite import ScriptAwareRewriter
    provider = GeminiProvider(model=settings.llm_model or None)
    return ScriptAwareRewriter(
        llm_provider=provider,
        prompt_path="prompts/script_aware_rewrite.md",
    )


# Re-export pipeline types for UI pages (so pages never import pipeline internals)
__all__ = [
    "PipelineRunner",
    "VOICE_OPTIONS",
    "TTS_MODEL_OPTIONS",
    "VOICE_STYLE_OPTIONS",
    "get_voice_meta",
    "CreativeBrief",
    "ScriptSegment",
    "StyleConfig",
    "ProcessedBrief",
    "SelectionResult",
    "RenderResult",
    "GeneratedVideoRecord",
]

def _load_voices() -> list[dict]:
    """Load voice metadata from the static JSON cache."""
    path = Path(__file__).parent / "static" / "voices.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Voice cache not found at {path}. "
            "Run: python scripts/fetch_voices.py"
        )
    with open(path) as f:
        return json.load(f)


_VOICES: list[dict] = _load_voices()

_GENDER_TAG = {"female": "W", "male": "M", "neutral": "N"}


def _display_name(voice: dict) -> str:
    """Build display name with gender tag: 'Alice - Clear, Engaging Educator · W'."""
    gender = voice.get("labels", {}).get("gender", "")
    tag = _GENDER_TAG.get(gender, "")
    return f"{voice['name']} · {tag}" if tag else voice["name"]


VOICE_OPTIONS: dict[str, str] = {_display_name(v): v["voice_id"] for v in _VOICES}


def get_voice_meta(name: str) -> dict | None:
    """Look up full metadata for a voice by display name (with or without gender tag)."""
    match = next((v for v in _VOICES if _display_name(v) == name), None)
    if match is None:
        # Fallback: match by base name (without gender tag) for backward compat
        match = next((v for v in _VOICES if v["name"] == name), None)
    return dict(match) if match else None

TTS_MODEL_OPTIONS: dict[str, str] = {
    "Eleven V3 (latest)": "eleven_v3",
    "Multilingual V2": "eleven_multilingual_v2",
}

VOICE_STYLE_OPTIONS: dict[str, str] = {
    "Auto (LLM decides)": "auto",
    "Energetic & Upbeat": "energetic",
    "Calm & Trustworthy": "calm",
    "Urgent & Direct": "urgent",
    "Playful & Fun": "playful",
    "Cinematic & Dramatic": "cinematic",
    "Warm & Friendly": "warm",
    "Mysterious & Intriguing": "mysterious",
    "Professional & Polished": "professional",
    "Raw & Authentic": "raw",
}


class PipelineRunner:
    """Thin orchestration layer for the Streamlit UI.

    All heavy dependencies are created once in __init__ and shared across
    method calls.  Streamlit pages should interact with the pipeline
    exclusively through this class.
    """

    def __init__(self, tier: "PipelineTier | None" = None) -> None:
        from src.config import PipelineTier as _Tier
        effective_tier = tier if tier is not None else settings.pipeline_tier
        _enable_vision_judge = effective_tier == _Tier.ALIGNED

        logger.info("PipelineRunner starting with tier=%s", effective_tier.value)
        self.tier = effective_tier

        self.database = AssetDatabase(settings.database_url)
        self.embedding_service = EmbeddingService()
        self.brief_processor = BriefProcessor()
        if _enable_vision_judge:
            from google import genai
            from google.genai.types import HttpOptions
            from src.pipeline.vision_judge import VisionJudge
            genai_client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=HttpOptions(timeout=60_000),
            )
            vision_judge = VisionJudge(genai_client=genai_client)
        else:
            vision_judge = None
        self._vision_judge = vision_judge  # Phase 2c: stored for single-clip re-score
        self.asset_selector = AssetSelector(
            top_k_per_query=settings.retrieval_top_k,
            vision_judge=vision_judge,
            vision_judge_top_k=settings.vision_judge_top_k,
        )
        self.stage1 = Stage1Pipeline()
        face_detector = None
        if settings.face_detection_enabled:
            try:
                from src.assets.face_detector import FaceDetector, InsightFaceBackend
                face_detector = FaceDetector(backend=InsightFaceBackend())
            except Exception:
                logger.exception(
                    "FaceDetector init failed — continuing without face detection"
                )
        captioner = None
        if settings.enable_caption_retrieval and settings.gemini_api_key:
            try:
                from src.assets.captioner import AssetCaptioner
                from google import genai
                client = genai.Client(api_key=settings.gemini_api_key)
                captioner = AssetCaptioner(
                    genai_client=client,
                    prompt_path="prompts/asset_captioner.md",
                    model=settings.asset_captioner_model,
                )
            except Exception:
                logger.exception(
                    "AssetCaptioner init failed — continuing without caption generation"
                )
        self.ingestor = AssetIngestor(
            db=self.database,
            embedding_service=self.embedding_service,
            assets_dir=settings.assets_dir,
            face_detector=face_detector,
            captioner=captioner,
        )
        # Phase 2d: cumulative cost from narration-rewrite LLM calls across a run
        self.total_rewrite_cost_usd: float = 0.0
        # Cumulative cost from ShotPlanner LLM calls across a run
        self.total_shot_planner_cost_usd: float = 0.0

    def close(self) -> None:
        """Release resources (database connections, etc.)."""
        try:
            self.database.close()
        except Exception:
            logger.debug("Error closing database", exc_info=True)

    # ------------------------------------------------------------------
    # Generate Ad steps
    # ------------------------------------------------------------------

    def process_brief(self, brief: CreativeBrief) -> ProcessedBrief:
        """Parse and validate a creative brief."""
        return self.brief_processor.process(brief)

    def run_script_aware_rewrite(
        self,
        processed: ProcessedBrief,
        brief: CreativeBrief,
    ):
        """Pre-TTS coverage check + bounded rewrite loop.

        Returns a ScriptAwareRewriteResult. Mutates processed.segments in place
        for rewritten segments. Caller propagates
        ``result.flagged_segment_ids`` to the final SegmentAssets via
        run_aligned_selection(..., flagged_segment_ids=...).

        No-op when brief.script_aware_rewrite is False AND
        settings.enable_script_aware_rewrite is False.
        """
        from src.pipeline.script_aware_rewrite import (
            ScriptAwareRewriteResult,
            run_script_aware_loop,
        )
        flag_on = bool(getattr(brief, "script_aware_rewrite", False)) \
                  or settings.enable_script_aware_rewrite
        if not flag_on:
            return ScriptAwareRewriteResult(
                decisions=[], total_rewrites=0, total_cost_usd=0.0,
            )

        character_id = brief.character_id if brief.character_consistency else None
        try:
            pre_sel = self.asset_selector.select(
                processed.segments, processed.style_config,
                self.database, self.embedding_service,
                character_id=character_id,
            )
        except Exception:
            logger.warning(
                "script-aware pre-TTS retrieval failed; skipping rewrite loop",
                exc_info=True,
            )
            return ScriptAwareRewriteResult(
                decisions=[], total_rewrites=0, total_cost_usd=0.0,
            )

        rewriter = _build_script_aware_rewriter()

        judge = None
        if settings.enable_script_aware_judge:
            from src.pipeline.llm_provider import GeminiProvider
            from src.pipeline.script_aware_rewrite import CoverageJudge
            judge_provider = GeminiProvider(model=settings.script_aware_judge_model)
            judge = CoverageJudge(
                llm_provider=judge_provider,
                prompt_path="prompts/script_aware_judge.md",
            )

        rescore_kwargs = dict(
            database=self.database,
            embedding_service=self.embedding_service,
            style_anchor=getattr(pre_sel, "style_anchor_embedding", None),
            style_consistency=processed.style_config.consistency,
            selected_asset_ids=set(),
            candidates_per_query=self.asset_selector.candidates_per_query,
            tags=processed.style_config.tags,
            character_id=character_id,
        )

        result = run_script_aware_loop(
            processed=processed,
            pre_tts_selection=pre_sel,
            rewriter=rewriter,
            selector=self.asset_selector,
            threshold=settings.script_aware_content_threshold,
            max_rewrites=settings.script_aware_max_rewrites,
            rewrite_enabled=True,
            rescore_kwargs=rescore_kwargs,
            judge=judge,
            judge_band=settings.script_aware_judge_band,
            max_judge_calls=settings.script_aware_max_judge_calls,
        )
        logger.info(
            "script-aware rewrite: total_rewrites=%d, cost_usd=%.4f, flagged=%s",
            result.total_rewrites, result.total_cost_usd, result.flagged_segment_ids,
        )
        return result

    def plan_shots(
        self,
        processed: ProcessedBrief,
        voiceover_result: VoiceoverResult,
    ) -> ShotPlan:
        """Decompose each script segment into per-shot units aligned to word timestamps.

        Runs between generate_voiceover and select_assets when
        ``self.tier == PipelineTier.ALIGNED`` (feature-flagged OFF by default).
        """
        from src.pipeline.llm_provider import GeminiProvider
        seg_vos = map_words_to_segments(
            voiceover_result.word_timestamps,
            [s.segment_text for s in processed.segments],
            voiceover_result.duration_seconds,
        )
        planner = ShotPlanner(
            llm_provider=GeminiProvider(model=settings.llm_model or None),
            prompt_path="prompts/shot_planner.md",
        )
        pairs = [
            (seg, sv.word_timestamps, sv.duration_seconds)
            for seg, sv in zip(processed.segments, seg_vos)
        ]
        result = planner.plan_brief_parallel(pairs, target_cut_seconds=settings.shot_planner_target_seconds)
        self.total_shot_planner_cost_usd += planner.total_cost_usd
        return result

    def select_assets(
        self,
        segments: list[ScriptSegment],
        style_config: StyleConfig,
        shot_plan: ShotPlan | None = None,
        character_id: UUID | None = None,
    ) -> SelectionResult:
        """Select matching assets for each script segment."""
        return self.asset_selector.select(
            segments, style_config, self.database, self.embedding_service,
            shot_plan=shot_plan,
            character_id=character_id,
        )

    # ------------------------------------------------------------------
    # Phase 2d: narration rewrite recovery loop
    # ------------------------------------------------------------------

    def _rewrite_segment(
        self,
        segment_id: str,
        processed: ProcessedBrief,
        brief: CreativeBrief,
    ) -> str | None:
        """Rewrite one failing body segment's narration via NarrationRewriter.

        Returns the new text, or ``None`` if the segment is non-body, not found,
        or the LLM rewrite failed/was rejected.
        """
        seg = next((s for s in processed.segments if s.segment_id == segment_id), None)
        if seg is None:
            return None
        seg_type = getattr(seg, "segment_type", None)
        seg_type_str = seg_type.value if hasattr(seg_type, "value") else str(seg_type)
        if seg_type_str != "body":
            logger.info("Skipping rewrite for non-body segment %s (type=%s)",
                        segment_id, seg_type_str)
            return None

        # Ask the DB what it actually has for this segment's queries so the
        # rewriter can pivot toward realistic visual content.
        try:
            query_embeddings = [
                self.embedding_service.embed_text(q)
                for q in getattr(seg, "visual_search_queries", []) or []
            ]
            candidates_map = self.asset_selector._fetch_candidates(
                query_embeddings=query_embeddings,
                database=self.database,
                limit=self.asset_selector.top_k_per_query,
                segment_target_duration=getattr(seg, "target_duration", 0.0),
            )
            candidates = list(candidates_map.values())
        except Exception:
            logger.warning("Failed to fetch rewrite candidates for %s", segment_id,
                           exc_info=True)
            candidates = []

        available = [
            {
                "caption": getattr(c, "caption", None) or getattr(c, "filename", str(c)),
                "content_score": float(getattr(c, "content_score", 0.0) or 0.0),
            }
            for c in candidates[:8]
        ]

        from src.pipeline.llm_provider import GeminiProvider
        from src.pipeline.narration_rewriter import NarrationRewriter

        llm_provider = GeminiProvider(model=settings.llm_model or None)
        rewriter = NarrationRewriter(llm_provider)
        result = rewriter.rewrite(
            original_text=seg.segment_text,
            failed_visual_queries=list(getattr(seg, "visual_search_queries", []) or []),
            available_clips=available,
            brief_goal=(
                f"{getattr(brief, 'hook_text', '') or ''} "
                f"{getattr(brief, 'creative_direction', '') or ''}"
            ).strip(),
            target_duration=float(getattr(seg, "target_duration", 3.0) or 3.0),
        )
        if result is None:
            return None

        if not hasattr(self, "total_rewrite_cost_usd"):
            self.total_rewrite_cost_usd = 0.0
        self.total_rewrite_cost_usd += rewriter.total_cost_usd
        return result.rewritten_text

    def _regenerate_voiceover(
        self,
        processed: ProcessedBrief,
        brief: CreativeBrief,
    ) -> VoiceoverResult:
        """Regenerate the full voiceover after a narration rewrite.

        Full regeneration is ~30s and wasteful for a single segment — TODO
        (Phase 2e): per-segment splice so we only re-TTS the one changed line.
        """
        full_text = " ".join(s.segment_text for s in processed.segments)
        voice_id = getattr(brief, "voice_id", None) or "default"
        voice_settings = getattr(brief, "voice_settings", None)
        model_id = getattr(brief, "tts_model", None)
        return self.stage1.voiceover.regenerate_full_script(
            full_script_text=full_text,
            voice_id=voice_id,
            voice_settings=voice_settings,
            model_id=model_id,
        )

    def _attempt_aligned_selection(
        self,
        processed: ProcessedBrief,
        voiceover_result: VoiceoverResult,
        brief: CreativeBrief,
        progress_callback: Callable[[str, str | None], None] | None = None,
    ) -> tuple[SelectionResult, VoiceoverResult, ProcessedBrief, object]:
        """Run aligned-tier selection with ZeroClipsError → rewrite recovery.

        Returns ``(selection, voiceover_result, processed, shot_plan)`` where
        voiceover_result and processed may be updated if any segment was rewritten,
        and shot_plan is the final one used in the successful selection call.
        """
        def _progress(stage: str, detail: str | None = None) -> None:
            if progress_callback is not None:
                progress_callback(stage, detail)

        total_rewrites = 0
        current_processed = processed
        current_vo = voiceover_result
        selection: SelectionResult | None = None
        shot_plan = None

        character_id = brief.character_id if brief.character_consistency else None
        while True:
            _progress("Planning shots", None)
            shot_plan = self.plan_shots(current_processed, current_vo)
            _progress("Selecting assets", None)
            try:
                selection = self.select_assets(
                    current_processed.segments,
                    current_processed.style_config,
                    shot_plan=shot_plan,
                    character_id=character_id,
                )
            except ZeroClipsError as e:
                logger.warning("ZeroClipsError on segment %s: %s", e.segment_id, e)
                if total_rewrites >= MAX_REWRITE_ATTEMPTS:
                    logger.warning(
                        "Max rewrites (%d) reached; falling back to non-shot-plan path",
                        MAX_REWRITE_ATTEMPTS,
                    )
                    selection = self.select_assets(
                        current_processed.segments,
                        current_processed.style_config,
                        shot_plan=None,
                        character_id=character_id,
                    )
                    shot_plan = None
                    try:
                        _find_segment_assets(selection, e.segment_id).needs_review = True
                    except KeyError:
                        pass
                    break

                _progress("Rewriting segment", f"Segment {e.segment_id}")
                new_text = self._rewrite_segment(e.segment_id, current_processed, brief)
                if new_text is None:
                    logger.warning(
                        "Rewriter returned None for %s; falling back to non-shot-plan path",
                        e.segment_id,
                    )
                    selection = self.select_assets(
                        current_processed.segments,
                        current_processed.style_config,
                        shot_plan=None,
                        character_id=character_id,
                    )
                    shot_plan = None
                    try:
                        _find_segment_assets(selection, e.segment_id).needs_review = True
                    except KeyError:
                        pass
                    break

                current_processed = _replace_segment_text(
                    current_processed, e.segment_id, new_text,
                )
                current_vo = self._regenerate_voiceover(current_processed, brief)
                total_rewrites += 1
                continue
            # Success path: hard failures handled. Now check soft threshold.
            soft_threshold = settings.rewrite_soft_threshold
            if (
                soft_threshold is not None
                and total_rewrites < MAX_REWRITE_ATTEMPTS
            ):
                low_segments = []
                for sa in selection.segment_assets:
                    scores = getattr(sa, "per_asset_judge_scores", None) or []
                    if scores and max(scores) < soft_threshold:
                        low_segments.append(sa)
                if low_segments:
                    target_sa = low_segments[0]
                    seg_id = getattr(target_sa, "segment_id", None) or getattr(
                        getattr(target_sa, "segment", None), "segment_id", None
                    )
                    if seg_id is not None:
                        new_text = self._rewrite_segment(seg_id, current_processed, brief)
                        if new_text is not None:
                            current_processed = _replace_segment_text(
                                current_processed, seg_id, new_text
                            )
                            current_vo = self._regenerate_voiceover(current_processed, brief)
                            total_rewrites += 1
                            continue
            break
        _progress("Complete", None)

        _annotate_rewrites(selection, current_processed, processed)
        logger.info(
            "Aligned run complete: rewrites=%d, rewrite_cost_usd=%.4f",
            total_rewrites,
            getattr(self, "total_rewrite_cost_usd", 0.0),
        )
        return selection, current_vo, current_processed, shot_plan

    def run_aligned_selection(
        self,
        processed: ProcessedBrief,
        voiceover_result: VoiceoverResult,
        brief: CreativeBrief,
        progress_callback: Callable[[str, str | None], None] | None = None,
        flagged_segment_ids: set[str] | None = None,
    ) -> tuple[SelectionResult, VoiceoverResult, ProcessedBrief, object]:
        """Unified entry point for the selection phase.

        ALIGNED tier runs the full rewrite loop via ``_attempt_aligned_selection``.
        All other tiers run plain ``select_assets`` without shot planning.

        Returns ``(selection, voiceover_result, processed, shot_plan)`` in all
        cases; ``shot_plan`` is ``None`` for non-ALIGNED tiers.

        ``flagged_segment_ids`` are forwarded from the pre-TTS script-aware
        rewrite pass (see ``run_script_aware_rewrite``); the matching
        ``SegmentAssets`` in the final selection get ``needs_review=True``.
        """
        from src.config import PipelineTier
        if self.tier == PipelineTier.ALIGNED:
            selection, vo, processed_out, shot_plan = self._attempt_aligned_selection(
                processed, voiceover_result, brief, progress_callback=progress_callback
            )
            _apply_flagged_review(selection, flagged_segment_ids or set())
            return selection, vo, processed_out, shot_plan
        character_id = brief.character_id if brief.character_consistency else None
        selection = self.select_assets(
            processed.segments, processed.style_config, character_id=character_id,
        )
        _apply_flagged_review(selection, flagged_segment_ids or set())
        return selection, voiceover_result, processed, None

    def replace_clip_in_selection(
        self,
        selection: SelectionResult,
        segment_index: int,
        clip_index: int,
        new_asset: AssetRecord,
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        duration_override: float | None = None,
    ) -> SelectionResult:
        """Replace a clip in the selection and recalculate scores.

        Mutates ``selection`` in place and returns the same instance. Branches on
        shot-plan provenance:

          * If ``sa.shots[clip_index]`` is set, recompute the trim_spec using the
            originating Shot's duration, clamped to the new asset's natural length
            when the new asset is shorter. VisionJudge is NOT re-run (deferred to
            Phase 2c).
          * Otherwise, falls through to the legacy duration-override path.
        """
        from src.assets.database import keyframe_content_score, keyframe_style_score

        sa = selection.segment_assets[segment_index]
        sa.assets[clip_index] = new_asset

        is_shot_plan_clip = (
            sa.shots is not None
            and clip_index < len(sa.shots)
            and sa.shots[clip_index] is not None
        )

        if is_shot_plan_clip:
            natural = new_asset.duration_seconds or 0.0
            # Use existing trim spec duration (accounts for multi-clip fill slots)
            # rather than full shot.duration which may span multiple clips.
            existing_dur = (
                sa.clip_trim_specs[clip_index].duration_sec
                if clip_index < len(sa.clip_trim_specs)
                else sa.shots[clip_index].duration
            )
            trim_dur = min(existing_dur, natural) if natural > 0 else existing_dur

            kfs_map = self.database.get_keyframes_for_assets(
                [new_asset.id] if new_asset.id else [],
            )
            kfs = kfs_map.get(new_asset.id) if new_asset.id else None
            anchor_ts: float | None = None
            if kfs:
                mid = natural / 2.0
                anchor_ts = min(kfs, key=lambda k: abs(k.timestamp_sec - mid)).timestamp_sec

            anchor = anchor_ts if anchor_ts is not None else natural / 2.0
            raw_start = anchor - trim_dur / 2.0
            start = max(0.0, min(max(0.0, natural - trim_dur), raw_start))

            while len(sa.clip_trim_specs) <= clip_index:
                sa.clip_trim_specs.append(
                    TrimSpec(start_sec=0.0, duration_sec=trim_dur, anchor_keyframe_ts=None)
                )
            sa.clip_trim_specs[clip_index] = TrimSpec(
                start_sec=start, duration_sec=trim_dur, anchor_keyframe_ts=anchor_ts,
            )
        else:
            if duration_override is not None and duration_override > 0:
                natural = new_asset.duration_seconds or 0.0
                if natural > 0 and duration_override > natural:
                    logger.warning(
                        "duration_override (%.2fs) exceeds natural duration (%.2fs); clamping",
                        duration_override, natural,
                    )
                    duration_override = natural

            if len(sa.clip_duration_overrides) > len(sa.assets):
                sa.clip_duration_overrides = sa.clip_duration_overrides[:len(sa.assets)]
            while len(sa.clip_duration_overrides) < len(sa.assets):
                sa.clip_duration_overrides.append(None)
            sa.clip_duration_overrides[clip_index] = duration_override

        # Recalculate scores for the replaced clip
        kfs_map = self.database.get_keyframes_for_assets(
            [new_asset.id] if new_asset.id else [],
        )
        kfs = kfs_map.get(new_asset.id) if new_asset.id else None
        sa.per_asset_content_scores[clip_index] = keyframe_content_score(
            query_embeddings, kfs, new_asset.content_embedding,
        )
        sa.per_asset_style_scores[clip_index] = keyframe_style_score(
            style_anchor, kfs, new_asset.style_embedding,
        )

        # Recalculate segment averages
        if sa.per_asset_content_scores:
            sa.avg_content_score = sum(sa.per_asset_content_scores) / len(sa.per_asset_content_scores)
        if sa.per_asset_style_scores:
            sa.avg_style_score = sum(sa.per_asset_style_scores) / len(sa.per_asset_style_scores)

        if is_shot_plan_clip:
            sa.total_duration = sum(t.duration_sec for t in sa.clip_trim_specs)
        else:
            def effective_dur(i: int, asset) -> float:
                ov = sa.clip_duration_overrides[i] if i < len(sa.clip_duration_overrides) else None
                if ov is not None and ov > 0:
                    return ov
                return asset.duration_seconds or 0.0
            sa.total_duration = sum(effective_dur(i, a) for i, a in enumerate(sa.assets))
        sa.needs_trimming = sa.total_duration > sa.segment.target_duration

        # Phase 2c: re-run VisionJudge for Aligned tier shot-plan clips
        from src.config import PipelineTier
        _tier = getattr(self, "tier", None)
        _vision_judge = getattr(self, "_vision_judge", None)
        if (
            _tier == PipelineTier.ALIGNED
            and _vision_judge is not None
            and sa.shots is not None
            and clip_index < len(sa.shots)
            and sa.shots[clip_index] is not None
        ):
            shot = sa.shots[clip_index]
            try:
                new_score = _vision_judge.score_single(
                    asset=new_asset,
                    visual_queries=shot.visual_queries,
                    narration_excerpt=shot.narration_excerpt,
                    database=self.database,
                )
                logger.info(
                    "VisionJudge re-scored replacement clip %s: %.3f",
                    new_asset.filename,
                    new_score,
                )
                if clip_index < len(sa.per_asset_judge_scores):
                    sa.per_asset_judge_scores[clip_index] = new_score
                else:
                    sa.per_asset_judge_scores.extend(
                        [0.0] * (clip_index - len(sa.per_asset_judge_scores))
                    )
                    sa.per_asset_judge_scores.append(new_score)
            except Exception:
                logger.error(
                    "VisionJudge.score_single failed for clip %s; keeping old score",
                    new_asset.filename,
                    exc_info=True,
                )

        # Recalculate overall style coherence
        all_assets = [a for seg_a in selection.segment_assets for a in seg_a.assets]
        selection.style_coherence_score = self.asset_selector._compute_coherence(all_assets)

        return selection

    def generate_voiceover(
        self,
        full_script: str,
        voice_id: str,
        output_dir: Path,
        model_id: str | None = None,
    ) -> VoiceoverResult:
        """Generate voiceover audio for the full script.

        Called before asset selection so real durations can drive clip selection.
        """
        output_path = output_dir / "voiceover.mp3"
        return self.stage1.voiceover.generate(
            text=full_script,
            voice_id=voice_id,
            output_path=output_path,
            model_id=model_id,
        )

    def prepare_and_render(
        self,
        processed: ProcessedBrief,
        selection: SelectionResult,
        brief: CreativeBrief,
        voiceover_result: VoiceoverResult | None = None,
    ) -> RenderResult:
        """Prepare clips (trim if needed) and render via Stage1Pipeline.

        Runs stale intermediate cleanup before each render.

        Auto-generates a unique output path as ``output/ad_{timestamp}.mp4``.
        """
        # Clean up stale intermediates before each render
        cleanup_stale_intermediates()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(f"output/ad_{timestamp}.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_dir = Path(tempfile.mkdtemp(prefix="ui_render_"))
        try:
            # Build per-transition list from default + overrides
            segment_clip_counts = [len(sa.assets) for sa in selection.segment_assets]
            total_clips = sum(segment_clip_counts)
            transitions_list = build_transitions_list(
                brief.default_transition,
                brief.default_transition_duration,
                brief.transition_overrides,
                total_clips,
                segment_clip_counts,
                clip_transition_overrides=brief.clip_transition_overrides,
            )
            transitions_list = suppress_intra_shot_transitions(
                transitions_list, selection.segment_assets,
            )
            transition_overlap = calculate_transition_overlap(transitions_list)
            clip_paths = self._prepare_clips(
                selection.segment_assets, temp_dir, transition_overlap,
            )

            if isinstance(brief.caption_style, CaptionStyle):
                caption_style = brief.caption_style
            else:
                caption_style = CAPTION_PRESETS.get(brief.caption_style)
                if caption_style is None:
                    raise ValueError(
                        f"Unknown caption_style '{brief.caption_style}'. "
                        f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
                    )

            render_brief = RenderBrief(
                script_text=processed.full_script,
                clip_paths=clip_paths,
                voice_id=brief.voice_id,
                tts_model=brief.tts_model,
                caption_style=caption_style,
                resolution=(processed.platform_specs.width, processed.platform_specs.height),
                transitions=transitions_list,
                output_path=output_path,
                voiceover_path=voiceover_result.audio_path if voiceover_result else None,
                word_timestamps=voiceover_result.word_timestamps if voiceover_result else None,
                background_music_path=brief.background_music_path,
                music_volume=brief.music_volume,
                music_fade_in=brief.music_fade_in,
                music_fade_out=brief.music_fade_out,
                music_loop=brief.music_loop,
                music_duck=brief.music_duck,
                music_trim_start=brief.music_trim_start,
                music_trim_end=brief.music_trim_end,
            )

            result = self.stage1.render(render_brief)
            shutil.rmtree(temp_dir, ignore_errors=True)
            return result
        except Exception:
            logger.warning("Render failed — temp files at %s", temp_dir)
            raise

    def reburn_captions(
        self,
        intermediate_id: str,
        caption_style: CaptionStyle,
        output_path: Path,
    ) -> Path:
        """Re-burn captions on a previously rendered video with a new style."""
        intermediates_dir = output_path.parent / ".intermediates"
        return self.stage1.reburn_captions(
            intermediate_id=intermediate_id,
            caption_style=caption_style,
            output_path=output_path,
            intermediates_dir=intermediates_dir,
        )

    def remux_music(
        self,
        intermediate_id: str,
        music_path: Path | None,
        music_volume: float,
        music_duck: bool,
        music_loop: bool,
        music_fade_in: float,
        music_fade_out: float,
        music_trim_start: float,
        music_trim_end: float | None,
        caption_style: CaptionStyle,
        output_path: Path,
    ) -> Path:
        """Re-mux music on a previously rendered video."""
        intermediates_dir = output_path.parent / ".intermediates"
        return self.stage1.remux_music(
            intermediate_id=intermediate_id,
            music_path=music_path,
            music_volume=music_volume,
            music_duck=music_duck,
            music_loop=music_loop,
            music_fade_in=music_fade_in,
            music_fade_out=music_fade_out,
            music_trim_start=music_trim_start,
            music_trim_end=music_trim_end,
            caption_style=caption_style,
            output_path=output_path,
            intermediates_dir=intermediates_dir,
        )

    def delete_intermediate(self, intermediate_id: str, output_dir: Path = Path("output")) -> None:
        """Delete an intermediate directory."""
        delete_intermediate(intermediate_id, output_dir / ".intermediates")

    def build_tracking_record(
        self,
        brief: CreativeBrief,
        selection: SelectionResult,
        render_result: RenderResult,
    ) -> GeneratedVideoRecord:
        """Assemble a GeneratedVideoRecord from pipeline results.

        Extracts structural/compositional data — no text bodies.
        """
        # Build settings snapshot from brief
        settings_snapshot = {
            "caption_style": dataclasses.asdict(brief.caption_style) if isinstance(brief.caption_style, CaptionStyle) else brief.caption_style,
            "voice_id": brief.voice_id,
            "tts_model": brief.tts_model,
            "voice_style": brief.voice_style,
            "duration_target": brief.duration_target,
            "style_consistency": brief.style_consistency,
            "anchor_mode": brief.style_anchor_mode,
            "default_transition": brief.default_transition,
            "default_transition_duration": brief.default_transition_duration,
            "transition_overrides": brief.transition_overrides,
            "tags": brief.tags,
        }

        # Build per-segment breakdown
        segments = []
        hook_asset_ids: list[UUID] = []
        for sa in selection.segment_assets:
            seg_type = sa.segment.segment_type
            if isinstance(seg_type, str):
                seg_type_str = seg_type
            else:
                seg_type_str = seg_type.value if hasattr(seg_type, "value") else str(seg_type)

            asset_details = []
            for i, asset in enumerate(sa.assets):
                content_score = (
                    sa.per_asset_content_scores[i]
                    if i < len(sa.per_asset_content_scores)
                    else 0.0
                )
                style_score = (
                    sa.per_asset_style_scores[i]
                    if i < len(sa.per_asset_style_scores)
                    else 0.0
                )
                asset_details.append({
                    "asset_id": str(asset.id),
                    "source_video_id": str(asset.source_video_id) if asset.source_video_id else None,
                    "scene_index": asset.scene_index,
                    "content_score": round(content_score, 4),
                    "style_score": round(style_score, 4),
                    "duration": asset.duration_seconds,
                    "tags": asset.tags or [],
                    "drive_file_id": getattr(asset, "drive_file_id", None),
                })

                if seg_type_str == "hook" and asset.id:
                    hook_asset_ids.append(asset.id)

            segments.append({
                "type": seg_type_str,
                "search_queries": sa.segment.visual_search_queries,
                "style_hint": sa.segment.visual_style_hint,
                "target_duration": sa.segment.target_duration,
                "actual_duration": sa.total_duration,
                "asset_count": len(sa.assets),
                "avg_content_score": round(sa.avg_content_score, 4),
                "avg_style_score": round(sa.avg_style_score, 4),
                "needs_trimming": sa.needs_trimming,
                "assets": asset_details,
            })

        # Build costs (brief_processing not available on RenderResult)
        costs = {
            "voiceover": render_result.voiceover_cost,
            "render_time_seconds": render_result.render_time_seconds,
        }

        return GeneratedVideoRecord(
            platform=brief.platform,
            output_path=str(render_result.output_path),
            actual_duration=render_result.duration,
            style_coherence=selection.style_coherence_score,
            total_cost=render_result.voiceover_cost,
            hook_asset_ids=hook_asset_ids,
            settings=settings_snapshot,
            segments=segments,
            costs=costs,
        )

    def _trim_clip_to_duration(
        self,
        src_path: Path,
        duration: float,
        temp_dir: Path,
        label: str,
    ) -> Path:
        """Trim a clip to the specified duration via ffmpeg, return the trimmed path.

        Re-encodes the video so the trim is frame-accurate (stream copy would
        snap to keyframes and drift by hundreds of ms, which defeats the whole
        point of duration-matching for voiceover alignment).
        """
        trimmed_path = temp_dir / f"override_{label}_{src_path.name}"
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(src_path),
                "-t", f"{duration:.3f}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "ultrafast",
                "-c:a", "aac", "-b:a", "128k",
                str(trimmed_path),
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg trim failed for {src_path}: {result.stderr}"
            )
        return trimmed_path

    def _prepare_clips(
        self,
        segment_assets_list: list[SegmentAssets],
        temp_dir: Path,
        transition_overlap: float = 0.0,
    ) -> list[Path]:
        """Collect and trim clips for all segments.

        Mirrors ``Stage2Pipeline._prepare_clips`` logic: drops trailing clips
        when overshoot >= their duration, then trims the last clip via ffmpeg.
        ``transition_overlap`` adds extra budget so clips compensate for xfade.
        Per-clip ``clip_duration_overrides`` are applied first, taking precedence
        over segment-level last-clip trim for the overridden clips.
        """
        all_clips: list[Path] = []

        total_target = sum(sa.segment.target_duration for sa in segment_assets_list)
        overlap_budgets: list[float] = []
        for sa in segment_assets_list:
            if total_target > 0 and transition_overlap > 0:
                overlap_budgets.append(
                    transition_overlap * sa.segment.target_duration / total_target
                )
            else:
                overlap_budgets.append(0.0)

        for seg_idx, sa in enumerate(segment_assets_list):
            if not sa.assets:
                raise ValueError(f"Segment {seg_idx} has no assets")

            # Cut-rhythm / shot-plan path: per-clip trim specs take precedence.
            # Distribute this segment's transition-overlap budget equally across cuts
            # so the composed video (after xfade) still hits segment.target_duration.
            if sa.clip_trim_specs and any(spec is not None for spec in sa.clip_trim_specs):
                overlap_budget = overlap_budgets[seg_idx]
                n_real_specs = sum(1 for s in sa.clip_trim_specs if s is not None)
                extra_per_cut = (
                    overlap_budget / n_real_specs if n_real_specs > 0 else 0.0
                )
                for clip_idx, (asset, spec) in enumerate(
                    zip(sa.assets, sa.clip_trim_specs, strict=True)
                ):
                    clip_path = Path(asset.file_path)
                    if not clip_path.exists():
                        raise FileNotFoundError(
                            f"Clip missing: {clip_path} (asset {asset.id})"
                        )
                    if spec is None:
                        all_clips.append(clip_path)
                        continue
                    full_dur = asset.duration_seconds or 0.0
                    target_dur = spec.duration_sec + extra_per_cut
                    if target_dur > full_dur:
                        target_dur = full_dur
                    anchor = spec.start_sec + spec.duration_sec / 2.0
                    raw_start = anchor - target_dur / 2.0
                    start = max(0.0, min(full_dur - target_dur, raw_start))
                    # Micro-opt: skip trim if the effective spec ≈ whole clip
                    if start < 0.05 and abs(target_dur - full_dur) < 0.05:
                        all_clips.append(clip_path)
                        continue
                    trimmed_path = temp_dir / f"cut_s{seg_idx}c{clip_idx}_{clip_path.name}"
                    result = subprocess.run(
                        [
                            "ffmpeg", "-y",
                            "-ss", f"{start:.3f}",
                            "-i", str(clip_path),
                            "-t", f"{target_dur:.3f}",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-preset", "ultrafast",
                            "-c:a", "aac", "-b:a", "128k",
                            str(trimmed_path),
                        ],
                        capture_output=True, text=True,
                    )
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"ffmpeg cut_rhythm trim failed for {clip_path}: {result.stderr}"
                        )
                    all_clips.append(trimmed_path)
                continue  # skip legacy needs_trimming branch below

            def resolve_clip_path(asset, clip_idx: int, _sa=sa, _seg_idx=seg_idx) -> Path:
                src = Path(asset.file_path)
                if not src.exists():
                    raise FileNotFoundError(f"Clip missing: {src} (asset {asset.id})")
                override = (
                    _sa.clip_duration_overrides[clip_idx]
                    if clip_idx < len(_sa.clip_duration_overrides)
                    else None
                )
                if override is not None and override > 0:
                    return self._trim_clip_to_duration(
                        src, override, temp_dir, f"s{_seg_idx}c{clip_idx}",
                    )
                return src

            if not sa.needs_trimming:
                for clip_idx, asset in enumerate(sa.assets):
                    all_clips.append(resolve_clip_path(asset, clip_idx))
                continue

            # Trimming needed — work with a mutable copy of assets and track indices
            assets = list(sa.assets)
            orig_indices = list(range(len(assets)))
            for asset in assets:
                if asset.duration_seconds is None:
                    raise ValueError(
                        f"Cannot trim segment {seg_idx}: asset '{asset.filename}' "
                        f"has no duration_seconds"
                    )

            def effective_duration(asset, clip_idx: int, _sa=sa) -> float:
                override = (
                    _sa.clip_duration_overrides[clip_idx]
                    if clip_idx < len(_sa.clip_duration_overrides)
                    else None
                )
                if override is not None and override > 0:
                    return override
                return asset.duration_seconds

            effective_total = sum(
                effective_duration(a, i) for i, a in zip(orig_indices, assets)
            )
            effective_target = sa.segment.target_duration + overlap_budgets[seg_idx]
            overshoot = effective_total - effective_target

            while len(assets) > 1 and overshoot >= effective_duration(assets[-1], orig_indices[-1]):
                overshoot -= effective_duration(assets[-1], orig_indices[-1])
                assets.pop()
                orig_indices.pop()

            for asset, clip_idx in zip(assets[:-1], orig_indices[:-1]):
                all_clips.append(resolve_clip_path(asset, clip_idx))

            last = assets[-1]
            last_orig_idx = orig_indices[-1]
            last_override = (
                sa.clip_duration_overrides[last_orig_idx]
                if last_orig_idx < len(sa.clip_duration_overrides)
                else None
            )
            if last_override is not None and last_override > 0:
                all_clips.append(resolve_clip_path(last, last_orig_idx))
            else:
                last_path = Path(last.file_path)
                if not last_path.exists():
                    raise FileNotFoundError(
                        f"Clip missing: {last_path} (asset {last.id})"
                    )
                if overshoot > 0:
                    trimmed_dur = last.duration_seconds - overshoot
                    if trimmed_dur <= 0:
                        raise ValueError(
                            f"Cannot trim segment {seg_idx}: overshoot ({overshoot:.2f}s) "
                            f"exceeds remaining clip duration ({last.duration_seconds}s)"
                        )
                    trimmed_path = temp_dir / f"seg{seg_idx}_trimmed_{last.filename}"
                    result = subprocess.run(
                        [
                            "ffmpeg", "-y",
                            "-i", str(last_path),
                            "-t", f"{trimmed_dur:.3f}",
                            "-c", "copy",
                            str(trimmed_path),
                        ],
                        capture_output=True, text=True,
                    )
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"ffmpeg trim failed for {last_path}: {result.stderr}"
                        )
                    all_clips.append(trimmed_path)
                else:
                    all_clips.append(last_path)

        return all_clips

    # ------------------------------------------------------------------
    # Asset Library
    # ------------------------------------------------------------------

    def search_assets(
        self,
        query: str,
        tags: list[str] | None = None,
        limit: int = 20,
    ) -> list[AssetRecord]:
        """Semantic search over ingested assets."""
        embedding = self.embedding_service.embed_text(query)
        filters = {"tags": tags} if tags else None
        return self.database.search_by_content(embedding, limit=limit, filters=filters)

    def search_assets_with_scores(
        self,
        query: str,
        tags: list[str] | None = None,
        limit: int = 30,
    ) -> list[tuple[AssetRecord, float]]:
        """Semantic search returning (asset, content_score) pairs."""
        embedding = self.embedding_service.embed_text(query)
        filters = {"tags": tags} if tags else None
        return self.database.search_by_content_with_scores(
            embedding, limit=limit, filters=filters,
        )

    def list_assets(self, page: int = 1, page_size: int = 20) -> list[AssetRecord]:
        """Paginated listing of all assets."""
        return self.database.list_assets(page=page, page_size=page_size)

    def list_source_videos(self) -> list[SourceVideoRecord]:
        """List all ingested source videos."""
        return self.database.list_source_videos()

    def get_scenes_for_source(self, source_id: UUID) -> list[AssetRecord]:
        """Get all scene clips for a given source video."""
        return self.database.get_scenes_for_source(source_id)

    def ingest_file(
        self,
        video_path: Path,
        scene_type: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        threshold: float = 27.0,
    ):
        """Ingest a single video file (scene-detect + embed)."""
        return self.ingestor.ingest_file(
            video_path,
            scene_type=scene_type,
            tags=tags,
            source=source,
            scene_threshold=threshold,
        )

    def ingest_directory(
        self,
        dir_path: Path,
        scene_type: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        threshold: float = 27.0,
    ):
        """Ingest all videos in a directory."""
        return self.ingestor.ingest_directory(
            dir_path,
            recursive=False,
            scene_type=scene_type,
            tags=tags,
            source=source,
            scene_threshold=threshold,
        )

    def ingest_precut_clips(
        self,
        dir_path: Path,
        tags: list[str] | None = None,
        source: str | None = None,
    ):
        """Ingest pre-cut clips (no scene detection)."""
        return self.ingestor.ingest_precut_clips(dir_path, tags=tags, source=source)

    def reingest_source(self, source_id: UUID, threshold: float = 27.0):
        """Re-run scene detection on a previously ingested source."""
        return self.ingestor.reingest_source(source_id, scene_threshold=threshold)

    def get_storage_stats(self) -> dict:
        """Get storage statistics from the ingestor."""
        return self.ingestor.get_storage_stats()

    # ------------------------------------------------------------------
    # UI option lists
    # ------------------------------------------------------------------

    def get_caption_presets(self) -> list[str]:
        """Available caption style preset names."""
        return list(CAPTION_PRESETS.keys())

    def get_transition_types(self) -> list[str]:
        """Available transition type names."""
        return get_available_transitions()

    def get_voice_options(self) -> dict[str, str]:
        """Available voice display-name → voice-id mapping."""
        return dict(VOICE_OPTIONS)

    def get_tts_model_options(self) -> dict[str, str]:
        """Available TTS model display-name → model-id mapping."""
        return dict(TTS_MODEL_OPTIONS)

    def get_voice_style_options(self) -> dict[str, str]:
        """Available voice style display-name → style-slug mapping."""
        return dict(VOICE_STYLE_OPTIONS)

    def asset_count(self) -> int:
        """Total number of assets in the database."""
        return self.database.count()
