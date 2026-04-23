"""Stage2Pipeline: full creative pipeline orchestrator.

Takes a CreativeBrief, processes it through BriefProcessor → AssetSelector → Stage1Pipeline,
and returns a Stage2RenderResult with cost tracking and asset traceability.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from src.assets.database import AssetDatabase
from src.assets.embeddings import EmbeddingService
from src.captions.ass_generator import CAPTION_PRESETS, CaptionStyle
from src.config import settings
from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.pipeline.transition_utils import (
    RANDOM_TRANSITION,
    build_transitions_list,
    calculate_transition_overlap,
    suppress_intra_shot_transitions,
)
from src.pipeline.asset_selector import AssetSelector, SegmentAssets, SelectionResult
from src.pipeline.brief_processor import (
    BriefProcessor,
    CreativeBrief,
    ProcessedBrief,
    PlatformSpecs,
    StyleConfig,
    SegmentType,
)
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline
from src.voiceover.elevenlabs_tts import VoiceoverResult
from src.voiceover.segment_mapper import map_words_to_segments

logger = logging.getLogger(__name__)


@dataclass
class SelectedAssetInfo:
    """Traceability info for a single selected asset."""
    asset_id: str
    source_video_id: str
    filename: str


@dataclass
class SegmentBreakdown:
    """Per-segment summary in the render result."""
    segment_type: SegmentType
    duration: float
    asset_count: int
    avg_content_score: float
    avg_style_score: float


@dataclass
class Stage2RenderResult:
    """Output of Stage2Pipeline.render()."""
    output_path: Path
    duration: float
    render_time_seconds: float

    brief_processing_cost: float
    voiceover_cost: float
    total_cost: float

    selected_assets: list[SelectedAssetInfo]
    style_coherence_score: float

    segment_breakdown: list[SegmentBreakdown]


class Stage2Pipeline:
    """Full creative pipeline: CreativeBrief → finished video."""

    def __init__(
        self,
        database: AssetDatabase | None = None,
        embedding_service: EmbeddingService | None = None,
        brief_processor: BriefProcessor | None = None,
        asset_selector: AssetSelector | None = None,
    ) -> None:
        self._owns_database = database is None
        self.database = database or AssetDatabase(settings.database_url)
        self.embedding_service = embedding_service or EmbeddingService()
        self.brief_processor = brief_processor or BriefProcessor()
        self.asset_selector = asset_selector or AssetSelector()
        self.stage1 = Stage1Pipeline()

    def close(self) -> None:
        """Close internally-created resources. No-op if database was injected."""
        if self._owns_database:
            try:
                self.database.close()
            except Exception:
                logger.debug("Error closing database pool", exc_info=True)

    def render(self, brief: CreativeBrief) -> Stage2RenderResult:
        """Execute the full Stage 2 pipeline: brief → assets → render."""
        start = time.monotonic()

        # Validate rendering params early (before spending on LLM/embedding calls)
        if isinstance(brief.caption_style, str) and brief.caption_style not in CAPTION_PRESETS:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )
        if brief.default_transition and brief.default_transition.lower() != RANDOM_TRANSITION:
            try:
                TransitionType(brief.default_transition.lower())
            except ValueError:
                raise ValueError(
                    f"Unknown transition '{brief.default_transition}'. "
                    f"Use a valid ffmpeg xfade name (e.g. dissolve, fade) or 'random'."
                ) from None

        if self.database.count() == 0:
            raise ValueError("No assets in database. Run 'ingest' first.")

        logger.info("Processing brief...")
        processed = self.brief_processor.process(brief)

        temp_dir = Path(tempfile.mkdtemp(prefix="stage2_"))
        try:
            # Generate voiceover early to get real per-segment durations
            logger.info("Generating voiceover...")
            vo_result = self.stage1.voiceover.generate(
                text=processed.full_script,
                voice_id=brief.voice_id,
                output_path=temp_dir / "voiceover.mp3",
                model_id=brief.tts_model,
            )

            # Override segment durations with real voiceover durations
            segment_texts = [s.segment_text for s in processed.segments]
            segment_voiceovers = map_words_to_segments(
                vo_result.word_timestamps,
                segment_texts,
                vo_result.duration_seconds,
            )
            for seg, sv in zip(processed.segments, segment_voiceovers):
                logger.info(
                    "Segment '%s': LLM estimate %.1fs -> voiceover %.1fs",
                    seg.segment_type, seg.target_duration, sv.duration_seconds,
                )
                seg.target_duration = sv.duration_seconds

            logger.info("Selecting assets...")
            selection = self.asset_selector.select(
                processed.segments,
                processed.style_config,
                self.database,
                self.embedding_service,
                target_cut_duration=brief.target_cut_duration,
                character_id=brief.character_id if brief.character_consistency else None,
            )
            logger.info("Preparing clips...")
            segment_clip_counts = [len(sa.assets) for sa in selection.segment_assets]
            total_clips = sum(segment_clip_counts)
            transitions_list = build_transitions_list(
                brief.default_transition,
                brief.default_transition_duration,
                brief.transition_overrides,
                total_clips,
                segment_clip_counts,
            )
            transitions_list = suppress_intra_shot_transitions(
                transitions_list, selection.segment_assets,
            )
            transition_overlap = calculate_transition_overlap(transitions_list)
            clip_paths = self._prepare_clips(
                selection.segment_assets, temp_dir, transition_overlap,
            )

            logger.info("Building render brief...")
            render_brief = self._build_render_brief(
                processed, clip_paths, brief, transitions_list, vo_result,
            )

            logger.info("Rendering via Stage1...")
            render_result = self.stage1.render(render_brief)

            elapsed = time.monotonic() - start
            result = self._build_result(render_result, processed, selection, elapsed)

            # Cleanup temp on success
            shutil.rmtree(temp_dir, ignore_errors=True)

            return result
        except Exception:
            logger.warning("Stage2 failed — temp files retained at %s", temp_dir)
            raise

    def _prepare_clips(
        self,
        segment_assets_list: list[SegmentAssets],
        temp_dir: Path,
        transition_overlap: float = 0.0,
    ) -> list[Path]:
        """Collect and trim clips for all segments, return flat list in order.

        When transitions are used, each xfade overlap shortens the composed video.
        ``transition_overlap`` is the total duration lost to transitions; it is
        distributed proportionally across segments so the final video matches the
        target duration instead of falling short.
        """
        all_clips: list[Path] = []

        # Distribute the transition overlap budget across segments proportionally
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

            # Cut-rhythm path: per-clip trim specs from _fill_by_cut_count
            if sa.clip_trim_specs and any(spec is not None for spec in sa.clip_trim_specs):
                # Distribute this segment's transition-overlap share equally across cuts
                # so the composed video (after xfade) still hits segment.target_duration.
                overlap_budget = overlap_budgets[seg_idx]
                n_real_specs = sum(1 for s in sa.clip_trim_specs if s is not None)
                extra_per_cut = (
                    overlap_budget / n_real_specs if n_real_specs > 0 else 0.0
                )
                for clip_idx, (asset, spec) in enumerate(zip(sa.assets, sa.clip_trim_specs, strict=True)):
                    clip_path = Path(asset.file_path)
                    if not clip_path.exists():
                        raise FileNotFoundError(
                            f"Clip missing: {clip_path} (asset {asset.id})"
                        )
                    if spec is None:
                        all_clips.append(clip_path)
                        continue
                    full_dur = asset.duration_seconds or 0.0
                    # Extend duration to absorb this cut's overlap share, re-center if possible,
                    # clamp so [start, start+dur] stays within [0, full_dur].
                    target_dur = spec.duration_sec + extra_per_cut
                    if target_dur > full_dur:
                        lost = target_dur - full_dur
                        logger.warning(
                            "Clip s%dc%d: requested %.2fs but asset only has %.2fs "
                            "(%.2fs duration lost — video may be shorter than voiceover)",
                            seg_idx, clip_idx, target_dur, full_dur, lost,
                        )
                        target_dur = full_dur
                    anchor = spec.start_sec + spec.duration_sec / 2.0
                    raw_start = anchor - target_dur / 2.0
                    start = max(0.0, min(full_dur - target_dur, raw_start))
                    # Micro-opt: skip trim if the effective spec ≈ whole clip
                    if start < 0.05 and abs(target_dur - full_dur) < 0.05:
                        all_clips.append(clip_path)
                        continue
                    trimmed_path = temp_dir / f"cut_s{seg_idx}c{clip_idx}_{clip_path.name}"
                    # Re-encode for frame-accurate trim (stream copy snaps to source keyframes)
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
                continue  # skip legacy needs_trimming branch

            if not sa.needs_trimming:
                for asset in sa.assets:
                    clip_path = Path(asset.file_path)
                    if not clip_path.exists():
                        raise FileNotFoundError(
                            f"Clip missing: {clip_path} (asset {asset.id})"
                        )
                    all_clips.append(clip_path)
                continue

            # Trimming needed — work with a mutable copy of assets
            assets = list(sa.assets)
            for asset in assets:
                if asset.duration_seconds is None:
                    raise ValueError(
                        f"Cannot trim segment {seg_idx}: asset '{asset.filename}' "
                        f"has no duration_seconds"
                    )
            # Allow extra clip duration to compensate for transition overlap
            effective_target = sa.segment.target_duration + overlap_budgets[seg_idx]
            overshoot = sa.total_duration - effective_target

            # Drop clips from end while overshoot >= last clip duration
            while len(assets) > 1 and overshoot >= assets[-1].duration_seconds:
                overshoot -= assets[-1].duration_seconds
                assets.pop()

            # Add untrimmed clips
            for asset in assets[:-1]:
                clip_path = Path(asset.file_path)
                if not clip_path.exists():
                    raise FileNotFoundError(
                        f"Clip missing: {clip_path} (asset {asset.id})"
                    )
                all_clips.append(clip_path)

            # Trim the last clip
            last = assets[-1]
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

    def _build_render_brief(
        self,
        processed: ProcessedBrief,
        clip_paths: list[Path],
        brief: CreativeBrief,
        transitions: list[TransitionEffect] | None,
        voiceover: VoiceoverResult | None = None,
    ) -> RenderBrief:
        """Convert Stage2 types into a Stage1 RenderBrief."""
        if isinstance(brief.caption_style, CaptionStyle):
            caption_style = brief.caption_style
        else:
            caption_style = CAPTION_PRESETS.get(brief.caption_style)
            if caption_style is None:
                raise ValueError(
                    f"Unknown caption_style '{brief.caption_style}'. "
                    f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
                )

        return RenderBrief(
            script_text=processed.full_script,
            clip_paths=clip_paths,
            voice_id=brief.voice_id,
            tts_model=brief.tts_model,
            caption_style=caption_style,
            resolution=(processed.platform_specs.width, processed.platform_specs.height),
            transitions=transitions,
            output_path=brief.output_path,
            voiceover_path=voiceover.audio_path if voiceover else None,
            word_timestamps=voiceover.word_timestamps if voiceover else None,
            background_music_path=brief.background_music_path,
            music_volume=brief.music_volume,
            music_fade_in=brief.music_fade_in,
            music_fade_out=brief.music_fade_out,
            music_loop=brief.music_loop,
            music_duck=brief.music_duck,
            music_trim_start=brief.music_trim_start,
            music_trim_end=brief.music_trim_end,
        )

    def _build_result(
        self,
        render_result: RenderResult,
        processed: ProcessedBrief,
        selection: SelectionResult,
        elapsed: float,
    ) -> Stage2RenderResult:
        """Assemble Stage2RenderResult from component outputs."""
        selected_assets: list[SelectedAssetInfo] = []
        segment_breakdown: list[SegmentBreakdown] = []

        for sa in selection.segment_assets:
            for asset in sa.assets:
                selected_assets.append(SelectedAssetInfo(
                    asset_id=str(asset.id) if asset.id else "",
                    source_video_id=str(asset.source_video_id) if asset.source_video_id else "",
                    filename=asset.filename,
                ))
            segment_breakdown.append(SegmentBreakdown(
                segment_type=sa.segment.segment_type,
                duration=sa.total_duration,
                asset_count=len(sa.assets),
                avg_content_score=sa.avg_content_score,
                avg_style_score=sa.avg_style_score,
            ))

        return Stage2RenderResult(
            output_path=render_result.output_path,
            duration=render_result.duration,
            render_time_seconds=elapsed,
            brief_processing_cost=processed.processing_cost,
            voiceover_cost=render_result.voiceover_cost,
            total_cost=processed.processing_cost + render_result.voiceover_cost,
            selected_assets=selected_assets,
            style_coherence_score=selection.style_coherence_score,
            segment_breakdown=segment_breakdown,
        )
