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
from src.captions.ass_generator import CAPTION_PRESETS
from src.config import settings
from src.ffmpeg.transitions import TransitionEffect, TransitionType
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
        if brief.caption_style not in CAPTION_PRESETS:
            raise ValueError(
                f"Unknown caption_style '{brief.caption_style}'. "
                f"Available: {', '.join(sorted(CAPTION_PRESETS))}"
            )
        if brief.default_transition:
            try:
                TransitionType(brief.default_transition.lower())
            except ValueError:
                raise ValueError(
                    f"Unknown transition '{brief.default_transition}'. "
                    f"Use a valid ffmpeg xfade name (e.g. dissolve, fade)."
                ) from None

        if self.database.count() == 0:
            raise ValueError("No assets in database. Run 'ingest' first.")

        logger.info("Processing brief...")
        processed = self.brief_processor.process(brief)

        logger.info("Selecting assets...")
        selection = self.asset_selector.select(
            processed.segments,
            processed.style_config,
            self.database,
            self.embedding_service,
        )

        temp_dir = Path(tempfile.mkdtemp(prefix="stage2_"))
        try:
            logger.info("Preparing clips...")
            segment_clip_counts = [len(sa.assets) for sa in selection.segment_assets]
            total_clips = sum(segment_clip_counts)
            transitions_list = self._build_transitions_list(
                brief, total_clips, segment_clip_counts,
            )
            transition_overlap = self._calculate_transition_overlap(transitions_list)
            clip_paths = self._prepare_clips(
                selection.segment_assets, temp_dir, transition_overlap,
            )

            logger.info("Building render brief...")
            render_brief = self._build_render_brief(processed, clip_paths, brief, transitions_list)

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

    def _build_transitions_list(
        self,
        brief: CreativeBrief,
        total_clips: int,
        segment_clip_counts: list[int],
    ) -> list[TransitionEffect] | None:
        """Build the full transitions list from default + overrides.

        Returns None if no default transition is set.
        Each segment boundary override maps to the clip boundary between
        the last clip of segment N and the first clip of segment N+1.
        """
        if not brief.default_transition:
            return None

        n_transitions = max(total_clips - 1, 0)
        if n_transitions == 0:
            return None

        tt = TransitionType(brief.default_transition.lower())
        transitions = [
            TransitionEffect(name=tt, duration=brief.default_transition_duration)
            for _ in range(n_transitions)
        ]

        if brief.transition_overrides:
            for ov in brief.transition_overrides:
                seg_boundary_idx = ov["index"]
                clip_idx = self._segment_boundary_to_clip_index(
                    segment_clip_counts, seg_boundary_idx,
                )
                if 0 <= clip_idx < len(transitions):
                    ov_tt = TransitionType(ov["transition"].lower())
                    transitions[clip_idx] = TransitionEffect(
                        name=ov_tt, duration=brief.default_transition_duration,
                    )

        return transitions

    @staticmethod
    def _segment_boundary_to_clip_index(
        segment_clip_counts: list[int],
        seg_boundary_idx: int,
    ) -> int:
        """Convert segment boundary index to clip boundary index.

        Segment boundary 0 = between segment 0 and segment 1.
        If segment 0 has 3 clips, that maps to clip boundary index 2
        (between clip 2 and clip 3).
        """
        clip_idx = 0
        for i in range(seg_boundary_idx + 1):
            if i < len(segment_clip_counts):
                clip_idx += segment_clip_counts[i]
        return clip_idx - 1

    @staticmethod
    def _calculate_transition_overlap(
        transitions: list[TransitionEffect] | None,
    ) -> float:
        """Sum durations of non-NONE transitions."""
        if not transitions:
            return 0.0
        return sum(
            t.duration for t in transitions
            if t.name != TransitionType.NONE
        )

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
    ) -> RenderBrief:
        """Convert Stage2 types into a Stage1 RenderBrief."""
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
            caption_style=caption_style,
            resolution=(processed.platform_specs.width, processed.platform_specs.height),
            transitions=transitions,
            output_path=brief.output_path,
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
