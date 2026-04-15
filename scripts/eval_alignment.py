"""CLI entrypoint for the alignment eval harness.

Runs Phase 0 baseline: Layer 1 retrieval recall + generate-and-grade via
existing PipelineRunner + Layer 4 side-by-side with the Amazon UGC reference.
Uses Gemini for the vision grader; GEMINI_API_KEY must be set.

Use --variant aligned_v1 to run the new ShotPlanner+VisionJudge pipeline.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml
from google import genai

from eval.alignment.runner import run_baseline
from eval.alignment.vision_client import VisionClient

DEFAULT_BRIEF = Path("eval/alignment/amazon_ugc_brief.yaml")
DEFAULT_LABELED = Path("eval/alignment/labeled_set.yaml")
DEFAULT_REFERENCE = Path("assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4")
DEFAULT_CACHE = Path("eval/alignment/cache")

_DATE_SLUG = "2026-04-13"

# Asset file_path values in the DB are relative (e.g. "assets/scenes/xxx.mp4").
# From a git worktree the local `assets/` dir is empty, so the pipeline can't
# resolve clips. Point it at the main repo root instead. Override with
# CREATIVE_PIPELINE_ROOT if your main checkout lives elsewhere.
_DEFAULT_REPO_ROOT = "/Users/Dmytro/PycharmProjects/creative_pipeline"

logger = logging.getLogger(__name__)


def _build_pipeline_runner():
    """Adapt PipelineRunner to the dict-in/dict-out contract run_baseline expects.

    Pipeline flow mirrors src/ui/pipeline_runner.py stages exactly:
      process_brief → generate_voiceover → select_assets → prepare_and_render

    After voiceover generation, stage2's segment_mapper sets each
    ScriptSegment.target_duration to the real per-segment audio duration
    (see src/pipeline/stage2.py:149). We import map_words_to_segments here
    and call it the same way, so segment durations for Layer 2 match what
    the renderer actually used.
    """
    from src.pipeline.brief_processor import CreativeBrief
    from src.ui.pipeline_runner import PipelineRunner
    from src.voiceover.segment_mapper import map_words_to_segments

    def _run(brief_dict: dict) -> dict:
        brief = CreativeBrief(**brief_dict)
        runner = PipelineRunner()
        try:
            # Stage 1a: parse brief → segments + queries
            processed = runner.process_brief(brief)

            # Stage 1b: voiceover (lets us overwrite target_duration with real timings)
            temp_dir = Path("output") / ".eval_tmp"
            temp_dir.mkdir(parents=True, exist_ok=True)
            voiceover_result = runner.generate_voiceover(
                full_script=processed.full_script,
                voice_id=brief.voice_id,
                output_dir=temp_dir,
                model_id=brief.tts_model,
            )
            seg_vos = map_words_to_segments(
                voiceover_result.word_timestamps,
                [s.segment_text for s in processed.segments],
                voiceover_result.duration_seconds,
            )
            for seg, sv in zip(processed.segments, seg_vos):
                seg.target_duration = sv.duration_seconds

            # Stage 1c-d: selection
            selection = runner.select_assets(processed.segments, processed.style_config)

            # Collect costs before close
            vj = getattr(runner, "_vision_judge", None)
            vj_cost = getattr(vj, "total_cost_usd", 0.0) if vj is not None else 0.0
            shot_planner_cost = getattr(runner, "total_shot_planner_cost_usd", 0.0)
            rewrite_cost = getattr(runner, "total_rewrite_cost_usd", 0.0)

            # Stage 2: render
            render_result = runner.prepare_and_render(
                processed=processed,
                selection=selection,
                brief=brief,
                voiceover_result=voiceover_result,
            )
        finally:
            runner.close()

        cost_breakdown = {
            "shot_planner_usd": shot_planner_cost,
            "vision_judge_usd": vj_cost,
            "narration_rewriter_usd": rewrite_cost,
            "total_usd": shot_planner_cost + vj_cost + rewrite_cost,
        }

        # Build segment timelines for Layer 2 grader.
        # Segment start_sec = cumulative sum of prior seg durations.
        segment_timelines = []
        seg_cursor = 0.0
        for seg, sa in zip(processed.segments, selection.segment_assets):
            seg_duration = seg.target_duration
            clip_intervals: list[tuple[float, float, str]] = []
            clip_cursor = seg_cursor
            # Effective per-clip duration: trim spec > override > natural.
            for i, asset in enumerate(sa.assets):
                if sa.clip_trim_specs and i < len(sa.clip_trim_specs):
                    dur = sa.clip_trim_specs[i].duration_sec
                elif sa.clip_duration_overrides and i < len(sa.clip_duration_overrides) and sa.clip_duration_overrides[i]:
                    dur = sa.clip_duration_overrides[i]
                else:
                    dur = asset.duration_seconds or 0.0
                clip_intervals.append((clip_cursor, clip_cursor + dur, str(asset.id)))
                clip_cursor += dur
            segment_timelines.append({
                "narration_text": seg.segment_text,
                "start_sec":      seg_cursor,
                "end_sec":        seg_cursor + seg_duration,
                "clip_intervals": clip_intervals,
                "segment_id":     seg.segment_id,
            })
            seg_cursor += seg_duration

        return {
            "output_path": render_result.output_path,
            "segment_timelines": segment_timelines,
            "cost_breakdown": cost_breakdown,
        }
    return _run


def _build_aligned_v1_runner():
    """Like _build_pipeline_runner but with ShotPlanner + VisionJudge enabled.

    Uses PipelineRunner(tier=PipelineTier.ALIGNED) so the runner activates
    shot-planner and vision-judge paths without mutating global settings.
    Returns a pipeline_runner that also emits 'shot_plan' in its result dict
    for use by the aligned_v1 Layer 1 retrieval fn.
    """
    from src.pipeline.brief_processor import CreativeBrief
    from src.ui.pipeline_runner import PipelineRunner
    from src.voiceover.segment_mapper import map_words_to_segments
    from src.config import PipelineTier

    def _run(brief_dict: dict) -> dict:
        brief = CreativeBrief(**brief_dict)
        runner = PipelineRunner(tier=PipelineTier.ALIGNED)
        try:
            # Stage 1a: parse brief → segments + queries
            processed = runner.process_brief(brief)

            # Stage 1b: voiceover
            temp_dir = Path("output") / ".eval_tmp"
            temp_dir.mkdir(parents=True, exist_ok=True)
            voiceover_result = runner.generate_voiceover(
                full_script=processed.full_script,
                voice_id=brief.voice_id,
                output_dir=temp_dir,
                model_id=brief.tts_model,
            )
            seg_vos = map_words_to_segments(
                voiceover_result.word_timestamps,
                [s.segment_text for s in processed.segments],
                voiceover_result.duration_seconds,
            )
            for seg, sv in zip(processed.segments, seg_vos):
                seg.target_duration = sv.duration_seconds

            # Stage 1b-ii through 1c-d: aligned selection (ShotPlanner + rewrite loop + VisionJudge)
            selection, voiceover_result, processed, shot_plan = runner.run_aligned_selection(
                processed, voiceover_result, brief,
            )

            # Log VisionJudge cost while runner is still open
            vj = getattr(runner, "_vision_judge", None)
            vj_cost = getattr(vj, "total_cost_usd", 0.0) if vj is not None else 0.0
            if vj is not None:
                logger.info("VisionJudge total cost: $%.4f", vj_cost)

            shot_planner_cost = getattr(runner, "total_shot_planner_cost_usd", 0.0)
            rewrite_cost = getattr(runner, "total_rewrite_cost_usd", 0.0)
            logger.info(
                "ShotPlanner total cost: $%.4f, NarrationRewriter total cost: $%.4f",
                shot_planner_cost,
                rewrite_cost,
            )

            # Stage 2: render
            render_result = runner.prepare_and_render(
                processed=processed,
                selection=selection,
                brief=brief,
                voiceover_result=voiceover_result,
            )
        finally:
            runner.close()

        cost_breakdown = {
            "shot_planner_usd": shot_planner_cost,
            "vision_judge_usd": vj_cost,
            "narration_rewriter_usd": rewrite_cost,
            "total_usd": shot_planner_cost + vj_cost + rewrite_cost,
        }

        # Build segment timelines for Layer 2 grader.
        segment_timelines = []
        seg_cursor = 0.0
        for seg, sa in zip(processed.segments, selection.segment_assets):
            seg_duration = seg.target_duration
            clip_intervals: list[tuple[float, float, str]] = []
            clip_cursor = seg_cursor
            for i, asset in enumerate(sa.assets):
                if sa.clip_trim_specs and i < len(sa.clip_trim_specs):
                    dur = sa.clip_trim_specs[i].duration_sec
                elif sa.clip_duration_overrides and i < len(sa.clip_duration_overrides) and sa.clip_duration_overrides[i]:
                    dur = sa.clip_duration_overrides[i]
                else:
                    dur = asset.duration_seconds or 0.0
                clip_intervals.append((clip_cursor, clip_cursor + dur, str(asset.id)))
                clip_cursor += dur
            segment_timelines.append({
                "narration_text": seg.segment_text,
                "start_sec":      seg_cursor,
                "end_sec":        seg_cursor + seg_duration,
                "clip_intervals": clip_intervals,
                "segment_id":     seg.segment_id,
            })
            seg_cursor += seg_duration

        return {
            "output_path": render_result.output_path,
            "segment_timelines": segment_timelines,
            "shot_plan": shot_plan,
            "cost_breakdown": cost_breakdown,
        }
    return _run


def _build_aligned_v1_retrieval_fn_factory(labeled_set_path: Path):
    """Build a retrieval_fn_factory for the aligned_v1 variant.

    Returns a factory callable that, given the pipeline_result (which now
    contains a shot_plan), builds a make_shot_plan_retrieval_fn mapping
    each labeled line_index to the shots from the segment that contains it.

    The labeled set has 12 lines (line_index 0–11) distributed across 4
    pipeline segments. We map each line to the shots of its owning segment
    by splitting lines evenly across segments (proportional to narration length,
    mirroring build_line_on_screen_timeline's character-fraction logic).
    """
    from eval.alignment.layer1_retrieval import make_shot_plan_retrieval_fn
    import yaml as _yaml

    def _factory(database, embedding_service, pipeline_result, tags):
        shot_plan = pipeline_result.get("shot_plan")
        if shot_plan is None:
            # Fallback: no shot plan available, use plain retrieval
            from eval.alignment.layer1_retrieval import make_live_retrieval_fn
            return make_live_retrieval_fn(database, embedding_service, limit=24, tags=tags)

        segment_timelines = pipeline_result.get("segment_timelines", [])

        # Build line_index -> list[Shot] mapping.
        # Replicate the character-fraction timeline logic from runner.py to
        # discover which line_indexes fall inside which segment, then map
        # each line_index to that segment's shots.
        import re as _re
        _SENTENCE_SPLIT_RE = _re.compile(r"(?<=[.!?])\s+")

        def _split_lines(text):
            parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
            return parts or [text.strip()]

        shots_for_line: dict[int, list] = {}
        cursor_line_idx = 0
        for seg_idx, seg in enumerate(segment_timelines):
            narration = seg["narration_text"]
            seg_lines = _split_lines(narration)
            seg_shots = shot_plan.shots_for_segment(seg["segment_id"])
            for i in range(len(seg_lines)):
                line_idx = cursor_line_idx + i
                shots_for_line[line_idx] = seg_shots
            cursor_line_idx += len(seg_lines)

        return make_shot_plan_retrieval_fn(
            database=database,
            embedding_service=embedding_service,
            shots_for_line=shots_for_line,
            limit=24,
            tags=tags,
        )

    return _factory


def main() -> None:
    import os
    parser = argparse.ArgumentParser(description="Run alignment eval harness.")
    parser.add_argument("--brief", type=Path, default=DEFAULT_BRIEF)
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, default=None,
                        help="Output directory (default: reports/{variant}-{date})")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--skip-layer2",
        action="store_true",
        help="Skip Layer 2 vision grading (retrieval + generate only)",
    )
    parser.add_argument(
        "--variant",
        choices=["baseline", "aligned_v1"],
        default="baseline",
        help="Pipeline variant to evaluate (default: baseline)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(os.environ.get("CREATIVE_PIPELINE_ROOT", _DEFAULT_REPO_ROOT)),
        help="Root of the creative_pipeline repo where assets/ and output/ live.",
    )
    args = parser.parse_args()

    # Default --out based on variant when not explicitly provided.
    if args.out is None:
        args.out = Path(f"reports/{args.variant}-{_DATE_SLUG}")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Resolve user-supplied paths against the CURRENT worktree BEFORE chdir.
    worktree_root = Path.cwd().resolve()
    args.brief = (worktree_root / args.brief).resolve() if not args.brief.is_absolute() else args.brief
    args.labeled = (worktree_root / args.labeled).resolve() if not args.labeled.is_absolute() else args.labeled
    args.out = (worktree_root / args.out).resolve() if not args.out.is_absolute() else args.out
    args.cache = (worktree_root / args.cache).resolve() if not args.cache.is_absolute() else args.cache

    # Pipeline resolves relative paths (assets/scenes/xxx.mp4) against cwd.
    # Chdir to the main repo so those files resolve.
    logger.info("chdir to %s so pipeline can resolve assets/", args.repo_root)
    os.chdir(args.repo_root)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.config import settings

    logger.info("opening database at %s", settings.database_url)
    database = AssetDatabase(settings.database_url)
    embedding_service = EmbeddingService()

    if not settings.gemini_api_key:
        print("ERROR: GEMINI_API_KEY not set in environment/.env", file=sys.stderr)
        sys.exit(2)
    genai_client = genai.Client(api_key=settings.gemini_api_key)
    vision_client = VisionClient(
        genai_client=genai_client,
        cache_dir=args.cache,
    )

    if args.variant == "aligned_v1":
        pipeline_runner = _build_aligned_v1_runner()
        retrieval_fn_factory = _build_aligned_v1_retrieval_fn_factory(args.labeled)
    else:
        pipeline_runner = _build_pipeline_runner()
        retrieval_fn_factory = None

    run_baseline(
        brief_path=args.brief,
        labeled_set_path=args.labeled,
        reference_path=args.reference,
        out_dir=args.out,
        database=database,
        embedding_service=embedding_service,
        pipeline_runner=pipeline_runner,
        vision_client=vision_client,
        skip_layer2=args.skip_layer2,
        variant_label=args.variant,
        retrieval_fn_factory=retrieval_fn_factory,
    )


if __name__ == "__main__":
    main()
