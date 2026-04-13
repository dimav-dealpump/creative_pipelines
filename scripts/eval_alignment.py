"""CLI entrypoint for the alignment eval harness.

Runs Phase 0 baseline: Layer 1 retrieval recall + generate-and-grade via
existing PipelineRunner + Layer 4 side-by-side with the Amazon UGC reference.
Uses Gemini for the vision grader; GEMINI_API_KEY must be set.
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
DEFAULT_OUT = Path("reports/baseline-2026-04-13")
DEFAULT_CACHE = Path("eval/alignment/cache")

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

            # Stage 2: render
            render_result = runner.prepare_and_render(
                processed=processed,
                selection=selection,
                brief=brief,
                voiceover_result=voiceover_result,
            )
        finally:
            runner.close()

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
            })
            seg_cursor += seg_duration

        return {
            "output_path": render_result.output_path,
            "segment_timelines": segment_timelines,
        }
    return _run


def main() -> None:
    import os
    parser = argparse.ArgumentParser(description="Run alignment eval harness.")
    parser.add_argument("--brief", type=Path, default=DEFAULT_BRIEF)
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--skip-layer2",
        action="store_true",
        help="Skip Layer 2 vision grading (retrieval + generate only)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(os.environ.get("CREATIVE_PIPELINE_ROOT", _DEFAULT_REPO_ROOT)),
        help="Root of the creative_pipeline repo where assets/ and output/ live.",
    )
    args = parser.parse_args()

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

    pipeline_runner = _build_pipeline_runner()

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
    )


if __name__ == "__main__":
    main()
