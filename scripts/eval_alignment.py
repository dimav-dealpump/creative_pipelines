"""CLI entrypoint for the alignment eval harness."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import anthropic

from eval.alignment.runner import run_baseline
from eval.alignment.vision_client import VisionClient

DEFAULT_BRIEF = Path("eval/alignment/amazon_ugc_brief.yaml")
DEFAULT_LABELED = Path("eval/alignment/labeled_set.yaml")
DEFAULT_REFERENCE = Path("assets/938_Amazon_UGC__A1_Video_MS_OP_Meta_9x16.mp4")
DEFAULT_OUT = Path("reports/baseline-2026-04-13")
DEFAULT_CACHE = Path("eval/alignment/cache")


def _build_pipeline_runner():
    """Return a callable that invokes the current production pipeline.

    Adapts the existing pipeline (src/pipeline/stage1.py + stage2.py) to the
    dict-in/dict-out contract `run_baseline()` expects. This is a best-effort
    wrapper — attribute names may need adjustment when first run against the
    real `src/ui/pipeline_runner.py`. Do NOT change run_baseline's contract.
    """
    from src.pipeline.brief_processor import CreativeBrief
    from src.ui.pipeline_runner import prepare_and_render

    def _run(brief_dict: dict) -> dict:
        brief = CreativeBrief(**brief_dict)
        result = prepare_and_render(brief)
        segment_timelines = []
        for seg, seg_assets in zip(
            result.processed_brief.segments, result.selection.segment_assets
        ):
            clip_intervals = []
            cursor = seg.start_sec
            for clip, dur in zip(seg_assets.assets, seg_assets.clip_durations):
                clip_intervals.append((cursor, cursor + dur, int(clip.id)))
                cursor += dur
            segment_timelines.append({
                "narration_text": seg.segment_text,
                "start_sec":      seg.start_sec,
                "end_sec":        seg.start_sec + seg.duration_sec,
                "clip_intervals": clip_intervals,
            })
        return {
            "output_path": result.output_path,
            "segment_timelines": segment_timelines,
        }
    return _run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run alignment eval harness.")
    parser.add_argument("--brief", type=Path, default=DEFAULT_BRIEF)
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from src.assets.database import Database
    from src.assets.embeddings import EmbeddingService

    database = Database()
    embedding_service = EmbeddingService()

    anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    vision_client = VisionClient(
        anthropic_client=anthropic_client,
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
    )


if __name__ == "__main__":
    main()
