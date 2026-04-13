"""Layer 2 — end-to-end vision grader over a finished ad video."""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from eval.alignment.types import AlignmentReport, LineGrade
from eval.alignment.vision_client import VisionClient

logger = logging.getLogger(__name__)


@dataclass
class LineOnScreen:
    """A narration line together with the asset_id that is on screen while it plays."""
    line_index: int
    narration: str
    timestamp_sec: float
    on_screen_asset_id: int | None


GRADER_SYSTEM_PROMPT = """You are an impartial grader judging alignment between a
narration line and what is on screen at that moment in a finished ad.

Score each on 0..100:
- semantic_score: does the clip depict what the narration talks about?
- action_score: does the clip show the right action/motion?
- beat_score: does the clip feel timed to this line (vs arriving late or wrong)?
- overall: your weighted judgment (semantic 40%, action 30%, beat 20%, aesthetic 10%).

Penalize harshly when the subject is wrong or when a motion-critical line shows
a static frame. Be stingy with high scores — 90+ means "clearly the right clip,
I would ship this." 60 means "acceptable but not great." Below 50 is a failure.

Return STRICT JSON only, no prose outside it:
{
  "semantic_score": 0-100,
  "action_score":   0-100,
  "beat_score":     0-100,
  "overall":        0-100,
  "reasoning":      "one short sentence"
}
""".strip()


def _extract_frame(video_path: Path, timestamp_sec: float, out_dir: Path) -> Path:
    """Extract a single JPEG frame at timestamp_sec into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"frame_{timestamp_sec:.3f}.jpg"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{timestamp_sec:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "3",
            str(out),
        ],
        check=True, capture_output=True,
    )
    return out


def _grade_line(
    line: LineOnScreen,
    frame_path: Path,
    vision_client: VisionClient,
) -> LineGrade:
    user_text = (
        f"Narration line: \"{line.narration}\"\n"
        f"Look at the attached frame. Score the alignment per the rubric."
    )
    parsed = vision_client.judge(
        system_prompt=GRADER_SYSTEM_PROMPT,
        user_text=user_text,
        image_paths=[frame_path],
    )
    return LineGrade(
        line_index=line.line_index,
        narration=line.narration,
        on_screen_asset_id=line.on_screen_asset_id,
        timestamp_sec=line.timestamp_sec,
        semantic_score=int(parsed["semantic_score"]),
        action_score=int(parsed["action_score"]),
        beat_score=int(parsed["beat_score"]),
        overall=int(parsed["overall"]),
        reasoning=str(parsed.get("reasoning", "")),
    )


def grade_ad(
    output_path: Path,
    lines: list[LineOnScreen],
    vision_client: VisionClient,
    variant_name: str,
    frame_dir: Path,
) -> AlignmentReport:
    """Grade a finished ad end-to-end against its narration timeline."""
    if not lines:
        raise ValueError("no narration lines provided")

    grades: list[LineGrade] = []
    for line in lines:
        frame = _extract_frame(output_path, line.timestamp_sec, frame_dir)
        grade = _grade_line(line, frame, vision_client)
        grades.append(grade)

    n = len(grades)
    semantic_avg = sum(g.semantic_score for g in grades) / n
    action_avg = sum(g.action_score for g in grades) / n
    beat_avg = sum(g.beat_score for g in grades) / n
    overall = sum(g.overall for g in grades) / n

    worst_moments: list[tuple[float, str]] = []
    for g in sorted(grades, key=lambda g: g.overall)[:3]:
        if g.overall < 60:
            worst_moments.append(
                (g.timestamp_sec, f"line {g.line_index}: {g.reasoning}")
            )

    return AlignmentReport(
        per_line=grades,
        overall=overall,
        semantic_avg=semantic_avg,
        action_avg=action_avg,
        beat_avg=beat_avg,
        worst_moments=worst_moments,
        variant_name=variant_name,
        output_path=str(output_path),
    )
