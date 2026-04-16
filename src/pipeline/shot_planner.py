"""Shot-level decomposition of voiceover segments for finer-grained retrieval."""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Shot:
    """A single visual unit within a script segment.

    A shot is the smallest planning granularity for retrieval: one shot →
    one clip on screen. Its narration_excerpt is a substring of the parent
    segment's text aligned to the audio window [start_sec, end_sec].
    """
    index: int
    start_sec: float
    end_sec: float
    narration_excerpt: str
    visual_queries: list[str]

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec


@dataclass
class ShotPlan:
    """Per-segment list of shots produced by ShotPlanner, keyed by segment_id."""
    shots_by_segment: dict[str, list[Shot]] = field(default_factory=dict)

    def shots_for_segment(self, segment_id: str) -> list[Shot]:
        return self.shots_by_segment.get(segment_id, [])

    def total_shots(self) -> int:
        return sum(len(v) for v in self.shots_by_segment.values())


from src.pipeline.llm_provider import LLMProvider  # noqa: E402
from src.voiceover.elevenlabs_tts import WordTimestamp  # noqa: E402

logger = logging.getLogger(__name__)

COVERAGE_TOLERANCE_SEC = 0.05


class ShotPlanner:
    """LLM-driven decomposition of a script segment into per-shot units."""

    def __init__(self, llm_provider: LLMProvider, prompt_path: str = "prompts/shot_planner.md"):
        self._llm = llm_provider
        self._system_prompt = Path(prompt_path).read_text(encoding="utf-8")
        self.total_cost_usd = 0.0
        self._cost_lock = threading.Lock()

    def plan_segment(
        self,
        segment_text: str,
        word_timestamps: list[WordTimestamp],
        target_cut_seconds: float,
        segment_duration: float,
    ) -> list[Shot]:
        if segment_duration <= 0:
            raise ValueError(
                f"segment_duration must be > 0, got {segment_duration}"
            )
        if target_cut_seconds >= segment_duration:
            return [Shot(
                index=0, start_sec=0.0, end_sec=segment_duration,
                narration_excerpt=segment_text,
                visual_queries=[segment_text[:60]],
            )]

        words_payload = [
            {"word": w.word, "start_sec": w.start_ms / 1000.0, "end_sec": w.end_ms / 1000.0}
            for w in word_timestamps
        ]
        user_prompt = json.dumps({
            "segment_text": segment_text,
            "segment_duration": segment_duration,
            "target_cut_seconds": target_cut_seconds,
            "word_timestamps": words_payload,
        })

        data, cost = self._llm.call(self._system_prompt, user_prompt)
        with self._cost_lock:
            self.total_cost_usd += cost

        raw_shots = data.get("shots") or []
        if not raw_shots:
            raise ValueError("ShotPlanner LLM returned empty shots")

        required_keys = {"start_sec", "end_sec", "narration_excerpt", "visual_queries"}
        shots: list[Shot] = []
        for i, rs in enumerate(raw_shots):
            missing = required_keys - rs.keys()
            if missing:
                raise ValueError(
                    f"shot {i} missing required key(s): {sorted(missing)}"
                )
            visual_queries = [str(q) for q in rs["visual_queries"]]
            if not visual_queries:
                raise ValueError(f"shot {i} has empty visual_queries")
            start_sec = float(rs["start_sec"])
            end_sec = float(rs["end_sec"])
            if end_sec <= start_sec:
                raise ValueError(
                    f"shot {i} has non-positive duration: start={start_sec} end={end_sec}"
                )
            shots.append(Shot(
                index=i,
                start_sec=start_sec,
                end_sec=end_sec,
                narration_excerpt=str(rs["narration_excerpt"]),
                visual_queries=visual_queries,
            ))

        # Monotonic starts
        for a, b in zip(shots, shots[1:]):
            if b.start_sec < a.start_sec:
                raise ValueError(
                    f"shot starts not monotonic: {a.index} starts at {a.start_sec}, "
                    f"{b.index} starts at {b.start_sec}"
                )

        # Coverage: shots must span [0, segment_duration] contiguously.
        if abs(shots[0].start_sec) > COVERAGE_TOLERANCE_SEC:
            raise ValueError(f"ShotPlan coverage: first shot starts at {shots[0].start_sec}")
        if abs(shots[-1].end_sec - segment_duration) > COVERAGE_TOLERANCE_SEC:
            raise ValueError(
                f"ShotPlan coverage: last shot ends at {shots[-1].end_sec}, "
                f"expected {segment_duration}"
            )
        for a, b in zip(shots, shots[1:]):
            if abs(a.end_sec - b.start_sec) > COVERAGE_TOLERANCE_SEC:
                raise ValueError(f"ShotPlan gap between shots {a.index} and {b.index}")

        return shots

    def plan_brief(
        self,
        segments_with_timing,  # list[tuple[ScriptSegment, list[WordTimestamp], float]]
        target_cut_seconds: float,
    ) -> ShotPlan:
        """Plan all segments. Returns a ShotPlan keyed by segment_id."""
        plan = ShotPlan()
        for seg, words, dur in segments_with_timing:
            plan.shots_by_segment[seg.segment_id] = self.plan_segment(
                segment_text=seg.segment_text,
                word_timestamps=words,
                target_cut_seconds=target_cut_seconds,
                segment_duration=dur,
            )
        return plan

    def plan_brief_parallel(
        self,
        segments_with_timing,
        target_cut_seconds: float,
    ) -> ShotPlan:
        """Plan all segments in parallel. Same result as plan_brief() but concurrent."""
        from concurrent.futures import ThreadPoolExecutor

        plan = ShotPlan()
        entries = list(segments_with_timing)
        if not entries:
            return plan

        def _plan_one(item):
            seg, words, dur = item
            shots = self.plan_segment(
                segment_text=seg.segment_text,
                word_timestamps=words,
                target_cut_seconds=target_cut_seconds,
                segment_duration=dur,
            )
            return seg.segment_id, shots

        with ThreadPoolExecutor(max_workers=min(len(entries), 10)) as pool:
            futures = [pool.submit(_plan_one, entry) for entry in entries]
            for future in futures:
                seg_id, shots = future.result()
                plan.shots_by_segment[seg_id] = shots

        return plan
