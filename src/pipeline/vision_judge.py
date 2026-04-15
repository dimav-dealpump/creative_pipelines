"""Vision-LLM reranker over per-shot top-K candidates."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from src.config import settings
from src.pipeline.gemini_retry import call_with_retry

logger = logging.getLogger(__name__)


JUDGE_SYSTEM_PROMPT = """You are a video editor scoring stock clips for fit to a narration moment.

Input: a narration excerpt (what's being said now), a list of visual queries (what the editor wants on screen), and several candidate clips each represented by one or more keyframe images.

For each candidate, output a score 0-100 and a short reason. Score on:
- Subject match (does the frame show the right subject?)
- Action match (does the frame show the right motion/action?)
- Mood match (does the frame's tone fit the narration?)

Return strict JSON:
{"verdicts": [{"asset_id": "...", "score": 0-100, "reason": "..."}]}

Order the verdicts highest score first.
"""

INPUT_COST_PER_M = 0.30
OUTPUT_COST_PER_M = 2.50


@dataclass
class JudgeCandidate:
    asset_id: str
    keyframe_paths: list[Path]


@dataclass
class JudgeVerdict:
    asset_id: str
    score: int
    reason: str


class VisionJudge:
    """Gemini-based vision reranker for per-shot top-K candidate clips."""

    def __init__(self, genai_client, model: str | None = None) -> None:
        self._client = genai_client
        self._model = model if model is not None else settings.vision_judge_model
        self.total_cost_usd = 0.0

    def rank(
        self,
        narration_excerpt: str,
        visual_queries: list[str],
        candidates: list[JudgeCandidate],
    ) -> list[JudgeVerdict]:
        """Score and rank candidates for a single shot.

        Returns verdicts sorted highest-score-first.
        Returns an empty list (without calling the API) if candidates is empty.
        Raises on malformed JSON in the response.
        """
        if not candidates:
            return []

        # Deferred import so unit tests can run without google-genai installed.
        from google.genai import types as gtypes

        # Build a single user message: JSON text part listing candidates, then
        # one image Part per keyframe across all candidates.
        parts = [
            gtypes.Part.from_text(
                text=json.dumps(
                    {
                        "narration": narration_excerpt,
                        "visual_queries": visual_queries,
                        "candidates": [
                            {
                                "asset_id": c.asset_id,
                                "n_keyframes": len(c.keyframe_paths),
                            }
                            for c in candidates
                        ],
                    }
                )
            )
        ]
        for c in candidates:
            for kf in c.keyframe_paths:
                parts.append(
                    gtypes.Part.from_bytes(data=kf.read_bytes(), mime_type="image/jpeg")
                )

        # Retry via shared helper: up to 5 attempts, exponential backoff (2, 4, 8, 16, 32s).
        # Only retries on transient transport errors (503, 429, httpx.ReadTimeout).
        # Auth errors and other client errors are re-raised immediately.
        # json.JSONDecodeError stays as a hard failure (see below).
        def _do_rank():
            return self._client.models.generate_content(
                model=self._model,
                contents=[gtypes.Content(role="user", parts=parts)],
                config=gtypes.GenerateContentConfig(
                    system_instruction=JUDGE_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )

        resp = call_with_retry(_do_rank, label="vision_judge")

        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            in_toks = getattr(usage, "prompt_token_count", 0) or 0
            out_toks = getattr(usage, "candidates_token_count", 0) or 0
            self.total_cost_usd += (
                in_toks * INPUT_COST_PER_M + out_toks * OUTPUT_COST_PER_M
            ) / 1_000_000

        # Raises json.JSONDecodeError on malformed response — intentional.
        data = json.loads(resp.text)
        # Gemini occasionally returns a bare JSON array instead of {"verdicts": [...]}.
        raw_verdicts = data if isinstance(data, list) else data.get("verdicts", [])
        verdicts = [
            JudgeVerdict(
                asset_id=str(v["asset_id"]),
                score=int(v["score"]),
                reason=str(v.get("reason", "")),
            )
            for v in raw_verdicts
        ]
        verdicts.sort(key=lambda x: x.score, reverse=True)
        return verdicts

    def score_single(
        self,
        asset: "AssetRecord",
        visual_queries: list[str],
        narration_excerpt: str,
        database,
    ) -> float:
        """Score one asset against a shot's visual queries and narration.

        Reuses JUDGE_SYSTEM_PROMPT verbatim (same as batch ranking).
        Returns a normalized float 0.0–1.0 (raw score / 100).
        Returns 0.0 when rank produces no verdicts.
        Raises on Gemini transport errors (caller is responsible for catch).

        Args:
            asset: The AssetRecord to score.
            visual_queries: The shot's visual_queries list.
            narration_excerpt: The shot's narration_excerpt string.
            database: AssetDatabase instance used to look up keyframe paths.
        """
        kfs_map = database.get_keyframes_for_assets(
            [asset.id] if asset.id else [],
        )
        kfs = kfs_map.get(asset.id) or []
        keyframe_paths = [kf.file_path for kf in kfs]

        candidate = JudgeCandidate(
            asset_id=str(asset.id) if asset.id else "",
            keyframe_paths=keyframe_paths,
        )
        verdicts = self.rank(
            narration_excerpt=narration_excerpt,
            visual_queries=visual_queries,
            candidates=[candidate],
        )
        if not verdicts:
            return 0.0
        return verdicts[0].score / 100.0
