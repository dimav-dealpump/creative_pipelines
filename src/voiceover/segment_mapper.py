"""Map voiceover word timestamps back to script segments.

Given a flat list of WordTimestamps from a single TTS generation and
the per-segment text, determines where each segment starts/ends in the
audio. Falls back to proportional split if word matching fails.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from src.voiceover.elevenlabs_tts import WordTimestamp

logger = logging.getLogger(__name__)


@dataclass
class SegmentVoiceover:
    """Voiceover timing for a single segment."""
    start_ms: int
    end_ms: int
    duration_seconds: float
    word_timestamps: list[WordTimestamp]


def _normalize(text: str) -> str:
    """Lowercase and strip punctuation for fuzzy word matching.

    Assumes TTS returns contractions as single tokens (e.g. "don't" not
    "do" + "n't"). If TTS splits them, word counts diverge and we fall
    back to proportional split.
    """
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def _tokenize(text: str) -> list[str]:
    """Split text into normalized words."""
    return _normalize(text).split()


def map_words_to_segments(
    word_timestamps: list[WordTimestamp],
    segment_texts: list[str],
    total_duration: float,
) -> list[SegmentVoiceover]:
    """Map word timestamps to segments by sequential word matching.

    Walks through word_timestamps, matching against each segment's
    tokenized text in order. If matching fails at any point, falls
    back to proportional duration split based on text length.
    """
    if not word_timestamps or not segment_texts:
        return _proportional_fallback(segment_texts, word_timestamps, total_duration)

    segments: list[SegmentVoiceover] = []
    word_idx = 0

    for seg_idx, seg_text in enumerate(segment_texts):
        expected_words = _tokenize(seg_text)
        if not expected_words:
            segments.append(SegmentVoiceover(
                start_ms=0, end_ms=0, duration_seconds=0.0, word_timestamps=[],
            ))
            continue

        seg_words: list[WordTimestamp] = []
        matched = 0

        for expected in expected_words:
            if word_idx >= len(word_timestamps):
                logger.warning(
                    "Segment %d: ran out of words at word %d/%d ('%s'), "
                    "using proportional fallback",
                    seg_idx, matched, len(expected_words), expected,
                )
                return _proportional_fallback(segment_texts, word_timestamps, total_duration)

            actual = _normalize(word_timestamps[word_idx].word)
            if actual != expected:
                logger.warning(
                    "Segment %d: word mismatch at position %d — "
                    "expected '%s', got '%s', using proportional fallback",
                    seg_idx, matched, expected, actual,
                )
                return _proportional_fallback(segment_texts, word_timestamps, total_duration)

            seg_words.append(word_timestamps[word_idx])
            word_idx += 1
            matched += 1

        segments.append(SegmentVoiceover(
            start_ms=seg_words[0].start_ms,
            end_ms=seg_words[-1].end_ms,
            duration_seconds=(seg_words[-1].end_ms - seg_words[0].start_ms) / 1000.0,
            word_timestamps=seg_words,
        ))

    # Any remaining words get appended to the last segment
    if word_idx < len(word_timestamps) and segments:
        last = segments[-1]
        extra = word_timestamps[word_idx:]
        last.word_timestamps.extend(extra)
        last.end_ms = extra[-1].end_ms
        last.duration_seconds = (last.end_ms - last.start_ms) / 1000.0
        logger.info(
            "Appended %d extra words to last segment (new duration: %.1fs)",
            len(extra), last.duration_seconds,
        )

    return segments


def _proportional_fallback(
    segment_texts: list[str],
    word_timestamps: list[WordTimestamp],
    total_duration: float,
) -> list[SegmentVoiceover]:
    """Split duration proportionally by text length."""
    logger.warning(
        "Using proportional duration split for %d segments (total: %.1fs)",
        len(segment_texts), total_duration,
    )
    total_chars = sum(len(t) for t in segment_texts)
    if total_chars == 0:
        total_chars = 1

    results: list[SegmentVoiceover] = []
    cursor_ms = 0
    for seg_text in segment_texts:
        proportion = len(seg_text) / total_chars
        dur_ms = int(total_duration * 1000 * proportion)
        results.append(SegmentVoiceover(
            start_ms=cursor_ms,
            end_ms=cursor_ms + dur_ms,
            duration_seconds=dur_ms / 1000.0,
            word_timestamps=[],
        ))
        cursor_ms += dur_ms

    return results
