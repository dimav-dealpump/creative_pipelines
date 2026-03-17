from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class WordTimestamp:
    word: str
    start_ms: int
    end_ms: int


@dataclass
class VoiceoverResult:
    audio_path: Path
    duration_seconds: float
    word_timestamps: list[WordTimestamp]


def _chars_to_words(
    characters: list[str],
    start_times: list[float],
    end_times: list[float],
) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    current_word = ""
    word_start: float | None = None

    for i, char in enumerate(characters):
        if char == " ":
            if current_word and word_start is not None:
                words.append(WordTimestamp(
                    word=current_word,
                    start_ms=int(word_start * 1000),
                    end_ms=int(end_times[i - 1] * 1000),
                ))
                current_word = ""
                word_start = None
        else:
            if word_start is None:
                word_start = start_times[i]
            current_word += char

    if current_word and word_start is not None:
        words.append(WordTimestamp(
            word=current_word,
            start_ms=int(word_start * 1000),
            end_ms=int(end_times[len(characters) - 1] * 1000),
        ))

    return words


def _distribute_words(text: str, duration_seconds: float) -> list[WordTimestamp]:
    words = text.split()
    if not words:
        return []
    ms_per_word = (duration_seconds * 1000) / len(words)
    return [
        WordTimestamp(
            word=w,
            start_ms=int(i * ms_per_word),
            end_ms=int((i + 1) * ms_per_word),
        )
        for i, w in enumerate(words)
    ]


class VoiceoverGenerator:
    COST_PER_CHAR = 0.0003

    def __init__(
        self,
        client=None,
        voice_settings=None,
    ):
        if client is None:
            from elevenlabs import ElevenLabs
            from src.config import settings
            client = ElevenLabs(api_key=settings.elevenlabs_api_key)
        self._client = client
        self._voice_settings = voice_settings

    def estimate_cost(self, text: str) -> float:
        return len(text) * self.COST_PER_CHAR
