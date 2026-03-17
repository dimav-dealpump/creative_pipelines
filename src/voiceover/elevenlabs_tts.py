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
