from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from elevenlabs import ElevenLabs
    from elevenlabs.types import VoiceSettings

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


_AUDIO_TAG_RE = re.compile(r"^\[.*\]$")


def _strip_audio_tags(words: list[WordTimestamp]) -> list[WordTimestamp]:
    """Remove V3 audio tags (e.g. [sighs], [excited]) from word timestamps.

    Tags are square-bracketed words that ElevenLabs V3 interprets as stage
    directions rather than spoken text. They should not appear in captions.
    """
    return [w for w in words if not _AUDIO_TAG_RE.match(w.word)]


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


def _get_duration(audio_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    info = json.loads(result.stdout)
    return float(info["format"]["duration"])


from src.config import ELEVENLABS_MODEL_CHAR_LIMITS as MODEL_CHAR_LIMITS


class VoiceoverGenerator:
    COST_PER_CHAR = 0.0003

    def __init__(
        self,
        client: ElevenLabs | None = None,
        voice_settings: VoiceSettings | None = None,
        model_id: str | None = None,
    ):
        if client is None:
            from elevenlabs import ElevenLabs
            from src.config import settings
            client = ElevenLabs(api_key=settings.elevenlabs_api_key)
        self._client = client
        self._voice_settings = voice_settings
        if model_id is None:
            from src.config import settings
            model_id = settings.elevenlabs_model
        self._model_id = model_id

    def estimate_cost(self, text: str) -> float:
        return len(text) * self.COST_PER_CHAR

    def generate(
        self,
        text: str,
        voice_id: str = "default",
        output_path: Path = Path("output/voiceover.mp3"),
        voice_settings: VoiceSettings | None = None,
        model_id: str | None = None,
    ) -> VoiceoverResult:
        if not text.strip():
            raise ValueError("Text must not be empty")

        effective_model = model_id or self._model_id
        if effective_model not in MODEL_CHAR_LIMITS:
            logger.warning("Unknown ElevenLabs model '%s'; assuming 10000 char limit", effective_model)
        char_limit = MODEL_CHAR_LIMITS.get(effective_model, 10000)
        if len(text) > char_limit:
            raise ValueError(
                f"Text length ({len(text)}) exceeds {effective_model} limit of {char_limit} characters"
            )

        if voice_id == "default":
            from src.config import settings
            voice_id = settings.elevenlabs_voice_id

        effective_settings = voice_settings or self._voice_settings

        logger.info("Generating voiceover: %d chars, voice=%s, model=%s", len(text), voice_id, effective_model)
        response = self._client.text_to_speech.convert_with_timestamps(
            voice_id,
            text=text,
            model_id=effective_model,
            output_format="mp3_44100_128",
            voice_settings=effective_settings,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio_bytes = base64.b64decode(response.audio_base_64)
        output_path.write_bytes(audio_bytes)

        duration = _get_duration(output_path)

        if response.alignment is not None:
            word_timestamps = _chars_to_words(
                response.alignment.characters,
                response.alignment.character_start_times_seconds,
                response.alignment.character_end_times_seconds,
            )
        else:
            logger.warning("No alignment data, falling back to even distribution")
            word_timestamps = _distribute_words(text, duration)

        word_timestamps = _strip_audio_tags(word_timestamps)

        return VoiceoverResult(
            audio_path=output_path,
            duration_seconds=duration,
            word_timestamps=word_timestamps,
        )

    def regenerate_full_script(
        self,
        full_script_text: str,
        voice_id: str = "default",
        output_path: Path = Path("output/voiceover.mp3"),
        voice_settings: VoiceSettings | None = None,
        model_id: str | None = None,
    ) -> VoiceoverResult:
        """Regenerate TTS for the full updated script. Phase 2d entry point.

        # TODO Phase 2e: replace with per-segment splice to avoid full regeneration.
        """
        return self.generate(
            text=full_script_text,
            voice_id=voice_id,
            output_path=output_path,
            voice_settings=voice_settings,
            model_id=model_id,
        )
