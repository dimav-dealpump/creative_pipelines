from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Canonical registry: model ID → max character limit.
# Used by config validation, VoiceoverGenerator, and CLI choices.
ELEVENLABS_MODEL_CHAR_LIMITS: dict[str, int] = {
    "eleven_v3": 5000,
    "eleven_multilingual_v2": 10000,
    "eleven_turbo_v2": 10000,
    "eleven_monolingual_v1": 10000,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"  # Sarah
    elevenlabs_model: str = "eleven_v3"

    @field_validator("elevenlabs_model")
    @classmethod
    def _validate_elevenlabs_model(cls, v: str) -> str:
        if v not in ELEVENLABS_MODEL_CHAR_LIMITS:
            raise ValueError(
                f"Unknown elevenlabs_model '{v}'. "
                f"Known models: {', '.join(sorted(ELEVENLABS_MODEL_CHAR_LIMITS))}"
            )
        return v

    openai_api_key: str = ""
    gemini_api_key: str = ""
    llm_provider: str = "gemini"  # "gemini" or "openai"
    llm_model: str = ""  # empty = use provider default
    database_url: str = "postgresql://localhost:5432/creative_pipeline"
    assets_dir: str = "./assets"
    google_drive_credentials_path: str = "credentials.json"
    google_drive_token_path: str = "token.json"
    google_drive_folder_id: str = ""
    google_drive_temp_dir: str = "/tmp/creative-pipeline"
    google_drive_max_file_size_gb: float = 10.0
    retrieval_top_k: int = 24
    enable_shot_planner: bool = False
    shot_planner_target_seconds: float = 1.5
    enable_vision_judge: bool = False
    vision_judge_top_k: int = 12
    vision_judge_on_error: Literal["fail", "fallback"] = "fallback"


settings = Settings()
