from enum import Enum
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


class PipelineTier(str, Enum):
    """Quality tier for the pipeline.

    FAST    — default; ShotPlanner and VisionJudge are disabled.
    ALIGNED — ShotPlanner + VisionJudge enabled; ~60-90 s extra latency per ad.
    """
    FAST = "fast"
    ALIGNED = "aligned"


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
    # HeyGen API key — sourced via os.environ in smm.heygen._http; declared
    # here only so Settings(.env) accepts the var without raising
    # ValidationError(extra_forbidden).
    heygen_api_key: str = ""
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
    pipeline_tier: PipelineTier = PipelineTier.FAST
    shot_planner_target_seconds: float = 1.5
    vision_judge_top_k: int = 12
    vision_judge_model: str = "gemini-3-flash-preview"
    vision_judge_on_error: Literal["fail", "fallback"] = "fallback"
    judge_review_threshold: float = 0.65
    rewrite_soft_threshold: float | None = None  # None = disabled; soft-failure rewrite gate
    # Script-aware assembly (see docs/adr/014-script-aware-assembly.md)
    enable_script_aware_rewrite: bool = False          # master toggle (default off)
    script_aware_content_threshold: float = 0.18       # floor on max(per_asset_content_scores) per segment (empirical — SigLIP sims cluster 0.12-0.22 on current library)
    script_aware_max_rewrites: int = 5                 # global budget per brief
    script_aware_judge_model: str = "gemini-2.5-flash" # Phase B only
    script_aware_judge_band: float = 0.04              # Phase B borderline band (threshold ± band); narrow because score range itself is narrow
    script_aware_max_judge_calls: int = 20             # Phase B cap on judge LLM calls per brief (cost bound for large briefs)
    enable_script_aware_judge: bool = False            # Phase B toggle (default off)
    # Dense-caption hybrid retrieval (see docs/adr/013-caption-hybrid-retrieval.md)
    enable_caption_retrieval: bool = True  # kill-switch; False → visual-only fallback
    caption_retrieval_k: int = 60  # RRF constant (Cormack et al. 2009 default)
    asset_captioner_model: str = "gemini-2.5-flash"  # model name for AssetCaptioner
    # Character consistency: when True, ingest runs InsightFace face detection
    # per scene and populates characters/asset_characters/character_face_samples.
    # First run downloads ~280MB of ONNX models to ~/.insightface/models/.
    face_detection_enabled: bool = True

    @property
    def enable_shot_planner(self) -> bool:
        """True when pipeline_tier is ALIGNED."""
        return self.pipeline_tier == PipelineTier.ALIGNED

    @property
    def enable_vision_judge(self) -> bool:
        """True when pipeline_tier is ALIGNED."""
        return self.pipeline_tier == PipelineTier.ALIGNED


settings = Settings()
