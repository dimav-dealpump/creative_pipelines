from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel
    openai_api_key: str = ""
    gemini_api_key: str = ""
    llm_provider: str = "gemini"  # "gemini" or "openai"
    llm_model: str = ""  # empty = use provider default
    database_url: str = "postgresql://localhost:5432/creative_pipeline"
    assets_dir: str = "./assets"


settings = Settings()
