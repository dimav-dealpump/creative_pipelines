from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel
    elevenlabs_model: str = "eleven_v3"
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


settings = Settings()
