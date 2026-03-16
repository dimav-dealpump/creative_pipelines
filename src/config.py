from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    elevenlabs_api_key: str = ""
    openai_api_key: str = ""
    database_url: str = "sqlite:///./creative_pipeline.db"


settings = Settings()
