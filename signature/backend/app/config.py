from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    environment: str = "development"
    api_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173"
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_jwt_audience: str = "authenticated"
    dev_auth_bypass: bool = True
    model_path: str = str(Path(__file__).parents[2] / "best_triplet_model.pt")
    model_version: str = "1.0.0"
    accept_threshold: float = 0.89712
    reject_threshold: float = 1.09648
    inference_concurrency: int = 1
    max_image_bytes: int = 5 * 1024 * 1024
    max_zip_bytes: int = 50 * 1024 * 1024

    @property
    def origins(self) -> list[str]:
        return [value.strip() for value in self.cors_origins.split(",") if value.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
