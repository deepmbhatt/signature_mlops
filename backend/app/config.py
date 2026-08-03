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
    model_architecture: str = "resnet18_siamese_triplet"
    accept_threshold: float = 0.89712
    reject_threshold: float = 1.09648
    adaptive_threshold_enabled: bool = True
    adaptive_shadow_mode: bool = True
    adaptive_minimum_references: int = 3
    adaptive_shrinkage_c: float = 10.0
    adaptive_mad_multiplier: float = 3.0
    adaptive_false_accept_weight: float = 0.7
    adaptive_minimum_accept_ratio: float = 0.65
    adaptive_maximum_accept_ratio: float = 1.15
    adaptive_maximum_reject_ratio: float = 1.15
    inference_concurrency: int = 1
    max_image_bytes: int = 5 * 1024 * 1024
    max_zip_bytes: int = 50 * 1024 * 1024

    @property
    def origins(self) -> list[str]:
        return [value.strip() for value in self.cors_origins.split(",") if value.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
