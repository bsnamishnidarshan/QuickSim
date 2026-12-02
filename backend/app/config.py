from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "QuickSim API"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"

    # Persistence & Queue
    database_url: str = Field(
        default="sqlite+aiosqlite:///./quicksim.db",
        description="Async SQLAlchemy database URL",
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        description="Redis URL for Streams job queue and Pub/Sub progress events",
    )
    use_local_worker_fallback: bool = Field(
        default=True,
        description="Run in-process asyncio worker when Redis is unreachable",
    )

    # MLflow & Artifacts
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    mlflow_experiment_name: str = Field(default="quicksim-sla-surrogate")
    model_dir: Path = Field(default=Path("artifacts/models"))
    benchmark_artifact_path: Path = Field(default=Path("artifacts/benchmarks.json"))

    # Simulation Defaults
    default_seed: int = Field(default=42, ge=0)
    sla_threshold_min: float = Field(default=15.0, gt=1.0, le=60.0)
    sim_chunk_size: int = Field(default=10_000, ge=500, le=50_000)

    # CORS
    cors_origins: list[str] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000", "*"]
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
