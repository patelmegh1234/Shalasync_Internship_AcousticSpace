"""Application configuration and immutable SLO/security bounds for AcousticSpace."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables with safe defaults."""

    model_config = SettingsConfigDict(
        env_prefix="ACOUSTICSPACE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AcousticSpace Forensics API"
    app_version: str = "1.0.0"
    environment: str = "production"
    debug: bool = False

    # Paths
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    artifacts_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "artifacts")
    samples_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "samples")
    database_url: str = "sqlite:///./acousticspace_forensics.db"

    # Strict upload & audio safety guards
    max_file_bytes: int = 25 * 1024 * 1024  # 25 MB hard ceiling
    max_audio_duration_sec: float = 120.0
    min_audio_duration_sec: float = 0.5
    max_batch_files: int = 8
    target_sample_rate: int = 16000

    # Inference & calibration
    decision_threshold: float = 0.50
    suspicious_threshold: float = 0.35
    window_sec: float = 1.5
    hop_sec: float = 1.25
    onnx_intra_op_threads: int = 2

    # Security & networking
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
        ]
    )
    api_key_enabled: bool = False
    api_key: str = ""
    rate_limit_analyze: str = "30/minute"
    rate_limit_batch: str = "10/minute"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
