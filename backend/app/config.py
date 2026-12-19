"""Runtime configuration for the TrackSight API."""

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Application settings loaded from defaults suitable for local CPU inference."""

    app_name: str = "TrackSight"
    api_prefix: str = "/api"
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3001",
        ]
    )
    default_confidence: float = 0.45
    default_iou: float = 0.30
    default_max_age: int = 12
    default_min_hits: int = 2
    jpeg_quality: int = 90
    max_upload_frames: int = 48
    max_upload_bytes: int = 12 * 1024 * 1024


settings = Settings()
