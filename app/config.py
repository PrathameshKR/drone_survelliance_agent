from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/surveillance"

    # Render calls the GPU-hosted inference API. No PyTorch/Ultralytics/Transformers
    # packages or model weights are required in the Render container.
    inference_api_url: str = ""
    inference_api_key: str = ""
    inference_timeout_seconds: float = 180.0

    # Sample one frame every N seconds. The assignment deployment defaults to 1 FPS.
    frame_interval_seconds: float = 1.0
    max_video_mb: int = 250
    max_frames: int = 3000
    clip_threshold: float = 0.22
    app_env: str = "development"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

# Render may provide postgres:// or postgresql:// URLs; SQLAlchemy uses psycopg v3.
if settings.database_url.startswith("postgres://"):
    settings.database_url = settings.database_url.replace(
        "postgres://", "postgresql+psycopg://", 1
    )
elif settings.database_url.startswith("postgresql://") and "+psycopg" not in settings.database_url:
    settings.database_url = settings.database_url.replace(
        "postgresql://", "postgresql+psycopg://", 1
    )
