from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/surveillance"
    yolo_world_weights: str = "yolov8s-worldv2.pt"
    clip_model: str = "openai/clip-vit-base-patch32"
    device: str = "auto"
    frame_stride: int = 5
    max_video_mb: int = 250
    max_frames: int = 3000
    clip_threshold: float = 0.22
    yolo_confidence: float = 0.15
    app_env: str = "development"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
# Render provides postgres:// or postgresql:// URLs; SQLAlchemy uses psycopg v3 here.
if settings.database_url.startswith("postgres://"):
    settings.database_url = settings.database_url.replace("postgres://", "postgresql+psycopg://", 1)
elif settings.database_url.startswith("postgresql://") and "+psycopg" not in settings.database_url:
    settings.database_url = settings.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
