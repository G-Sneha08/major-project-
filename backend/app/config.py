import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Risk-Adaptive Face-Voice Biometric Auth"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    APP_ENVIRONMENT: str = os.getenv("APP_ENVIRONMENT", "development")
    CORS_ALLOWED_ORIGINS: str = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    )
    SESSION_TTL_SECONDS: int = int(os.getenv("SESSION_TTL_SECONDS", "1800"))
    SESSION_COOKIE_NAME: str = os.getenv("SESSION_COOKIE_NAME", "biometric_session")
    CSRF_COOKIE_NAME: str = os.getenv("CSRF_COOKIE_NAME", "biometric_csrf")
    SESSION_COOKIE_SECURE: bool = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"

    # Database
    DATABASE_URL: Optional[str] = os.getenv("DATABASE_URL", None)
    MYSQL_HOST: str = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT: int = int(os.getenv("MYSQL_PORT", 3306))
    MYSQL_USER: str = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD: str = os.getenv("MYSQL_PASSWORD", "1234")
    MYSQL_DATABASE: str = os.getenv("MYSQL_DATABASE", "biometric_auth")

    # Development-only default; production requires an explicit environment key.
    AES_SECRET_KEY_HEX: str = os.getenv(
        "AES_SECRET_KEY_HEX",
        "4a72d3f9b8c1e5a27894d0e1f3a5b7c9e0d2f4a6b8c0e2d4f6a8b0c2e4f6a8b0"
    )
    
    # Biometric Thresholds
    FACE_SIMILARITY_THRESHOLD: float = float(os.getenv("FACE_SIMILARITY_THRESHOLD", "0.45"))
    # Voice biometric settings
    VOICE_SIMILARITY_THRESHOLD: float = float(os.getenv("VOICE_SIMILARITY_THRESHOLD", "0.55"))
    # Voice Processing Configurations
    VOICE_MIN_DURATION_SEC: float = float(os.getenv("VOICE_MIN_DURATION_SEC", "1.0"))
    VOICE_MAX_DURATION_SEC: float = float(os.getenv("VOICE_MAX_DURATION_SEC", "30.0"))
    VOICE_SAMPLE_RATE: int = int(os.getenv("VOICE_SAMPLE_RATE", "16000"))
    WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "tiny")
    CHALLENGE_MATCH_THRESHOLD: float = float(os.getenv("CHALLENGE_MATCH_THRESHOLD", "0.70"))
    VOICE_MODEL_DIR: str = os.getenv(
        "VOICE_MODEL_DIR",
        str(Path(__file__).resolve().parent.parent / "pretrained_models" / "speechbrain")
    )
    # Dataset path for gallery / probe validation
    DATASET_PATH: str = os.getenv("DATASET_PATH", r"C:\Users\sahit\Downloads\MSU_AVIS\MSU_AVIS")
    # Upload folder
    UPLOAD_DIR: str = str(Path(__file__).resolve().parent.parent / "uploads")
    
    @property
    def SQLALCHEMY_DATABASE_URI(self) -> str:
        return f"mysql+pymysql://{self.MYSQL_USER}:{self.MYSQL_PASSWORD}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"
    
    @property
    def SQLITE_FALLBACK_URI(self) -> str:
        db_path = Path(__file__).resolve().parent.parent / "fallback.db"
        return f"sqlite:///{db_path}"

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ALLOWED_ORIGINS.split(",") if origin.strip()]

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()


def validate_production_settings() -> None:
    if settings.APP_ENVIRONMENT.lower() != "production":
        return

    required_fields = {
        "AES_SECRET_KEY_HEX",
        "CORS_ALLOWED_ORIGINS",
        "MYSQL_HOST",
        "MYSQL_PASSWORD",
        "MYSQL_USER",
        "MYSQL_DATABASE",
    }
    missing = required_fields.difference(settings.model_fields_set)
    if missing:
        raise ValueError(
            "Production configuration must explicitly set: "
            + ", ".join(sorted(missing))
        )

    if settings.MYSQL_USER.lower() == "root" or settings.MYSQL_PASSWORD == "1234":
        raise ValueError("Production database credentials must not use development defaults.")
    if not settings.cors_origins or "*" in settings.cors_origins:
        raise ValueError("Production CORS origins must be explicitly restricted.")
    if any(not origin.lower().startswith("https://") for origin in settings.cors_origins):
        raise ValueError("Production CORS origins must use HTTPS.")

    try:
        key_bytes = bytes.fromhex(settings.AES_SECRET_KEY_HEX)
    except ValueError as error:
        raise ValueError("Production AES key must be 64 hexadecimal characters.") from error
    if len(key_bytes) != 32:
        raise ValueError("Production AES key must be 64 hexadecimal characters.")


validate_production_settings()
