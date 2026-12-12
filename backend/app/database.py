import logging
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from app.config import settings

logger = logging.getLogger(__name__)

def _create_configured_engine():
    if settings.DATABASE_URL:
        connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
        logger.info("Using explicit DATABASE_URL override (isolated from default MySQL/fallback DB).")
        return create_engine(settings.DATABASE_URL, connect_args=connect_args)

    # Try connecting to MySQL; if not reachable, use SQLite fallback
    try:
        candidate = create_engine(
            settings.SQLALCHEMY_DATABASE_URI,
            pool_pre_ping=True,
            pool_recycle=3600
        )
        # Test connection
        with candidate.connect():
            logger.info("Successfully connected to MySQL database: %s", settings.MYSQL_DATABASE)
        return candidate
    except Exception:
        if settings.APP_ENVIRONMENT.lower() == "production":
            raise RuntimeError("Configured database is unavailable; refusing the development fallback.") from None
        logger.warning("Database connection failed; using the development SQLite fallback.")
        return create_engine(
            settings.SQLITE_FALLBACK_URI,
            connect_args={"check_same_thread": False}
        )


engine = _create_configured_engine()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
