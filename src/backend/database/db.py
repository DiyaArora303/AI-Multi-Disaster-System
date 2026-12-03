# src/backend/database/db.py

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

DB_URL = os.getenv("DATABASE_URL", "").strip()
if not DB_URL:
    raise RuntimeError(
        "Missing required environment variable: DATABASE_URL. "
        "Set DATABASE_URL in your environment or .env file."
    )

engine = create_engine(DB_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Dependency to yield a new database session for each request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
