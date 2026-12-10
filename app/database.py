import os
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

# VIBES_DB_PATH lets tests run against a copy instead of the real vibes.db (default unchanged).
DB_PATH = Path(os.environ.get("VIBES_DB_PATH") or Path(__file__).resolve().parent.parent / "vibes.db")

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def run_lightweight_migrations() -> None:
    """Add columns introduced after a table already existed, in place.

    There's no real migration system (see project notes), and blowing away
    vibes.db on every schema tweak would destroy the user's saved vibes. For
    the rare case of a genuinely new column on an existing table, just
    ALTER TABLE it in -- idempotent, so it's a no-op on fresh databases
    (where create_all already created the column) and on databases that
    already have it.
    """
    table_names = inspect(engine).get_table_names()

    if "recommended_songs" in table_names:
        columns = {col["name"] for col in inspect(engine).get_columns("recommended_songs")}
        if "user_rank" not in columns:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE recommended_songs ADD COLUMN user_rank INTEGER"))
        if "thumbs" not in columns:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE recommended_songs ADD COLUMN thumbs INTEGER"))

    if "vibes" in table_names:
        columns = {col["name"] for col in inspect(engine).get_columns("vibes")}
        if "popularity_fraction" not in columns:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE vibes ADD COLUMN popularity_fraction FLOAT"))
        if "source" not in columns:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE vibes ADD COLUMN source VARCHAR"))
