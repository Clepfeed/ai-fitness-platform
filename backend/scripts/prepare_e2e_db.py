"""Пересоздаёт e2e-базу, применяет миграции и заливает данные.

Пример:

    $env:DATABASE_URL = "postgresql+pg8000://user:password@localhost:5432/ai_fitness_e2e"
    python scripts/prepare_e2e_db.py
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _recreate_database(url: str) -> None:
    parsed = make_url(url)
    database = parsed.database or ""
    if "e2e" not in database.lower() and "test" not in database.lower():
        raise SystemExit(
            "Отказ: e2e-база должна содержать 'e2e' или 'test' в имени, "
            f"получено {database!r}"
        )

    admin_engine = create_engine(parsed.set(database="postgres"))
    try:
        with admin_engine.connect() as connection:
            connection = connection.execution_options(isolation_level="AUTOCOMMIT")
            connection.execute(
                text(
                    "select pg_terminate_backend(pid) from pg_stat_activity "
                    "where datname = :name and pid <> pg_backend_pid()"
                ),
                {"name": database},
            )
            connection.execute(text(f'DROP DATABASE IF EXISTS "{database}"'))
            connection.execute(text(f'CREATE DATABASE "{database}"'))
    finally:
        admin_engine.dispose()


def main() -> int:
    url = os.environ.get("DATABASE_URL") or os.environ.get("E2E_DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL или E2E_DATABASE_URL не задан")

    _recreate_database(url)
    os.environ["DATABASE_URL"] = url
    os.environ.setdefault("JWT_SECRET_KEY", "e2e-secret")
    os.environ.setdefault("CORS_ORIGINS", "http://127.0.0.1:3000,http://localhost:3000")

    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=BACKEND_DIR,
        env=os.environ.copy(),
        check=True,
    )

    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    from app.core.database import SessionLocal
    from app.core.security import get_password_hash
    from app.models.models import User
    from scripts.classify_exercises import classify_all
    from scripts.import_csv import run_import
    from scripts.seed_db import seed_settings

    cwd = os.getcwd()
    os.chdir(BACKEND_DIR)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            seed_settings()
            run_import()
    finally:
        os.chdir(cwd)

    db = SessionLocal()
    try:
        stats = classify_all(db, batch_size=512)
        admin = db.query(User).filter(User.email == "admin@example.com").first()
        if admin is None:
            db.add(
                User(
                    name="E2E Admin",
                    email="admin@example.com",
                    password_hash=get_password_hash("admin-password"),
                    role="admin",
                    level="Intermediate",
                )
            )
            db.commit()
    finally:
        db.close()

    print(
        f"E2E DB ready: {stats['processed']} exercises, "
        f"{stats['patterns']} patterns; admin@example.com / admin-password"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
