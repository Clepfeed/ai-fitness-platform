"""Общие фикстуры backend-тестов.

Тесты работают только с отдельной БД, имя которой содержит ``test``.
По умолчанию берётся ``ai_fitness_test`` на том же сервере, что и рабочая БД
из ``.env``. Переопределить можно через ``TEST_DATABASE_URL``.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _read_database_url_from_env_file() -> str | None:
    env_file = BACKEND_DIR / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("DATABASE_URL="):
            return line.split("=", 1)[1].strip()
    return None


def _resolve_test_database_url() -> str | None:
    explicit = os.environ.get("TEST_DATABASE_URL")
    if explicit:
        return explicit
    base = os.environ.get("DATABASE_URL") or _read_database_url_from_env_file()
    if not base:
        return None
    return make_url(base).set(database="ai_fitness_test").render_as_string(
        hide_password=False
    )


TEST_DATABASE_URL = _resolve_test_database_url()
if TEST_DATABASE_URL:
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key")
os.environ.setdefault("CORS_ORIGINS", "http://localhost:3000")

from fastapi.testclient import TestClient  # noqa: E402

from app.core.database import engine as app_engine, get_db  # noqa: E402
from app.core.security import create_access_token, get_password_hash  # noqa: E402
from app.main import app  # noqa: E402
from app.models.models import (  # noqa: E402
    Base,
    Exercise,
    ExerciseMovementPattern,
    User,
)

def _ensure_database_exists(url: str) -> None:
    parsed = make_url(url)
    if "test" not in (parsed.database or "").lower():
        pytest.exit(
            "Тестовая БД должна содержать 'test' в имени, "
            f"получено: {parsed.database!r}",
            returncode=2,
        )

    admin_engine = create_engine(parsed.set(database="postgres"))
    try:
        with admin_engine.connect() as connection:
            connection = connection.execution_options(isolation_level="AUTOCOMMIT")
            exists = connection.execute(
                text("select 1 from pg_database where datname = :name"),
                {"name": parsed.database},
            ).scalar()
            if not exists:
                connection.execute(text(f'CREATE DATABASE "{parsed.database}"'))
    finally:
        admin_engine.dispose()


@pytest.fixture(scope="session")
def seeded_db():
    """Один раз готовит чистую тестовую БД и заливает 2909 упражнений."""
    if not TEST_DATABASE_URL:
        pytest.skip(
            "TEST_DATABASE_URL не задан; integration-тесты пропущены. "
            "См. tests/README.md."
        )

    _ensure_database_exists(TEST_DATABASE_URL)
    Base.metadata.drop_all(bind=app_engine)
    Base.metadata.create_all(bind=app_engine)

    # Скрипты используют относительный путь data/Dataset_features.csv.
    cwd = os.getcwd()
    os.chdir(BACKEND_DIR)
    try:
        import contextlib
        import io

        from scripts.seed_db import seed_settings

        with contextlib.redirect_stdout(io.StringIO()):
            seed_settings()

        from scripts.import_csv import run_import

        with contextlib.redirect_stdout(io.StringIO()):
            run_import()

        from scripts.classify_exercises import classify_all
        from app.core.database import SessionLocal

        db = SessionLocal()
        try:
            stats = classify_all(db, batch_size=512)
        finally:
            db.close()
    finally:
        os.chdir(cwd)

    assert stats["processed"] == 2909, stats
    yield


@pytest.fixture()
def db_session(seeded_db):
    """Сессия внутри транзакции: всё, что создали тесты, откатывается."""
    connection = app_engine.connect()
    transaction = connection.begin()
    TestingSessionLocal = sessionmaker(
        bind=connection,
        autocommit=False,
        autoflush=False,
        join_transaction_mode="create_savepoint",
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture()
def client(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture()
def user_factory(db_session):
    def make(
        *,
        role: str = "user",
        email: str | None = None,
        password: str = "secret-password",
        name: str = "Test User",
    ) -> User:
        user = User(
            name=name,
            email=email or f"user_{uuid.uuid4().hex}@example.com",
            role=role,
            password_hash=get_password_hash(password),
            level="Intermediate",
        )
        db_session.add(user)
        db_session.commit()
        db_session.refresh(user)
        return user

    return make


@pytest.fixture()
def auth_headers(user_factory):
    user = user_factory()
    token = create_access_token({"sub": user.email})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def admin_headers(user_factory):
    admin = user_factory(role="admin", name="Test Admin")
    token = create_access_token({"sub": admin.email})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def exercise_factory(db_session):
    def make(
        *,
        title: str | None = None,
        desc: str = "",
        body_part: str = "Chest",
        equipment: str = "Body Only",
        level: str = "Beginner",
        exercise_type: str = "Strength",
        is_compound: int = 0,
        patterns: list[tuple[str, float]] | None = None,
        features: dict | None = None,
    ) -> Exercise:
        exercise = Exercise(
            title=title or f"Test Exercise {uuid.uuid4().hex[:10]}",
            desc=desc,
            desc_source="manual" if desc else None,
            body_part=body_part,
            equipment=equipment,
            level=level,
            type=exercise_type,
            is_compound=is_compound,
            features=features or {},
        )
        db_session.add(exercise)
        db_session.flush()
        for pattern, confidence in patterns or []:
            db_session.add(
                ExerciseMovementPattern(
                    exercise_id=exercise.id,
                    pattern=pattern,
                    confidence=confidence,
                    is_verified=True,
                    model_version="test",
                )
            )
        db_session.commit()
        db_session.refresh(exercise)
        return exercise

    return make
