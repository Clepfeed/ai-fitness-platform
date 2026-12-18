import pytest

from app.core.config import Settings

pytestmark = pytest.mark.unit


def test_cors_origins_are_split_and_trimmed():
    settings = Settings(
        DATABASE_URL="postgresql+pg8000://user:pass@localhost:5432/db",
        JWT_SECRET_KEY="secret",
        CORS_ORIGINS="http://localhost:3000, http://127.0.0.1:3000 ,",
    )
    assert settings.cors_origins_list == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def test_cors_origins_default_is_localhost():
    settings = Settings(
        DATABASE_URL="postgresql+pg8000://user:pass@localhost:5432/db",
        JWT_SECRET_KEY="secret",
    )
    assert settings.cors_origins_list == ["http://localhost:3000"]


def test_empty_cors_origins_produces_empty_list():
    settings = Settings(
        DATABASE_URL="postgresql+pg8000://user:pass@localhost:5432/db",
        JWT_SECRET_KEY="secret",
        CORS_ORIGINS="",
    )
    assert settings.cors_origins_list == []
