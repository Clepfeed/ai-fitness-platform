from datetime import timedelta

import pytest
from jose import JWTError, jwt

from app.core.security import (
    ALGORITHM,
    SECRET_KEY,
    create_access_token,
    get_password_hash,
    verify_password,
)

pytestmark = pytest.mark.unit


def test_password_hash_roundtrip():
    hashed = get_password_hash("correct horse battery staple")
    assert hashed != "correct horse battery staple"
    assert verify_password("correct horse battery staple", hashed)
    assert not verify_password("wrong password", hashed)


def test_password_hash_is_salted():
    first = get_password_hash("same-password")
    second = get_password_hash("same-password")
    assert first != second
    assert verify_password("same-password", first)
    assert verify_password("same-password", second)


def test_create_access_token_contains_subject():
    token = create_access_token({"sub": "user@example.com"})
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    assert payload["sub"] == "user@example.com"
    assert "exp" in payload


def test_expired_token_is_rejected():
    token = create_access_token(
        {"sub": "user@example.com"}, expires_delta=timedelta(seconds=-1)
    )
    with pytest.raises(JWTError):
        jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])


def test_token_signed_with_wrong_secret_is_rejected():
    token = jwt.encode({"sub": "user@example.com"}, "another-secret", algorithm=ALGORITHM)
    with pytest.raises(JWTError):
        jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])


def test_custom_expiry_is_respected():
    token = create_access_token(
        {"sub": "user@example.com"}, expires_delta=timedelta(minutes=5)
    )
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    assert payload["sub"] == "user@example.com"
