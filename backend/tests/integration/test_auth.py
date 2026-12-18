import uuid

import pytest

pytestmark = pytest.mark.integration


def _unique_email() -> str:
    return f"auth_{uuid.uuid4().hex}@example.com"


def test_register_login_and_me(client):
    email = _unique_email()
    password = "secret-password"

    register = client.post(
        "/api/users/register",
        json={"name": "Auth User", "email": email, "password": password},
    )
    assert register.status_code == 200, register.text
    assert register.json()["email"] == email
    assert register.json()["role"] == "user"
    assert "password" not in register.json()

    login = client.post(
        "/api/users/login",
        data={"username": email, "password": password},
    )
    assert login.status_code == 200, login.text
    token = login.json()["access_token"]
    assert token
    assert login.json()["token_type"] == "bearer"

    me = client.get("/api/users/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200, me.text
    assert me.json()["email"] == email
    assert me.json()["name"] == "Auth User"


def test_duplicate_email_is_rejected(client):
    email = _unique_email()
    payload = {"name": "First", "email": email, "password": "secret-password"}

    assert client.post("/api/users/register", json=payload).status_code == 200
    response = client.post(
        "/api/users/register",
        json={"name": "Second", "email": email, "password": "secret-password"},
    )
    assert response.status_code == 400
    assert "уже существует" in response.json()["detail"]


def test_wrong_password_is_rejected(client):
    email = _unique_email()
    client.post(
        "/api/users/register",
        json={"name": "User", "email": email, "password": "correct-password"},
    )
    response = client.post(
        "/api/users/login",
        data={"username": email, "password": "wrong-password"},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Неверный email или пароль"


def test_unknown_user_login_is_rejected(client):
    response = client.post(
        "/api/users/login",
        data={"username": _unique_email(), "password": "whatever"},
    )
    assert response.status_code == 401


def test_me_requires_token(client):
    response = client.get("/api/users/me")
    assert response.status_code == 401


def test_me_rejects_invalid_token(client):
    response = client.get(
        "/api/users/me", headers={"Authorization": "Bearer not-a-real-token"}
    )
    assert response.status_code == 401


def test_register_validates_email(client):
    response = client.post(
        "/api/users/register",
        json={"name": "Bad", "email": "not-an-email", "password": "secret"},
    )
    assert response.status_code == 422
