import pytest

pytestmark = pytest.mark.integration

ADMIN_ENDPOINTS = [
    "/api/admin/difficulty-words",
    "/api/admin/injuries",
    "/api/admin/settings",
    "/api/admin/users",
    "/api/admin/exercises",
]


@pytest.mark.parametrize("path", ADMIN_ENDPOINTS)
def test_admin_endpoints_require_token(client, path):
    response = client.get(path)
    assert response.status_code == 401


@pytest.mark.parametrize("path", ADMIN_ENDPOINTS)
def test_admin_endpoints_forbid_regular_user(client, auth_headers, path):
    response = client.get(path, headers=auth_headers)
    assert response.status_code == 403


@pytest.mark.parametrize("path", ADMIN_ENDPOINTS)
def test_admin_endpoints_allow_admin(client, admin_headers, path):
    response = client.get(path, headers=admin_headers)
    assert response.status_code == 200, response.text
    assert "content-range" in response.headers


def test_admin_user_can_read_own_profile(client, admin_headers):
    response = client.get("/api/users/me", headers=admin_headers)
    assert response.status_code == 200
    assert response.json()["role"] == "admin"
