import uuid

import pytest

pytestmark = pytest.mark.integration


def unique(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# ================= DIFFICULTY WORDS =================
def test_difficulty_word_crud(client, admin_headers):
    word = unique("word")

    created = client.post(
        "/api/admin/difficulty-words",
        json={"word": word, "difficulty_mod": 0.7},
        headers=admin_headers,
    )
    assert created.status_code == 200, created.text
    word_id = created.json()["id"]

    duplicate = client.post(
        "/api/admin/difficulty-words",
        json={"word": word, "difficulty_mod": 0.1},
        headers=admin_headers,
    )
    assert duplicate.status_code == 400

    fetched = client.get(f"/api/admin/difficulty-words/{word_id}", headers=admin_headers)
    assert fetched.status_code == 200
    assert fetched.json()["word"] == word

    updated = client.put(
        f"/api/admin/difficulty-words/{word_id}",
        json={"word": word + "_updated", "difficulty_mod": 1.2},
        headers=admin_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["difficulty_mod"] == 1.2

    deleted = client.delete(
        f"/api/admin/difficulty-words/{word_id}", headers=admin_headers
    )
    assert deleted.status_code == 200
    assert client.get(
        f"/api/admin/difficulty-words/{word_id}", headers=admin_headers
    ).status_code == 404


def test_difficulty_words_pagination_and_search(client, admin_headers):
    response = client.get(
        "/api/admin/difficulty-words",
        params={"range": "[0,2]", "filter": '{"q":"plyo"}'},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.headers["content-range"].startswith("words ")
    assert all("plyo" in item["word"].lower() for item in response.json())


def test_difficulty_word_404s(client, admin_headers):
    assert client.get("/api/admin/difficulty-words/999999", headers=admin_headers).status_code == 404
    assert client.put(
        "/api/admin/difficulty-words/999999",
        json={"word": "x", "difficulty_mod": 1},
        headers=admin_headers,
    ).status_code == 404
    assert client.delete("/api/admin/difficulty-words/999999", headers=admin_headers).status_code == 404


# ================= INJURIES =================
def test_injury_crud(client, admin_headers):
    name = unique("Injury")
    created = client.post(
        "/api/admin/injuries",
        json={"name": name, "word": "Knee_Load"},
        headers=admin_headers,
    )
    assert created.status_code == 200, created.text
    injury_id = created.json()["id"]

    fetched = client.get(f"/api/admin/injuries/{injury_id}", headers=admin_headers)
    assert fetched.status_code == 200
    assert fetched.json()["name"] == name

    updated = client.put(
        f"/api/admin/injuries/{injury_id}",
        json={"name": name + "_updated", "word": "Spine_Load"},
        headers=admin_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["word"] == "Spine_Load"

    assert client.delete(f"/api/admin/injuries/{injury_id}", headers=admin_headers).status_code == 200
    assert client.get(f"/api/admin/injuries/{injury_id}", headers=admin_headers).status_code == 404


def test_injury_search(client, admin_headers):
    response = client.get(
        "/api/admin/injuries",
        params={"filter": '{"q":"Knee"}'},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.json()
    assert all("knee" in (item["name"] + item["word"]).lower() for item in response.json())


# ================= SYSTEM SETTINGS =================
def test_system_settings_active_is_exclusive(client, admin_headers):
    first = client.post(
        "/api/admin/settings",
        json={
            "name": unique("Settings A"),
            "weight_body": 0.5,
            "weight_equip": 0.2,
            "weight_level": 0.3,
            "is_active": True,
        },
        headers=admin_headers,
    )
    assert first.status_code == 200, first.text
    first_id = first.json()["id"]

    second = client.post(
        "/api/admin/settings",
        json={
            "name": unique("Settings B"),
            "weight_body": 0.9,
            "weight_equip": 0.1,
            "weight_level": 0.1,
            "is_active": True,
        },
        headers=admin_headers,
    )
    assert second.status_code == 200
    second_id = second.json()["id"]

    assert client.get(f"/api/admin/settings/{first_id}", headers=admin_headers).json()["is_active"] is False
    assert client.get(f"/api/admin/settings/{second_id}", headers=admin_headers).json()["is_active"] is True


def test_system_settings_update_and_delete(client, admin_headers):
    created = client.post(
        "/api/admin/settings",
        json={
            "name": unique("Settings"),
            "weight_body": 0.5,
            "weight_equip": 0.2,
            "weight_level": 0.3,
            "is_active": False,
        },
        headers=admin_headers,
    )
    setting_id = created.json()["id"]

    updated = client.put(
        f"/api/admin/settings/{setting_id}",
        json={
            "name": "Updated settings",
            "weight_body": 0.4,
            "weight_equip": 0.4,
            "weight_level": 0.4,
            "is_active": True,
        },
        headers=admin_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["weight_body"] == 0.4
    assert updated.json()["is_active"] is True

    assert client.delete(f"/api/admin/settings/{setting_id}", headers=admin_headers).status_code == 200
    assert client.get(f"/api/admin/settings/{setting_id}", headers=admin_headers).status_code == 404


# ================= USERS =================
def test_admin_user_crud(client, admin_headers):
    email = f"{unique('admin_user')}@example.com"

    created = client.post(
        "/api/admin/users",
        json={"name": "Managed User", "email": email, "password": "secret-password"},
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    user_id = created.json()["id"]
    assert created.json()["role"] == "user"

    duplicate = client.post(
        "/api/admin/users",
        json={"name": "Duplicate", "email": email, "password": "secret-password"},
        headers=admin_headers,
    )
    assert duplicate.status_code == 400

    fetched = client.get(f"/api/admin/users/{user_id}", headers=admin_headers)
    assert fetched.status_code == 200

    promoted = client.put(
        f"/api/admin/users/{user_id}",
        json={"role": "admin", "name": "Promoted User"},
        headers=admin_headers,
    )
    assert promoted.status_code == 200
    assert promoted.json()["role"] == "admin"
    assert promoted.json()["name"] == "Promoted User"


def test_admin_user_email_conflict_on_update(client, admin_headers):
    first = client.post(
        "/api/admin/users",
        json={
            "name": "First",
            "email": f"{unique('first')}@example.com",
            "password": "secret-password",
        },
        headers=admin_headers,
    ).json()
    second = client.post(
        "/api/admin/users",
        json={
            "name": "Second",
            "email": f"{unique('second')}@example.com",
            "password": "secret-password",
        },
        headers=admin_headers,
    ).json()

    response = client.put(
        f"/api/admin/users/{second['id']}",
        json={"email": first["email"]},
        headers=admin_headers,
    )
    assert response.status_code == 400


# ================= EXERCISES =================
def test_admin_exercise_create_update_and_patterns(client, admin_headers):
    title = unique("Test Bench Press")
    created = client.post(
        "/api/admin/exercises",
        json={
            "title": title,
            "desc": "Lie on a bench and press a barbell upward.",
            "body_part": "Chest",
            "equipment": "Barbell",
            "level": "Beginner",
            "type": "Strength",
            "is_compound": 1,
        },
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    exercise = created.json()
    exercise_id = exercise["id"]
    assert exercise["desc_source"] == "manual"
    assert exercise["movement_patterns"]

    updated = client.put(
        f"/api/admin/exercises/{exercise_id}",
        json={"level": "Intermediate", "desc": "Updated description."},
        headers=admin_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["level"] == "Intermediate"
    assert updated.json()["desc"] == "Updated description."

    manual = client.put(
        f"/api/admin/exercises/{exercise_id}/patterns",
        json={
            "patterns": [
                {"pattern": "horizontal_push", "confidence": 1.0},
                {"pattern": "core_anti_movement", "confidence": 0.6},
            ]
        },
        headers=admin_headers,
    )
    assert manual.status_code == 200
    assert {p["pattern"] for p in manual.json()["movement_patterns"]} == {
        "horizontal_push",
        "core_anti_movement",
    }
    assert all(p["is_verified"] is True for p in manual.json()["movement_patterns"])

    unknown = client.put(
        f"/api/admin/exercises/{exercise_id}/patterns",
        json={"patterns": [{"pattern": "not_a_pattern", "confidence": 1.0}]},
        headers=admin_headers,
    )
    assert unknown.status_code == 400

    reclassified = client.post(
        f"/api/admin/exercises/{exercise_id}/reclassify", headers=admin_headers
    )
    assert reclassified.status_code == 200
    assert reclassified.json()["movement_patterns"]
    assert all(p["is_verified"] is False for p in reclassified.json()["movement_patterns"])


def test_admin_exercise_filter_by_pattern(client, admin_headers):
    response = client.get(
        "/api/admin/exercises",
        params={"filter": '{"pattern":"knee_dominant"}', "range": "[0,4]"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.headers["content-range"].startswith("exercises ")
    for item in response.json():
        assert "knee_dominant" in {p["pattern"] for p in item["movement_patterns"]}


def test_admin_exercise_search_by_title(client, admin_headers):
    response = client.get(
        "/api/admin/exercises",
        params={"filter": '{"q":"bench press"}', "range": "[0,4]"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    items = response.json()
    assert items
    assert all("bench press" in item["title"].lower() for item in items)


def test_admin_exercise_404s(client, admin_headers):
    assert client.get("/api/admin/exercises/99999999", headers=admin_headers).status_code == 404
    assert client.put(
        "/api/admin/exercises/99999999", json={"level": "Expert"}, headers=admin_headers
    ).status_code == 404
