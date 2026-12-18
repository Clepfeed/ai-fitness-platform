import pytest

pytestmark = pytest.mark.integration

BASE_REQUEST = {
    "target_muscles": ["Chest"],
    "duration": 60,
    "user_level_str": "Intermediate",
    "equipment": [],
    "injuries": [],
}


def test_form_data_contains_patterns_and_filters_body_only(client):
    response = client.get("/api/workouts/form-data")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["movement_patterns"]) == 14
    assert "Body Only" not in payload["equipment"]
    assert payload["muscles"]
    assert payload["injuries"]


def test_generate_requires_authentication(client):
    response = client.post("/api/workouts/generate", json=BASE_REQUEST)
    assert response.status_code == 401


def test_generate_validates_empty_muscles(client, auth_headers):
    response = client.post(
        "/api/workouts/generate",
        json={**BASE_REQUEST, "target_muscles": []},
        headers=auth_headers,
    )
    assert response.status_code == 422


def test_generate_rejects_unknown_muscle(client, auth_headers):
    response = client.post(
        "/api/workouts/generate",
        json={**BASE_REQUEST, "target_muscles": ["NotAMuscle"]},
        headers=auth_headers,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["error"] is True
    assert "Неизвестные группы мышц" in payload["message"]


def test_generate_rejects_too_many_muscles_for_short_duration(client, auth_headers):
    response = client.post(
        "/api/workouts/generate",
        json={
            **BASE_REQUEST,
            "duration": 30,
            "target_muscles": ["Chest", "Middle Back", "Quadriceps", "Abdominals"],
        },
        headers=auth_headers,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["error"] is True
    assert "слишком короткое" in payload["message"]


def test_generate_returns_plan_and_saves_history(client, auth_headers):
    response = client.post(
        "/api/workouts/generate", json=BASE_REQUEST, headers=auth_headers
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["error"] is False
    assert payload["plan"]
    assert payload["cooldown"]
    assert all(item["movement_patterns"] for item in payload["plan"])

    history = client.get("/api/workouts/history", headers=auth_headers)
    assert history.status_code == 200
    items = history.json()
    assert len(items) == 1
    assert items[0]["duration"] == 60
    assert items[0]["muscles"] == ["Chest"]
    assert items[0]["exercises_count"] == len(payload["plan"])
    assert items[0]["exercises"][0]["skipped"] is False


def test_generate_with_preferred_patterns(client, auth_headers):
    baseline = client.post(
        "/api/workouts/generate", json=BASE_REQUEST, headers=auth_headers
    ).json()
    preferred = client.post(
        "/api/workouts/generate",
        json={**BASE_REQUEST, "preferred_patterns": ["horizontal_push"]},
        headers=auth_headers,
    ).json()

    assert baseline["error"] is False
    assert preferred["error"] is False

    def preferred_hits(plan):
        return sum(
            1
            for item in plan
            for pattern in item["movement_patterns"]
            if pattern["pattern"] == "horizontal_push"
        )

    assert preferred_hits(preferred["plan"]) >= preferred_hits(baseline["plan"])
    assert preferred_hits(preferred["plan"]) > 0


def test_history_is_isolated_between_users(client, auth_headers, user_factory):
    client.post("/api/workouts/generate", json=BASE_REQUEST, headers=auth_headers)

    other = user_factory()
    from app.core.security import create_access_token

    other_headers = {
        "Authorization": f"Bearer {create_access_token({'sub': other.email})}"
    }
    response = client.get("/api/workouts/history", headers=other_headers)
    assert response.status_code == 200
    assert response.json() == []


def test_feedback_skip_and_rating_roundtrip(client, auth_headers):
    generated = client.post(
        "/api/workouts/generate", json=BASE_REQUEST, headers=auth_headers
    ).json()
    first_item = generated["plan"][0]
    item_id = first_item["id"]

    skipped = client.post(
        "/api/workouts/feedback",
        json={"workout_item_id": item_id, "rating": -1, "difficulty": "SKIPPED"},
        headers=auth_headers,
    )
    assert skipped.status_code == 200

    def history_exercise(title):
        history = client.get("/api/workouts/history", headers=auth_headers).json()
        return next(
            exercise
            for exercise in history[0]["exercises"]
            if exercise["title"] == title
        )

    assert history_exercise(first_item["title"])["skipped"] is True

    rated = client.post(
        "/api/workouts/feedback",
        json={"workout_item_id": item_id, "rating": 7, "difficulty": "Оценено"},
        headers=auth_headers,
    )
    assert rated.status_code == 200
    assert history_exercise(first_item["title"])["skipped"] is False


def test_feedback_rejects_foreign_workout_item(client, auth_headers, user_factory):
    generated = client.post(
        "/api/workouts/generate", json=BASE_REQUEST, headers=auth_headers
    ).json()
    item_id = generated["plan"][0]["id"]

    other = user_factory()
    from app.core.security import create_access_token

    other_headers = {
        "Authorization": f"Bearer {create_access_token({'sub': other.email})}"
    }
    response = client.post(
        "/api/workouts/feedback",
        json={"workout_item_id": item_id, "rating": 5},
        headers=other_headers,
    )
    assert response.status_code == 404


def test_feedback_404_for_unknown_item(client, auth_headers):
    response = client.post(
        "/api/workouts/feedback",
        json={"workout_item_id": 99999999, "rating": 5},
        headers=auth_headers,
    )
    assert response.status_code == 404


def test_feedback_validates_rating(client, auth_headers):
    generated = client.post(
        "/api/workouts/generate", json=BASE_REQUEST, headers=auth_headers
    ).json()
    item_id = generated["plan"][0]["id"]

    response = client.post(
        "/api/workouts/feedback",
        json={"workout_item_id": item_id, "rating": 11},
        headers=auth_headers,
    )
    assert response.status_code == 422
