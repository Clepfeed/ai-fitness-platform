import pytest

pytestmark = pytest.mark.integration


def test_catalog_default_page(client):
    response = client.get("/api/exercises")
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 50
    assert response.headers["content-range"].startswith("exercises 0-49/")
    assert all(item["movement_patterns"] for item in items)


def test_catalog_search_by_title(client):
    response = client.get("/api/exercises", params={"q": "bench press", "limit": 5})
    assert response.status_code == 200
    items = response.json()
    assert items
    assert all("bench" in (item["title"] + " " + (item["desc"] or "")).lower() for item in items)


def test_catalog_search_has_no_results(client):
    response = client.get("/api/exercises", params={"q": "zzzz-no-such-exercise"})
    assert response.status_code == 200
    assert response.json() == []
    assert response.headers["content-range"] == "exercises 0-0/0"


def test_catalog_filters_by_body_part_and_equipment(client):
    response = client.get(
        "/api/exercises",
        params={"body_part": "Chest", "equipment": "Barbell", "limit": 10},
    )
    assert response.status_code == 200
    items = response.json()
    assert items
    for item in items:
        assert item["body_part"] == "Chest"
        assert item["equipment"] == "Barbell"


def test_catalog_filters_by_pattern(client):
    response = client.get(
        "/api/exercises", params={"pattern": "knee_dominant", "limit": 10}
    )
    assert response.status_code == 200
    items = response.json()
    assert items
    for item in items:
        assert "knee_dominant" in {p["pattern"] for p in item["movement_patterns"]}


def test_catalog_unknown_pattern_returns_empty(client):
    response = client.get("/api/exercises", params={"pattern": "not_a_pattern"})
    assert response.status_code == 200
    assert response.json() == []


def test_catalog_pagination_offsets(client):
    first = client.get("/api/exercises", params={"skip": 0, "limit": 5}).json()
    second = client.get("/api/exercises", params={"skip": 5, "limit": 5}).json()
    assert len(first) == 5
    assert len(second) == 5
    assert {item["id"] for item in first}.isdisjoint({item["id"] for item in second})


@pytest.mark.parametrize("limit", [0, 201])
def test_catalog_rejects_invalid_limit(client, limit):
    response = client.get("/api/exercises", params={"limit": limit})
    assert response.status_code == 422


def test_catalog_detail_and_404(client):
    items = client.get("/api/exercises", params={"limit": 1}).json()
    exercise_id = items[0]["id"]

    detail = client.get(f"/api/exercises/{exercise_id}")
    assert detail.status_code == 200
    assert detail.json()["id"] == exercise_id
    assert detail.json()["movement_patterns"]

    missing = client.get("/api/exercises/99999999")
    assert missing.status_code == 404
