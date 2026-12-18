"""Интеграционные тесты Этапа 5: БД + FastAPI + TemplateEngine."""

from __future__ import annotations

import time
import uuid

import pytest
from fastapi.testclient import TestClient

from app.core.database import SessionLocal
from app.core.security import create_access_token, get_password_hash
from app.main import app
from app.models.models import Exercise, User


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def admin_headers():
    email = f"__test_admin_{uuid.uuid4().hex}@example.com"
    db = SessionLocal()
    try:
        user = User(
            name="Integration Admin",
            email=email,
            role="admin",
            password_hash=get_password_hash("test-password"),
            level="Intermediate",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        user_id = user.id
    finally:
        db.close()

    token = create_access_token({"sub": email})
    yield {"Authorization": f"Bearer {token}"}

    # Каскадно удалит историю тренировок и workout_items этого тестового юзера.
    cleanup_db = SessionLocal()
    try:
        cleanup_db.query(User).filter(User.id == user_id).delete()
        cleanup_db.commit()
    finally:
        cleanup_db.close()


def _assert_ok(response):
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload.get("error") is False, payload
    return payload


def test_form_data_exposes_14_patterns(client):
    response = client.get("/api/workouts/form-data")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["movement_patterns"]) == 14
    ids = {item["id"] for item in payload["movement_patterns"]}
    assert "knee_dominant" in ids
    assert "mobility_stretch" in ids
    assert all(item["label_ru"] for item in payload["movement_patterns"])


def test_create_exercise_autoclassification_and_latency(client, admin_headers):
    title = f"__it_barbell_bench_{uuid.uuid4().hex[:8]}"
    payload = {
        "title": title,
        "desc": (
            "Lie on a flat bench, grip the barbell slightly wider than "
            "shoulder width and press it upward until the arms are extended."
        ),
        "body_part": "Chest",
        "equipment": "Barbell",
        "level": "Beginner",
        "type": "Strength",
        "is_compound": 1,
    }

    started = time.perf_counter()
    response = client.post("/api/admin/exercises", json=payload, headers=admin_headers)
    elapsed = time.perf_counter() - started

    assert response.status_code == 201, response.text
    created = response.json()
    exercise_id = created["id"]
    try:
        assert created["desc_source"] == "manual"
        patterns = created["movement_patterns"]
        assert patterns, "Автоклассификация не вернула ни одного паттерна"
        codes = {item["pattern"] for item in patterns}
        assert "horizontal_push" in codes
        assert all(0.0 <= item["confidence"] <= 1.0 for item in patterns)
        assert all(item["is_verified"] is False for item in patterns)

        # Классификация + запись в БД должны укладываться в интерактивный бюджет.
        assert elapsed < 3.0, f"POST /api/admin/exercises слишком медленный: {elapsed:.3f}s"

        # Каталог и фильтр по паттерну видят новое упражнение.
        search = client.get(
            "/api/exercises",
            params={"q": title, "pattern": "horizontal_push", "limit": 10},
        )
        assert search.status_code == 200, search.text
        found = search.json()
        assert any(item["id"] == exercise_id for item in found)
        assert search.headers["content-range"].startswith("exercises ")

        detail = client.get(f"/api/exercises/{exercise_id}")
        assert detail.status_code == 200
        detail_payload = detail.json()
        assert detail_payload["title"] == title
        assert detail_payload["desc_source"] == "manual"
        assert detail_payload["movement_patterns"]

        # Админский список поддерживает фильтр по паттерну.
        admin_list = client.get(
            "/api/admin/exercises",
            params={"filter": '{"pattern":"horizontal_push"}', "range": "[0,5]"},
            headers=admin_headers,
        )
        assert admin_list.status_code == 200, admin_list.text
        assert admin_list.headers["content-range"].startswith("exercises ")
        for item in admin_list.json():
            codes = {p["pattern"] for p in item["movement_patterns"]}
            assert "horizontal_push" in codes
    finally:
        cleanup = SessionLocal()
        try:
            cleanup.query(Exercise).filter(Exercise.id == exercise_id).delete()
            cleanup.commit()
        finally:
            cleanup.close()


def test_manual_patterns_and_reclassify(client, admin_headers):
    title = f"__it_manual_patterns_{uuid.uuid4().hex[:8]}"
    response = client.post(
        "/api/admin/exercises",
        json={
            "title": title,
            "desc": "Stand tall and slowly rotate the torso with a medicine ball.",
            "body_part": "Abdominals",
            "equipment": "Medicine Ball",
            "level": "Beginner",
            "type": "Strength",
            "is_compound": 0,
        },
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text
    exercise_id = response.json()["id"]
    try:
        manual = client.put(
            f"/api/admin/exercises/{exercise_id}/patterns",
            json={
                "patterns": [
                    {"pattern": "rotation_spiral", "confidence": 1.0},
                    {"pattern": "core_anti_movement", "confidence": 0.8},
                ]
            },
            headers=admin_headers,
        )
        assert manual.status_code == 200, manual.text
        manual_patterns = manual.json()["movement_patterns"]
        assert {p["pattern"] for p in manual_patterns} == {
            "rotation_spiral",
            "core_anti_movement",
        }
        assert all(p["is_verified"] is True for p in manual_patterns)

        reclassified = client.post(
            f"/api/admin/exercises/{exercise_id}/reclassify",
            headers=admin_headers,
        )
        assert reclassified.status_code == 200, reclassified.text
        model_patterns = reclassified.json()["movement_patterns"]
        assert model_patterns
        assert all(p["is_verified"] is False for p in model_patterns)
    finally:
        cleanup = SessionLocal()
        try:
            cleanup.query(Exercise).filter(Exercise.id == exercise_id).delete()
            cleanup.commit()
        finally:
            cleanup.close()


def test_catalog_filter_knee_dominant(client):
    response = client.get(
        "/api/exercises", params={"pattern": "knee_dominant", "limit": 10}
    )
    assert response.status_code == 200, response.text
    items = response.json()
    assert len(items) == 10
    assert response.headers["content-range"].startswith("exercises ")
    for item in items:
        codes = {p["pattern"] for p in item["movement_patterns"]}
        assert "knee_dominant" in codes

    detail = client.get(f"/api/exercises/{items[0]['id']}")
    assert detail.status_code == 200
    assert detail.json()["movement_patterns"]

    not_found = client.get("/api/exercises/99999999")
    assert not_found.status_code == 404


def test_workout_generation_with_and_without_pattern_balance(client, admin_headers):
    base_request = {
        "target_muscles": ["Chest", "Middle Back"],
        "duration": 60,
        "user_level_str": "Intermediate",
        "equipment": [],
        "injuries": [],
    }
    preferred = ["horizontal_pull", "vertical_pull", "core_anti_movement"]

    started = time.perf_counter()
    baseline = _assert_ok(
        client.post("/api/workouts/generate", json=base_request, headers=admin_headers)
    )
    elapsed = time.perf_counter() - started

    with_preferences = _assert_ok(
        client.post(
            "/api/workouts/generate",
            json={**base_request, "preferred_patterns": preferred},
            headers=admin_headers,
        )
    )

    baseline_plan = baseline["plan"]
    preferred_plan = with_preferences["plan"]
    assert baseline_plan and preferred_plan
    assert elapsed < 5.0, f"Генерация тренировки слишком медленная: {elapsed:.3f}s"

    baseline_titles = [item["title"] for item in baseline_plan]
    preferred_titles = [item["title"] for item in preferred_plan]
    assert baseline_titles != preferred_titles, (
        "preferred_patterns не изменили план тренировки"
    )

    def count_preferred(plan):
        return sum(
            1
            for item in plan
            for pattern in item["movement_patterns"]
            if pattern["pattern"] in preferred
        )

    assert count_preferred(preferred_plan) >= count_preferred(baseline_plan)
    assert count_preferred(preferred_plan) > 0

    # Все упражнения несут паттерны; в заминке — растяжка/мобильность.
    for item in baseline_plan + preferred_plan:
        assert item["movement_patterns"]
    for item in with_preferences["cooldown"]:
        codes = {p["pattern"] for p in item["movement_patterns"]}
        assert item["type"] == "Stretching" or "mobility_stretch" in codes
