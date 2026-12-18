import pandas as pd
import pytest
from pydantic import ValidationError

from app.api.utils import _parse_filter, _parse_range, _parse_sort
from app.models.models import Exercise
from app.schemas.workout import FeedbackCreate, GenerateWorkoutRequest
from app.services.filters import SafetyFilter
from app.services.recommender import RecommenderSystem
from app.services.template_engine import TemplateEngine


def test_parse_range():
    assert _parse_range("[0,24]") == (0, 25)
    assert _parse_range("[5,9]") == (5, 5)
    assert _parse_range(None) == (0, 50)
    assert _parse_range("bad") == (0, 50)


def test_parse_sort():
    assert _parse_sort('["id","DESC"]', Exercise) == ("id", "desc")
    assert _parse_sort('["title","ASC"]', Exercise) == ("title", "asc")
    assert _parse_sort('["not_a_column","ASC"]', Exercise) == ("id", "asc")


def test_parse_filter():
    assert _parse_filter('{"title":"press"}') == {"title": "press"}
    assert _parse_filter("bad") == {}


def test_safety_filter_equipment_and_injury():
    df = pd.DataFrame({
        "Title": ["A", "B", "C"],
        "Equipment": ["Barbell", "Body Only", "Dumbbell"],
        "Knee_Load": [1, 0, 0],
    })
    safety = SafetyFilter(df, {"Knee": "Knee_Load"})
    result = safety.filter_data(["Barbell"], ["Knee"])
    assert list(result["Title"]) == ["B"]


def test_recommender_returns_top_k():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "Title": ["A", "B", "C"],
        "Part_Chest": [1, 1, 0],
        "Level_Score": [0.5, 0.1, 0.9],
    })
    recommender = RecommenderSystem(df)
    result = recommender.get_recommendations("Chest", 0.5, top_k=2)
    assert len(result) == 2


def test_calculate_slots():
    engine = TemplateEngine(pd.DataFrame())
    assert engine.calculate_slots(60, "Beginner") == 5
    assert engine.calculate_slots(15, "Beginner") == 1


def test_generate_request_validation():
    with pytest.raises(ValidationError):
        GenerateWorkoutRequest(target_muscles=[], duration=60)
    with pytest.raises(ValidationError):
        GenerateWorkoutRequest(target_muscles=["Chest"], duration=10)
    with pytest.raises(ValidationError):
        GenerateWorkoutRequest(target_muscles=["Chest"], duration=200)

    request = GenerateWorkoutRequest(target_muscles=["Chest"], duration=60)
    assert request.user_level_str == "Intermediate"


def test_feedback_rating_bounds():
    with pytest.raises(ValidationError):
        FeedbackCreate(workout_item_id=1, rating=11)
    with pytest.raises(ValidationError):
        FeedbackCreate(workout_item_id=1, rating=-2)
    assert FeedbackCreate(workout_item_id=1, rating=-1).rating == -1
