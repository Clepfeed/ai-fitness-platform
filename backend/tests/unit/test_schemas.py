import pytest
from pydantic import ValidationError

from app.schemas.low_code import (
    DifficultyWordCreate,
    ExerciseCreate,
    ExercisePatternsUpdate,
    PatternInput,
)
from app.schemas.user import UserCreate
from app.schemas.workout import FeedbackCreate, GenerateWorkoutRequest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("duration", [15, 30, 60, 180])
def test_generate_request_accepts_duration_bounds(duration):
    request = GenerateWorkoutRequest(target_muscles=["Chest"], duration=duration)
    assert request.duration == duration
    assert request.user_level_str == "Intermediate"


@pytest.mark.parametrize("duration", [0, 14, 181, 999])
def test_generate_request_rejects_duration_out_of_bounds(duration):
    with pytest.raises(ValidationError):
        GenerateWorkoutRequest(target_muscles=["Chest"], duration=duration)


def test_generate_request_requires_at_least_one_muscle():
    with pytest.raises(ValidationError):
        GenerateWorkoutRequest(target_muscles=[], duration=60)


def test_generate_request_rejects_unknown_level():
    with pytest.raises(ValidationError):
        GenerateWorkoutRequest(
            target_muscles=["Chest"], duration=60, user_level_str="God"
        )


@pytest.mark.parametrize("rating", [-1, 0, 1, 10])
def test_feedback_accepts_valid_ratings(rating):
    assert FeedbackCreate(workout_item_id=1, rating=rating).rating == rating


@pytest.mark.parametrize("rating", [-2, 11, 100])
def test_feedback_rejects_invalid_ratings(rating):
    with pytest.raises(ValidationError):
        FeedbackCreate(workout_item_id=1, rating=rating)


def test_user_create_validates_email():
    user = UserCreate(name="A", email="a@example.com", password="secret")
    assert str(user.email) == "a@example.com"

    with pytest.raises(ValidationError):
        UserCreate(name="A", email="not-an-email", password="secret")


def test_exercise_create_validates_title_length():
    exercise = ExerciseCreate(
        title="Bench press", body_part="Chest", equipment="Barbell"
    )
    assert exercise.level == "Beginner"
    assert exercise.type == "Strength"

    with pytest.raises(ValidationError):
        ExerciseCreate(title="", body_part="Chest", equipment="Barbell")

    with pytest.raises(ValidationError):
        ExerciseCreate(title="x" * 256, body_part="Chest", equipment="Barbell")


def test_pattern_input_validates_confidence():
    with pytest.raises(ValidationError):
        PatternInput(pattern="knee_dominant", confidence=-0.1)
    with pytest.raises(ValidationError):
        PatternInput(pattern="knee_dominant", confidence=1.1)

    payload = ExercisePatternsUpdate(
        patterns=[PatternInput(pattern="knee_dominant", confidence=0.5)]
    )
    assert payload.patterns[0].pattern == "knee_dominant"


def test_difficulty_word_accepts_float_modifier():
    word = DifficultyWordCreate(word="plyo", difficulty_mod=1.5)
    assert word.difficulty_mod == 1.5
