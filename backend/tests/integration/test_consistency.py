import pytest
from sqlalchemy import func

from app.models.models import Exercise, ExerciseMovementPattern
from app.services.movement_patterns import MOVEMENT_PATTERN_CODES

pytestmark = pytest.mark.integration


def test_all_exercises_have_movement_patterns(db_session):
    total = db_session.query(func.count(Exercise.id)).scalar()
    with_patterns = (
        db_session.query(func.count(func.distinct(ExerciseMovementPattern.exercise_id)))
        .scalar()
    )
    assert total == 2909
    assert with_patterns == total


def test_pattern_codes_belong_to_taxonomy(db_session):
    codes = {
        pattern
        for (pattern,) in db_session.query(ExerciseMovementPattern.pattern).distinct()
    }
    assert codes
    assert codes.issubset(set(MOVEMENT_PATTERN_CODES))


def test_pattern_confidences_are_normalized(db_session):
    invalid = (
        db_session.query(ExerciseMovementPattern)
        .filter(
            (ExerciseMovementPattern.confidence < 0)
            | (ExerciseMovementPattern.confidence > 1)
        )
        .count()
    )
    assert invalid == 0


def test_no_duplicate_patterns_per_exercise(db_session):
    duplicates = (
        db_session.query(
            ExerciseMovementPattern.exercise_id,
            ExerciseMovementPattern.pattern,
            func.count(ExerciseMovementPattern.id).label("n"),
        )
        .group_by(
            ExerciseMovementPattern.exercise_id, ExerciseMovementPattern.pattern
        )
        .having(func.count(ExerciseMovementPattern.id) > 1)
        .all()
    )
    assert duplicates == []


def test_every_pattern_row_has_model_version(db_session):
    empty_versions = (
        db_session.query(ExerciseMovementPattern)
        .filter(ExerciseMovementPattern.model_version == "")
        .count()
    )
    assert empty_versions == 0
