import pytest

from app.services.data_bridge import (
    get_exercises_dataframe,
    invalidate_exercises_cache,
)

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def clear_cache():
    invalidate_exercises_cache()
    yield
    invalidate_exercises_cache()


def test_dataframe_contains_all_exercises(db_session):
    frame = get_exercises_dataframe(db_session)
    assert len(frame) == 2909
    assert {
        "id",
        "Title",
        "Desc",
        "BodyPart",
        "Equipment",
        "Level",
        "Movement_Patterns",
        "Movement_Pattern_Details",
        "Level_Score",
    }.issubset(frame.columns)


def test_dataframe_is_cached(db_session):
    first = get_exercises_dataframe(db_session)
    second = get_exercises_dataframe(db_session)
    assert first is second


def test_invalidation_forces_reload(db_session):
    first = get_exercises_dataframe(db_session)
    invalidate_exercises_cache()
    second = get_exercises_dataframe(db_session)
    assert first is not second


def test_null_desc_is_normalized_to_empty_string(db_session, exercise_factory):
    exercise_factory(
        title="ZZZ null description test",
        desc=None,
    )
    invalidate_exercises_cache()

    frame = get_exercises_dataframe(db_session)
    row = frame[frame["Title"] == "ZZZ null description test"].iloc[0]
    assert row["Desc"] == ""
    assert not isinstance(row["Desc"], float)


def test_difficulty_word_modifier_is_applied(db_session, exercise_factory):
    exercise_factory(
        title="ZZZ plyo test movement",
        body_part="Chest",
        level="Beginner",
        features={"Part_Chest": True, "Equip_Body Only": True},
    )
    invalidate_exercises_cache()

    frame = get_exercises_dataframe(db_session)
    row = frame[frame["Title"] == "ZZZ plyo test movement"].iloc[0]
    assert row["Base_Score"] == 0
    assert row["Advanced_Score"] > row["Base_Score"]


def test_pattern_details_are_sorted_by_confidence(db_session, exercise_factory):
    exercise_factory(
        title="ZZZ pattern ordering test",
        patterns=[("local_isolation", 0.4), ("horizontal_push", 0.9)],
    )
    invalidate_exercises_cache()

    frame = get_exercises_dataframe(db_session)
    row = frame[frame["Title"] == "ZZZ pattern ordering test"].iloc[0]
    details = row["Movement_Pattern_Details"]
    assert details[0]["pattern"] == "horizontal_push"
    assert details[0]["confidence"] >= details[1]["confidence"]


def test_features_jsonb_is_merged_into_dataframe(db_session, exercise_factory):
    exercise_factory(
        title="ZZZ feature merge test",
        features={"Part_Chest": True, "Knee_Load": 1, "Level_Num": 2},
    )
    invalidate_exercises_cache()

    frame = get_exercises_dataframe(db_session)
    row = frame[frame["Title"] == "ZZZ feature merge test"].iloc[0]
    assert bool(row["Part_Chest"]) is True
    assert int(row["Knee_Load"]) == 1
    assert int(row["Level_Num"]) == 2
