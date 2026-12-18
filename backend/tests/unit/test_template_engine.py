import pandas as pd
import pytest

from app.services.template_engine import TemplateEngine

pytestmark = pytest.mark.unit


def _row(
    title: str,
    muscle: str,
    *,
    compound: int,
    patterns: list[str],
    level_score: float = 0.5,
    exercise_type: str = "Strength",
) -> dict:
    details = [
        {"pattern": pattern, "confidence": 0.9 - index * 0.1, "is_verified": False}
        for index, pattern in enumerate(patterns)
    ]
    row = {
        "id": abs(hash(title)) % 100000,
        "Title": title,
        "BodyPart": muscle,
        "Equipment": "Body Only",
        "Type": exercise_type,
        "Level": "Intermediate",
        "Is_Compound": compound,
        "Level_Score": level_score,
        "Movement_Patterns": patterns,
        "Movement_Pattern_Details": details,
    }
    row[f"Part_{muscle}"] = 1
    return row


def make_df() -> pd.DataFrame:
    rows = [
        _row("Chest Push A", "Chest", compound=1, patterns=["horizontal_push"], level_score=0.8),
        _row("Chest Push B", "Chest", compound=1, patterns=["vertical_push"], level_score=0.7),
        _row("Chest Fly A", "Chest", compound=0, patterns=["local_isolation"], level_score=0.6),
        _row("Chest Fly B", "Chest", compound=0, patterns=["local_isolation"], level_score=0.5),
        _row("Back Pull A", "Back", compound=1, patterns=["horizontal_pull"], level_score=0.8),
        _row("Back Pull B", "Back", compound=1, patterns=["vertical_pull"], level_score=0.7),
        _row("Back Curl A", "Back", compound=0, patterns=["local_isolation"], level_score=0.6),
        _row("Back Curl B", "Back", compound=0, patterns=["local_isolation"], level_score=0.5),
        _row(
            "Chest Stretch",
            "Forearms",
            compound=0,
            patterns=["mobility_stretch"],
            exercise_type="Stretching",
        ),
        _row(
            "Back Stretch",
            "Neck",
            compound=0,
            patterns=["mobility_stretch"],
            exercise_type="Stretching",
        ),
    ]
    frame = pd.DataFrame(rows)
    for column in [item for item in frame.columns if item.startswith("Part_")]:
        frame[column] = frame[column].fillna(0)
    return frame


@pytest.mark.parametrize(
    ("duration", "level", "expected"),
    [
        (15, "Beginner", 1),
        (30, "Beginner", 1),
        (45, "Beginner", 3),
        (60, "Beginner", 5),
        (90, "Beginner", 7),
        (120, "Expert", 8),
        (200, "Beginner", 15),
    ],
)
def test_calculate_slots(duration, level, expected):
    engine = TemplateEngine(pd.DataFrame())
    assert engine.calculate_slots(duration, level) == expected


def test_generate_workout_returns_plan_and_cooldown():
    engine = TemplateEngine(make_df())
    result = engine.generate_workout(
        ["Chest", "Back"], 60, 0.5, "Intermediate"
    )
    assert result["error"] is False
    plan = result["plan"]
    cooldown = result["cooldown"]
    assert not plan.empty
    assert not cooldown.empty
    assert plan["Title"].is_unique
    assert set(plan["BodyPart"]) == {"Chest", "Back"}
    assert all(item in {"Базовое (Compound)", "Изолирующее (Isolation)"} for item in plan["Slot_Type"])
    assert set(cooldown["Title"]) == {"Chest Stretch", "Back Stretch"}


def test_generate_workout_respects_preferred_patterns():
    engine = TemplateEngine(make_df())
    result = engine.generate_workout(
        ["Chest", "Back"],
        60,
        0.5,
        "Intermediate",
        preferred_patterns=["vertical_push"],
    )
    assert result["error"] is False
    patterns = [
        pattern
        for item in result["plan"].to_dict("records")
        for pattern in item["Movement_Patterns"]
    ]
    assert "vertical_push" in patterns


def test_generate_workout_rejects_too_many_muscles_for_short_duration():
    engine = TemplateEngine(make_df())
    result = engine.generate_workout(
        ["Chest", "Back"], 30, 0.5, "Beginner"
    )
    assert result["error"] is True
    assert "слишком короткое" in result["message"]


def test_generate_workout_with_empty_data_returns_empty_plan():
    engine = TemplateEngine(make_df().iloc[0:0])
    result = engine.generate_workout(["Chest"], 60, 0.5, "Intermediate")
    assert result["error"] is False
    assert result["plan"].empty
    assert result["cooldown"].empty


def test_balance_order_avoids_adjacent_primary_patterns():
    engine = TemplateEngine(make_df())
    items = [
        pd.Series(_row("A", "Chest", compound=1, patterns=["horizontal_push"])),
        pd.Series(_row("B", "Chest", compound=1, patterns=["horizontal_push"])),
        pd.Series(_row("C", "Chest", compound=1, patterns=["vertical_push"])),
    ]
    ordered = engine._balance_order(items)
    primaries = [item["Movement_Patterns"][0] for item in ordered]
    assert primaries[0] != primaries[1] or primaries[0] != "horizontal_push"
    assert len(ordered) == 3
