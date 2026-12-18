import pandas as pd
import pytest

from app.services.filters import SafetyFilter

pytestmark = pytest.mark.unit


def make_df():
    return pd.DataFrame(
        {
            "Title": ["A", "B", "C", "D"],
            "Equipment": ["Barbell", "Body Only", "Dumbbell", "Barbell"],
            "Knee_Load": [1, 0, 0, 0],
            "Spine_Load": [0, 0, 1, 0],
            "Overhead_Mvmt": [1, 0, 0, 0],
        }
    )


def test_equipment_filter_keeps_body_only():
    safety = SafetyFilter(make_df(), {})
    result = safety.filter_data(["Barbell"], [])
    assert set(result["Title"]) == {"A", "B", "D"}


def test_empty_equipment_defaults_to_body_only():
    safety = SafetyFilter(make_df(), {})
    result = safety.filter_data([], [])
    assert set(result["Title"]) == {"B"}


def test_each_injury_column_is_applied():
    mapping = {
        "Knee": "Knee_Load",
        "Spine": "Spine_Load",
        "Shoulder": "Overhead_Mvmt",
    }
    safety = SafetyFilter(make_df(), mapping)

    assert set(safety.filter_data(["Barbell", "Dumbbell"], ["Knee"])["Title"]) == {
        "B",
        "C",
        "D",
    }
    assert set(safety.filter_data(["Barbell", "Dumbbell"], ["Spine"])["Title"]) == {
        "A",
        "B",
        "D",
    }
    assert set(safety.filter_data(["Barbell"], ["Shoulder"])["Title"]) == {"B", "D"}


def test_multiple_injuries_are_combined():
    mapping = {"Knee": "Knee_Load", "Shoulder": "Overhead_Mvmt"}
    safety = SafetyFilter(make_df(), mapping)
    result = safety.filter_data(["Barbell", "Dumbbell"], ["Knee", "Shoulder"])
    assert set(result["Title"]) == {"B", "C", "D"}


def test_unknown_injury_is_ignored():
    safety = SafetyFilter(make_df(), {"Knee": "Knee_Load"})
    result = safety.filter_data(["Barbell"], ["Unknown"])
    assert set(result["Title"]) == {"A", "B", "D"}


def test_missing_injury_column_is_ignored():
    safety = SafetyFilter(make_df().drop(columns=["Knee_Load"]), {"Knee": "Knee_Load"})
    result = safety.filter_data(["Barbell"], ["Knee"])
    assert set(result["Title"]) == {"A", "B", "D"}


def test_filter_does_not_mutate_source_dataframe():
    df = make_df()
    original = df.copy()
    SafetyFilter(df, {"Knee": "Knee_Load"}).filter_data(["Barbell"], ["Knee"])
    pd.testing.assert_frame_equal(df, original)
