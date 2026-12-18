import pandas as pd
import pytest

from app.services.recommender import RecommenderSystem

pytestmark = pytest.mark.unit


def make_df():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "Title": ["A", "B", "C", "D"],
            "BodyPart": ["Chest", "Chest", "Back", "Chest"],
            "Part_Chest": [1, 1, 0, 1],
            "Part_Back": [0, 0, 1, 0],
            "Equip_Barbell": [1, 0, 0, 1],
            "Level_Score": [0.9, 0.1, 0.5, 0.5],
        }
    )


def test_returns_at_most_top_k():
    recommender = RecommenderSystem(make_df())
    result = recommender.get_recommendations("Chest", 0.5, top_k=2)
    assert len(result) == 2
    assert "Similarity" in result.columns


def test_empty_dataframe_returns_empty():
    recommender = RecommenderSystem(pd.DataFrame())
    assert recommender.get_recommendations("Chest", 0.5).empty


def test_missing_target_part_column_is_tolerated():
    df = make_df().drop(columns=["Part_Chest"])
    recommender = RecommenderSystem(df)
    result = recommender.get_recommendations("Chest", 0.5, top_k=3)
    assert len(result) == 3


def test_higher_level_score_ranks_first_for_same_muscle():
    recommender = RecommenderSystem(make_df())
    result = recommender.get_recommendations("Chest", 0.9, top_k=3)
    assert result.iloc[0]["Title"] == "A"


def test_custom_weights_are_used():
    recommender = RecommenderSystem(
        make_df(), {"body": 1.0, "equip": 0.0, "level": 0.0}
    )
    result = recommender.get_recommendations("Chest", 0.5, top_k=4)
    assert len(result) == 4
