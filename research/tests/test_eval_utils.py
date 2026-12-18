import numpy as np
import pandas as pd
import pytest

import eval_utils as eu


def test_label_columns_and_constants():
    assert eu.N_LABELS == 14
    assert len(eu.LABEL_COLS) == 14
    assert len(set(eu.LABEL_COLS)) == 14


def test_get_labels_shape_and_dtype():
    frame = pd.DataFrame(
        [{label: (index % 2) for index, label in enumerate(eu.LABEL_COLS)}]
    )
    labels = eu.get_labels(frame)
    assert labels.shape == (1, 14)
    assert labels.dtype == np.int8


def test_compute_metrics_perfect_predictions():
    y_true = np.eye(14, dtype=np.int8)

    metrics = eu.compute_metrics(y_true, y_true.copy())
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["micro_f1"] == pytest.approx(1.0)
    assert metrics["example_f1"] == pytest.approx(1.0)
    assert metrics["subset_accuracy"] == pytest.approx(1.0)
    assert metrics["hamming_loss"] == pytest.approx(0.0)
    assert np.isnan(metrics["macro_map"])


def test_compute_metrics_partial_predictions():
    y_true = np.zeros((2, 14), dtype=np.int8)
    y_true[0, 0] = 1
    y_true[1, 1] = 1

    y_pred = np.zeros((2, 14), dtype=np.int8)
    y_pred[0, 0] = 1  # верно
    y_pred[1, 2] = 1  # неверно

    metrics = eu.compute_metrics(y_true, y_pred)
    assert metrics["micro_f1"] == pytest.approx(0.5)
    assert metrics["subset_accuracy"] == pytest.approx(0.5)
    assert metrics["hamming_loss"] == pytest.approx(1 / 14)


def test_compute_metrics_with_probabilities():
    y_true = np.zeros((2, 14), dtype=np.int8)
    y_true[0, 0] = 1
    y_true[1, 1] = 1
    probs = np.full((2, 14), 0.1)
    probs[0, 0] = 0.9
    probs[1, 1] = 0.9

    metrics = eu.compute_metrics(y_true, y_true.copy(), probs=probs)
    assert np.isfinite(metrics["macro_map"])
    assert np.isfinite(metrics["lrap"])


def test_apply_thresholds_and_fallback():
    probs = np.array([[0.2, 0.1], [0.9, 0.8]])
    thresholds = np.array([0.5, 0.5])

    pred = eu.apply_thresholds(probs, thresholds, min_one_label=True)
    assert pred.tolist() == [[1, 0], [1, 1]]

    empty = eu.apply_thresholds(probs[:1], thresholds, min_one_label=False)
    assert empty.tolist() == [[0, 0]]
    assert eu.count_fallback_rows(probs[:1], thresholds) == 1


def test_tune_thresholds_returns_per_label_details():
    y_true = np.zeros((4, 14), dtype=np.int8)
    y_true[:2, 0] = 1
    probs = np.zeros((4, 14), dtype=np.float64)
    probs[:2, 0] = 0.9
    probs[2:, 0] = 0.1

    thresholds, details = eu.tune_thresholds(y_true, probs)
    assert thresholds.shape == (14,)
    assert len(details) == 14
    assert details[0]["label"] == eu.LABEL_COLS[0]
    assert details[0]["dev_f1"] == pytest.approx(1.0)
    assert 0.0 <= thresholds[0] <= 1.0


def test_tune_thresholds_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        eu.tune_thresholds(np.zeros((2, 14)), np.zeros((3, 14)))


def test_build_texts_raw_and_enriched():
    frame = pd.DataFrame(
        [
            {
                "Title": "Bench press",
                "Desc": "",
                "desc_effective": "Press the bar.",
                "Type": "Strength",
                "BodyPart": "Chest",
                "Equipment": "Barbell",
                "Is_Compound": 1,
            },
            {
                "Title": "Squat",
                "Desc": "Bend the knees.",
                "desc_effective": "Bend the knees.",
                "Type": "Strength",
                "BodyPart": "Quadriceps",
                "Equipment": "Body Only",
                "Is_Compound": 1,
            },
        ]
    )

    assert eu.build_texts(frame, desc_mode="raw") == [
        "Bench press",
        "Squat. Bend the knees.",
    ]
    assert eu.build_texts(frame, desc_mode="enriched") == [
        "Bench press. Press the bar.",
        "Squat. Bend the knees.",
    ]
    meta = eu.build_texts(frame, desc_mode="enriched", include_meta=True)
    assert meta[0].startswith("Title: Bench press | Type: Strength")
    assert "Compound: Yes" in meta[0]
    assert "Description: Press the bar." in meta[0]


def test_build_texts_rejects_unknown_desc_mode():
    with pytest.raises(ValueError):
        eu.build_texts(pd.DataFrame([{"Title": "A"}]), desc_mode="unknown")


def test_text_frame_columns():
    frame = pd.DataFrame(
        [
            {
                "Title": "A",
                "Desc": "",
                "desc_effective": "",
                "Type": "Strength",
                "BodyPart": "Chest",
                "Equipment": "Barbell",
                "Is_Compound": 0,
            }
        ]
    )
    plain = eu.text_frame(frame)
    assert list(plain.columns) == ["text"]

    with_meta = eu.text_frame(frame, include_meta=True)
    assert list(with_meta.columns) == ["text", "Type", "BodyPart", "Equipment", "Compound"]
    assert with_meta.loc[0, "Compound"] == "No"


def test_split_dataset_and_empty_split_error():
    frame = pd.DataFrame(
        {
            "split": [
                eu.SPLIT_TRAIN,
                eu.SPLIT_TRAIN,
                eu.SPLIT_DEV,
                eu.SPLIT_TEST,
            ]
        }
    )
    train, dev, test = eu.split_dataset(frame)
    assert len(train) == 2
    assert len(dev) == 1
    assert len(test) == 1

    with pytest.raises(ValueError):
        eu.split_dataset(frame[frame["split"] == eu.SPLIT_TRAIN])


def test_json_roundtrip_with_numpy_and_path(tmp_path):
    path = tmp_path / "payload.json"
    payload = {
        "int": np.int64(3),
        "float": np.float64(0.5),
        "array": np.array([1, 2, 3]),
        "path": tmp_path,
    }
    eu.save_json(path, payload)
    loaded = eu.load_json(path)
    assert loaded["int"] == 3
    assert loaded["float"] == 0.5
    assert loaded["array"] == [1, 2, 3]
    assert loaded["path"] == str(tmp_path)


def test_markdown_table_formats_values():
    frame = pd.DataFrame(
        [{"label": "a|b", "f1": 0.123456, "nan": np.nan, "count": np.int64(2)}]
    )
    table = eu.markdown_table(frame)
    assert "| label | f1 | nan | count |" in table
    assert "a\\|b" in table
    assert "0.1235" in table
    assert "—" in table
    assert "| 2 |" in table


def test_per_class_table_shape_and_support():
    y_true = np.zeros((2, 14), dtype=np.int8)
    y_true[0, 0] = 1
    y_true[1, 1] = 1
    table = eu.per_class_table(y_true, y_true.copy())
    assert len(table) == 14
    assert set(table["label"]) == set(eu.LABEL_COLS)
    assert int(table["support"].sum()) == 2
    assert (table.loc[table["support"] > 0, "f1"] == 1.0).all()
    assert (table.loc[table["support"] == 0, "f1"] == 0.0).all()
