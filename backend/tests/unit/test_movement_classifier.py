import numpy as np
import pytest

from app.services.movement_classifier import (
    MODEL_VERSION,
    MovementPatternClassifier,
    build_input_text,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def classifier():
    return MovementPatternClassifier()


def test_build_input_text_title_only():
    assert build_input_text("Bench press", None) == "Bench press"
    assert build_input_text("Bench press", "") == "Bench press"
    assert build_input_text("Bench press", "   ") == "Bench press"


def test_build_input_text_with_description():
    assert build_input_text("Bench press", "Press the bar.") == (
        "Bench press. Press the bar."
    )
    assert build_input_text("  Bench press  ", "  Press the bar.  ") == (
        "Bench press. Press the bar."
    )


def test_build_input_text_handles_nan():
    assert build_input_text("Bench press", np.nan) == "Bench press"


def test_classifier_loads_model_and_labels(classifier):
    assert len(classifier.labels) == 14
    assert classifier.model_version == MODEL_VERSION
    assert classifier.n_features is None or classifier.n_features > 0


def test_predict_proba_shape(classifier):
    probs = classifier.predict_proba(
        ["Barbell bench press", "Bodyweight squat"],
        ["Press the barbell upward.", "Bend the knees and hips."],
    )
    assert probs.shape == (2, 14)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_classify_returns_known_patterns(classifier):
    patterns = classifier.classify(
        "Barbell bench press",
        "Lie on a bench and press the barbell upward until arms are extended.",
    )
    assert patterns
    assert all(item["pattern"] in classifier.labels for item in patterns)
    assert all(0.0 <= item["confidence"] <= 1.0 for item in patterns)
    assert all(item["model_version"] == MODEL_VERSION for item in patterns)
    assert any(item["pattern"] == "horizontal_push" for item in patterns)


def test_classify_batch_preserves_order(classifier):
    titles = ["Barbell bench press", "Bodyweight squat", "Pull-up"]
    descs = ["Press the bar.", "Squat down.", "Pull your chin over the bar."]
    batch = classifier.classify_batch(list(zip(titles, descs)), chunk_size=2)
    assert len(batch) == 3
    assert all(items for items in batch)

    singles = [classifier.classify(title, desc) for title, desc in zip(titles, descs)]
    assert [item["pattern"] for item in batch[0]] == [
        item["pattern"] for item in singles[0]
    ]


def test_fallback_returns_argmax_when_no_threshold_is_met():
    fake = MovementPatternClassifier.__new__(MovementPatternClassifier)
    fake.labels = ["a", "b", "c"]
    fake.thresholds = np.asarray([0.99, 0.99, 0.99])
    fake.min_one_label = True
    fake.model_version = "test"

    probs = np.asarray([0.1, 0.6, 0.3])
    patterns = fake._probs_to_patterns(probs)
    assert len(patterns) == 1
    assert patterns[0]["pattern"] == "b"
    assert patterns[0]["is_fallback"] is True


def test_fallback_can_be_disabled():
    fake = MovementPatternClassifier.__new__(MovementPatternClassifier)
    fake.labels = ["a", "b"]
    fake.thresholds = np.asarray([0.99, 0.99])
    fake.min_one_label = False
    fake.model_version = "test"

    assert fake._probs_to_patterns(np.asarray([0.1, 0.2])) == []


def test_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="Не удалось загрузить модель"):
        MovementPatternClassifier(model_path=tmp_path / "missing.joblib")
