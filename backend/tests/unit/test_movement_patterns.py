import pytest

from app.services.movement_patterns import (
    MOVEMENT_PATTERN_CODES,
    MOVEMENT_PATTERN_LABELS_RU,
    is_known_pattern,
    movement_pattern_catalog,
)

pytestmark = pytest.mark.unit

EXPECTED_CODES = {
    "knee_dominant",
    "hip_dominant",
    "lunge_unilateral",
    "horizontal_push",
    "vertical_push",
    "horizontal_pull",
    "vertical_pull",
    "core_flexion_ext",
    "core_anti_movement",
    "rotation_spiral",
    "carry_locomotion",
    "explosive_plyometric",
    "mobility_stretch",
    "local_isolation",
}


def test_taxonomy_has_fourteen_unique_codes():
    assert len(MOVEMENT_PATTERN_CODES) == 14
    assert len(set(MOVEMENT_PATTERN_CODES)) == 14
    assert set(MOVEMENT_PATTERN_CODES) == EXPECTED_CODES


def test_every_code_has_russian_label():
    assert set(MOVEMENT_PATTERN_LABELS_RU) == EXPECTED_CODES
    assert all(label.strip() for label in MOVEMENT_PATTERN_LABELS_RU.values())


def test_catalog_shape():
    catalog = movement_pattern_catalog()
    assert len(catalog) == 14
    assert catalog[0] == {
        "id": "knee_dominant",
        "label_ru": MOVEMENT_PATTERN_LABELS_RU["knee_dominant"],
    }
    assert all(set(item) == {"id", "label_ru"} for item in catalog)


@pytest.mark.parametrize("code", sorted(EXPECTED_CODES))
def test_is_known_pattern(code):
    assert is_known_pattern(code)


@pytest.mark.parametrize("code", ["", "squat", "KNEE_DOMINANT", None])
def test_unknown_patterns_are_rejected(code):
    assert not is_known_pattern(code)  # type: ignore[arg-type]
