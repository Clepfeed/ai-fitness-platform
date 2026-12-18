"""Единый справочник 14 биомеханических паттернов движения.

Порядок и коды совпадают с обучением модели (``research/scripts/eval_utils.py``,
``LABEL_COLS``) и метаданными артефакта ``baseline_tfidf_meta.json``.
"""

from __future__ import annotations

from typing import Dict, List

MOVEMENT_PATTERN_CODES: List[str] = [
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
]

MOVEMENT_PATTERN_LABELS_RU: Dict[str, str] = {
    "knee_dominant": "Доминирование колена",
    "hip_dominant": "Доминирование таза",
    "lunge_unilateral": "Выпад / одностороннее",
    "horizontal_push": "Горизонтальный жим",
    "vertical_push": "Вертикальный жим",
    "horizontal_pull": "Горизонтальная тяга",
    "vertical_pull": "Вертикальная тяга",
    "core_flexion_ext": "Сгибание/разгибание корпуса",
    "core_anti_movement": "Анти-движение корпуса",
    "rotation_spiral": "Ротация / спираль",
    "carry_locomotion": "Переноска / локомоция",
    "explosive_plyometric": "Взрывное / плиометрика",
    "mobility_stretch": "Мобильность / растяжка",
    "local_isolation": "Локальная изоляция",
}

# Группы для биомеханического баланса TemplateEngine.
PUSH_PATTERNS = {"horizontal_push", "vertical_push"}
PULL_PATTERNS = {"horizontal_pull", "vertical_pull"}
KNEE_PATTERNS = {"knee_dominant"}
HIP_PATTERNS = {"hip_dominant"}
LOWER_BODY_PATTERNS = {"knee_dominant", "hip_dominant", "lunge_unilateral"}


def movement_pattern_catalog() -> List[dict]:
    """Справочник для ``GET /api/workouts/form-data``."""
    return [
        {"id": code, "label_ru": MOVEMENT_PATTERN_LABELS_RU[code]}
        for code in MOVEMENT_PATTERN_CODES
    ]


def is_known_pattern(pattern: str) -> bool:
    return pattern in MOVEMENT_PATTERN_LABELS_RU
