"""Листинги для главы: загрузка модели, балансировка, перестановка плана.

Источники:
    backend/app/services/movement_classifier.py  (строки 322-339)
    backend/app/services/template_engine.py      (строки 94-125, 183-209)

Фрагменты приведены без уровня вложенности класса (методы показаны как функции),
поэтому файл не предназначен для запуска — только для копирования в текст
работы из IDE с сохранением подсветки и отступов.
Номера листингов (2.3–2.5) поправь под нумерацию главы.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import pandas as pd


# =============================================================================
# Листинг 2.3. Однократная загрузка и прогрев классификатора
# app/services/movement_classifier.py, строки 322-339
# =============================================================================

def init_classifier(
    model_path: Optional[Path | str] = None,
    meta_path: Optional[Path | str] = None,
    backend: str = "tfidf",
) -> MovementPatternClassifier:
    global _classifier
    if _classifier is None:
        logger.info("Loading MovementPatternClassifier (backend=%s)...", backend)
        _classifier = MovementPatternClassifier(
            model_path=model_path, meta_path=meta_path, backend=backend
        )
        _classifier.warmup()
        logger.info(
            "MovementPatternClassifier ready: %s labels, %s features, thresholds loaded",
            len(_classifier.labels),
            _classifier.n_features,
        )
    return _classifier


# =============================================================================
# Листинг 2.4. Функция балансировочного скора (реализация формулы (2.2))
# app/services/template_engine.py, строки 94-125
# =============================================================================

def _pattern_score(self, row, context: dict, preferred: Sequence[str]) -> float:
    """Добавка/штраф к similarity за биомеханический баланс."""
    score = float(row.get("Similarity", 0.0) or 0.0)
    patterns = set(_patterns_of(row))
    primary = _primary_pattern(row)

    if preferred:
        hits = patterns.intersection(preferred)
        if hits:
            # Явное предпочтение пользователя сильнее similarity.
            score += 1.0 + 0.25 * (len(hits) - 1)

    if patterns - context["used_patterns"]:
        score += 0.06

    if primary:
        if primary == context["last_primary"]:
            score -= 0.45
        if context["counts"].get(primary, 0) >= 2:
            score -= 0.25

        # Push/pull и knee/hip: поощряем именно отстающую сторону,
        # чтобы закрывать перекос, а не усиливать его.
        if primary in PUSH_PATTERNS and context["push"] < context["pull"]:
            score += 0.12
        if primary in PULL_PATTERNS and context["pull"] < context["push"]:
            score += 0.12
        if primary in KNEE_PATTERNS and context["knee"] < context["hip"]:
            score += 0.10
        if primary in HIP_PATTERNS and context["hip"] < context["knee"]:
            score += 0.10
    return score


# =============================================================================
# Листинг 2.5. Жадная перестановка плана
# app/services/template_engine.py, строки 183-209
# =============================================================================

def _balance_order(self, items: List[pd.Series]) -> List[pd.Series]:
    """Жадная перестановка: не ставит один паттерн/мышцу подряд."""
    remaining = list(items)
    ordered: List[pd.Series] = []
    last_pattern = None
    last_muscle = None
    while remaining:
        def key(row):
            primary = _primary_pattern(row)
            muscle = row.get("BodyPart")
            try:
                row_id = int(row.get("id", 0) or 0)
            except (TypeError, ValueError):
                row_id = 0
            return (
                primary != last_pattern,
                muscle != last_muscle,
                float(row.get("Similarity", 0.0) or 0.0),
                -row_id,
            )

        best_pos = max(range(len(remaining)), key=lambda i: key(remaining[i]))
        best = remaining.pop(best_pos)
        ordered.append(best)
        last_pattern = _primary_pattern(best)
        last_muscle = best.get("BodyPart")
    return ordered
