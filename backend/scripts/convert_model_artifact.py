"""Одноразовая конвертация research-артефакта в self-contained backend-модель.

Модель обучена на scikit-learn 1.5.2. Backend использует 1.9.1, поэтому
pickle содержит ссылку на удалённый ``_RemainderColsList`` и на функцию
``eval_utils.text_frame``. Скрипт загружает исходный joblib через
compatibility-shim, заменяет ``prepare`` на локальную функцию и сохраняет
``ml_models/baseline_tfidf.native.joblib``.

Запуск из ``backend``:
    python scripts/convert_model_artifact.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.movement_classifier import (  # noqa: E402
    NATIVE_MODEL_PATH,
    SOURCE_MODEL_PATH,
    _load_source_pipeline,
    _text_frame,
)


def main() -> None:
    if not SOURCE_MODEL_PATH.exists():
        raise FileNotFoundError(SOURCE_MODEL_PATH)

    pipeline = _load_source_pipeline(SOURCE_MODEL_PATH)

    sample = pd.DataFrame(
        [
            {
                "Title": "Barbell Bench Press",
                "desc_effective": "Lie on a flat bench and press the barbell upward.",
            },
            {
                "Title": "Bodyweight Squat",
                "desc_effective": "Stand with feet shoulder-width apart and squat down.",
            },
            {"Title": "HM Comet", "desc_effective": None},
        ]
    )
    expected = np.asarray(pipeline.predict_proba(sample), dtype=np.float64)

    feature_pipeline = pipeline.named_steps["features"]
    feature_pipeline.named_steps["prepare"].set_params(
        func=_text_frame,
        kw_args={"desc_mode": "enriched", "include_meta": False},
    )

    # Убираем _RemainderColsList (удалён в sklearn 1.9) из fitted-структуры:
    # для remainder='drop' достаточно обычного списка. Класс попадает и в
    # transformers_, и в кэш _remainder после вызова transform/predict.
    column_transformer = feature_pipeline.named_steps["features"]

    def _sanitize(value):
        if type(value).__name__ == "_RemainderColsList":
            return [_sanitize(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_sanitize(item) for item in value)
        if isinstance(value, list):
            return [_sanitize(item) for item in value]
        return value

    column_transformer.transformers_ = _sanitize(column_transformer.transformers_)
    if hasattr(column_transformer, "_remainder"):
        column_transformer._remainder = _sanitize(column_transformer._remainder)

    actual = np.asarray(pipeline.predict_proba(sample), dtype=np.float64)
    diff = float(np.max(np.abs(actual - expected)))
    if diff > 1e-12:
        raise RuntimeError(f"Native model mismatch: max abs diff = {diff}")
    # После повторного predict кэш мог снова заполниться; чистим ещё раз.
    column_transformer.transformers_ = _sanitize(column_transformer.transformers_)
    if hasattr(column_transformer, "_remainder"):
        column_transformer._remainder = _sanitize(column_transformer._remainder)

    NATIVE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, NATIVE_MODEL_PATH, compress=3)
    size_mb = NATIVE_MODEL_PATH.stat().st_size / (1024 ** 2)
    print(f"Saved {NATIVE_MODEL_PATH} ({size_mb:.2f} MiB)")
    print(f"Predictions match source: max abs diff = {diff}")


if __name__ == "__main__":
    main()
