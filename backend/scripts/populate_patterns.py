"""Наполнение БД паттернами движения (Этап 5).

Запуск из ``backend``:
    python scripts/populate_patterns.py

Что делает:
1. Читает ``research/data/processed/all_exercises_labeled.csv`` (2909 строк).
2. Связывает строки с БД **строго по Exercise.title == row["Title"]**
   (никаких row_idx == exercises.id: в БД id = row_idx + 1).
3. Заполняет пустые ``exercises.desc`` значением ``desc_effective`` и пишет
   ``exercises.desc_source``.
4. Прогоняет ``MovementPatternClassifier`` (TF-IDF + LogReg, Enriched
   Text-only) по всем упражнениям и идемпотентно пишет
   ``exercise_movement_patterns`` с реальными вероятностями.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import SessionLocal  # noqa: E402
from app.models.models import Exercise, ExerciseMovementPattern  # noqa: E402
from app.services.movement_classifier import (  # noqa: E402
    MODEL_VERSION,
    init_classifier,
)

CSV_PATH = PROJECT_ROOT / "research" / "data" / "processed" / "all_exercises_labeled.csv"
ALLOWED_SOURCES = {
    "original",
    "free_exercise_db",
    "llm_composed",
    "ddgs_web",
    "gemini_search",
    "not_found",
}


def _clean(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _build_title_map(csv_df: pd.DataFrame) -> dict[str, dict]:
    titles = csv_df["Title"].astype(str).str.strip()
    assert titles.is_unique, "В CSV есть дубли Title — связывание по title неоднозначно"

    rows: dict[str, dict] = {}
    for (_, row), title in zip(csv_df.iterrows(), titles):
        source = _clean(row.get("desc_source")) or "not_found"
        assert source in ALLOWED_SOURCES, f"Неизвестный desc_source={source!r}"
        rows[title] = {
            "desc_effective": _clean(row.get("desc_effective")),
            "desc_source": source,
        }
    return rows


def main() -> None:
    started = time.perf_counter()
    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    csv_df = pd.read_csv(CSV_PATH)
    csv_rows = _build_title_map(csv_df)
    csv_titles = set(csv_rows)

    db = SessionLocal()
    try:
        exercises = db.query(Exercise).all()
        by_title = {ex.title.strip(): ex for ex in exercises}
        db_titles = set(by_title)

        assert len(by_title) == len(exercises), "В БД есть дубли Title"
        missing_in_db = sorted(csv_titles - db_titles)
        missing_in_csv = sorted(db_titles - csv_titles)
        assert not missing_in_db, f"Нет в БД ({len(missing_in_db)}): {missing_in_db[:5]}"
        assert not missing_in_csv, f"Нет в CSV ({len(missing_in_csv)}): {missing_in_csv[:5]}"
        assert len(csv_titles) == 2909, f"Ожидалось 2909 Title, получено {len(csv_titles)}"
        assert len(exercises) == 2909, f"Ожидалось 2909 упражнений, в БД {len(exercises)}"
        print(f"Связывание по Title: {len(csv_titles)} / {len(exercises)} упражнений OK")

        updated_desc = 0
        sources: dict[str, int] = {}
        for title, csv_row in csv_rows.items():
            ex = by_title[title]
            current_desc = _clean(ex.desc)
            csv_desc = csv_row["desc_effective"]
            csv_source = csv_row["desc_source"]

            if csv_source == "original":
                # Исходное описание из датасета.
                ex.desc_source = "original"
            elif not current_desc and csv_desc:
                # Первичное обогащение пустого описания.
                ex.desc = csv_desc
                ex.desc_source = csv_source
                updated_desc += 1
            elif current_desc and current_desc == csv_desc:
                # Идемпотентный повтор: описание уже обогащено, источник
                # сохраняем/восстанавливаем из CSV.
                ex.desc_source = csv_source
            elif not current_desc and not csv_desc:
                ex.desc = None
                ex.desc_source = "not_found"
            else:
                # В БД другое (например, отредактированное вручную) описание.
                ex.desc_source = ex.desc_source or csv_source

            sources[ex.desc_source] = sources.get(ex.desc_source, 0) + 1

        db.commit()
        print(f"Обновлено пустых desc: {updated_desc}")
        print("desc_source:", ", ".join(f"{k}={v}" for k, v in sorted(sources.items())))

        # Идемпотентность: удаляем только не подтверждённые модельные паттерны.
        deleted = (
            db.query(ExerciseMovementPattern)
            .filter(
                ExerciseMovementPattern.model_version == MODEL_VERSION,
                ExerciseMovementPattern.is_verified.is_(False),
            )
            .delete(synchronize_session=False)
        )
        db.commit()
        print(f"Удалено прошлых модельных паттернов: {deleted}")

        # Подтверждённые вручную паттерны не удаляем и не дублируем.
        existing_keys = {
            (exercise_id, pattern)
            for exercise_id, pattern in db.query(
                ExerciseMovementPattern.exercise_id,
                ExerciseMovementPattern.pattern,
            ).all()
        }

        classifier = init_classifier()
        items = [
            (title, _clean(by_title[title].desc))
            for title in sorted(csv_titles)
        ]
        print(f"Классификация {len(items)} упражнений ({classifier.model_version})...")
        t0 = time.perf_counter()
        predicted = classifier.classify_batch(items, chunk_size=256)
        classify_seconds = time.perf_counter() - t0

        total_patterns = 0
        for (title, _desc), patterns in zip(items, predicted):
            exercise = by_title[title]
            for item in patterns:
                key = (exercise.id, item["pattern"])
                if key in existing_keys:
                    continue
                db.add(
                    ExerciseMovementPattern(
                        exercise_id=exercise.id,
                        pattern=item["pattern"],
                        confidence=float(item["confidence"]),
                        is_verified=False,
                        model_version=classifier.model_version,
                    )
                )
                existing_keys.add(key)
                total_patterns += 1

        db.commit()
        print(
            f"Записано паттернов: {total_patterns} "
            f"({total_patterns / len(items):.2f} на упражнение), "
            f"batch-инференс {classify_seconds:.2f} c"
        )

        # --- Проверка покрытия ---
        from sqlalchemy import func

        covered = (
            db.query(func.count(func.distinct(ExerciseMovementPattern.exercise_id)))
            .filter(ExerciseMovementPattern.model_version == MODEL_VERSION)
            .scalar()
        )
        total_exercises = db.query(func.count(Exercise.id)).scalar()
        print(f"Покрытие: {covered} / {total_exercises} упражнений имеют паттерны")

        sample = (
            db.query(Exercise.title, ExerciseMovementPattern.pattern,
                     ExerciseMovementPattern.confidence)
            .join(ExerciseMovementPattern)
            .order_by(Exercise.id)
            .limit(5)
            .all()
        )
        for title, pattern, confidence in sample:
            print(f"  {title!r}: {pattern} ({confidence:.3f})")

        assert covered == total_exercises, "Не все упражнения получили паттерны"
        elapsed = time.perf_counter() - started
        print(f"Готово за {elapsed:.1f} c")
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
