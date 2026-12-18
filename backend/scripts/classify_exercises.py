"""Классификация упражнений из PostgreSQL без research-артефактов.

Используется в CI и при восстановлении БД: читает ``exercises`` напрямую,
прогоняет ``MovementPatternClassifier`` батчами и заменяет паттерны.

Примеры:

    python scripts/classify_exercises.py
    python scripts/classify_exercises.py --only-missing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import SessionLocal  # noqa: E402
from app.models.models import Exercise, ExerciseMovementPattern  # noqa: E402
from app.services.movement_classifier import init_classifier  # noqa: E402


def classify_all(
    db,
    *,
    only_missing: bool = False,
    batch_size: int = 256,
) -> dict[str, int]:
    """Классифицирует упражнения и возвращает простую статистику."""
    classifier = init_classifier()

    query = db.query(Exercise).order_by(Exercise.id.asc())
    exercises = query.all()

    if only_missing:
        with_patterns = {
            exercise_id
            for (exercise_id,) in db.query(ExerciseMovementPattern.exercise_id)
            .distinct()
            .all()
        }
        exercises = [item for item in exercises if item.id not in with_patterns]

    if not exercises:
        return {"processed": 0, "patterns": 0}

    items = [(item.title, item.desc) for item in exercises]
    predictions = classifier.classify_batch(items, chunk_size=batch_size)

    pattern_count = 0
    for exercise, patterns in zip(exercises, predictions):
        db.query(ExerciseMovementPattern).filter(
            ExerciseMovementPattern.exercise_id == exercise.id
        ).delete(synchronize_session=False)

        seen: set[str] = set()
        for pattern in patterns:
            code = pattern["pattern"]
            if code in seen:
                continue
            seen.add(code)
            db.add(
                ExerciseMovementPattern(
                    exercise_id=exercise.id,
                    pattern=code,
                    confidence=float(pattern.get("confidence", 0.0)),
                    is_verified=False,
                    model_version=classifier.model_version,
                )
            )
            pattern_count += 1

    db.commit()
    return {"processed": len(exercises), "patterns": pattern_count}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Классифицировать только упражнения без паттернов.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Размер батча инференса (по умолчанию 256).",
    )
    args = parser.parse_args(argv)

    db = SessionLocal()
    try:
        stats = classify_all(
            db, only_missing=args.only_missing, batch_size=args.batch_size
        )
    finally:
        db.close()

    print(
        f"Classified {stats['processed']} exercises, "
        f"wrote {stats['patterns']} movement patterns."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
