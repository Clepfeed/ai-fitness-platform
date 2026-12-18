import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import SessionLocal
from app.models.models import Exercise

BASE_COLS = {"Title", "Desc", "Type", "BodyPart", "Equipment", "Level", "Is_Compound"}


def to_python(value):
    """Приводит numpy-типы к обычным Python-типам для JSONB."""
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def run_import():
    csv_path = "data/Dataset_features.csv"

    if not os.path.exists(csv_path):
        print(f"Ошибка: файл {csv_path} не найден!")
        return

    print("Чтение CSV файла...")
    df = pd.read_csv(csv_path)
    df = df.astype(object).where(pd.notna(df), None)

    db = SessionLocal()
    try:
        # Импорт идемпотентный: обновляем по title, не удаляя историю тренировок
        existing = {ex.title: ex for ex in db.query(Exercise).all()}
        created = 0
        updated = 0

        for _, row in df.iterrows():
            features = {
                col: to_python(row[col])
                for col in df.columns
                if col not in BASE_COLS
            }
            title = str(row["Title"])
            exercise = existing.get(title)

            if exercise is None:
                exercise = Exercise(title=title)
                db.add(exercise)
                existing[title] = exercise
                created += 1
            else:
                updated += 1

            exercise.desc = row["Desc"] or ""
            exercise.body_part = str(row["BodyPart"])
            exercise.equipment = str(row["Equipment"])
            exercise.level = str(row["Level"])
            exercise.type = str(row["Type"])
            exercise.is_compound = int(row["Is_Compound"] or 0)
            exercise.features = features

        db.commit()
        print(f"Импорт завершен. Создано: {created}, обновлено: {updated}.")
    except Exception as e:
        db.rollback()
        print(f"Произошла ошибка при импорте: {e}")
    finally:
        db.close()


if __name__ == "__main__":
    run_import()
