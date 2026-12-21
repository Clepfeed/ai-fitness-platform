import time

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sqlalchemy.orm import Session, selectinload

from app.models.models import DifficultyLevelWord, Exercise

_CACHE_TTL_SECONDS = 60
_cache: dict[str, object] = {"timestamp": 0.0, "dataframe": None}


def invalidate_exercises_cache() -> None:
    _cache["timestamp"] = 0.0
    _cache["dataframe"] = None


def get_exercises_dataframe(db: Session, use_cache: bool = True) -> pd.DataFrame:
    now = time.monotonic()
    cached = _cache["dataframe"]
    if use_cache and cached is not None and now - float(_cache["timestamp"]) < _CACHE_TTL_SECONDS:
        return cached  # type: ignore[return-value]

    exercises = (
        db.query(Exercise)
        .options(selectinload(Exercise.movement_patterns))
        .all()
    )
    if not exercises:
        return pd.DataFrame()

    data = []
    for ex in exercises:
        pattern_details = sorted(
            (
                {
                    "pattern": p.pattern,
                    "confidence": float(p.confidence),
                    "is_verified": bool(p.is_verified),
                }
                for p in ex.movement_patterns
            ),
            key=lambda item: item["confidence"],
            reverse=True,
        )
        row = {
            "id": ex.id,
            "Title": ex.title,
            "Desc": ex.desc,
            "Desc_Source": ex.desc_source,
            "Type": ex.type,
            "BodyPart": ex.body_part,
            "Equipment": ex.equipment,
            "Level": ex.level,
            "Is_Compound": ex.is_compound,
            # Список кодов — для фильтрации/баланса; details — для UI и confidence.
            "Movement_Patterns": [item["pattern"] for item in pattern_details],
            "Movement_Pattern_Details": pattern_details,
        }
        if ex.features:
            row.update(ex.features)
        data.append(row)

    df = pd.DataFrame(data)
    # desc в БД nullable: pandas превращает None в NaN, а Pydantic v2 не
    # принимает NaN для строковых полей ответа. Нормализуем пропуски заранее.
    df["Desc"] = df["Desc"].fillna("")

    # 1. Загружаем слова-модификаторы из БД
    diff_words = db.query(DifficultyLevelWord).all()
    complexity_keywords = {dw.word.lower(): dw.difficulty_mod for dw in diff_words}

    level_map = {"Beginner": 0, "Intermediate": 1, "Expert": 2}

    def adjust_score(row):
        score = level_map.get(row["Level"], 2)
        title_lower = str(row["Title"]).lower()
        for word, penalty in complexity_keywords.items():
            if word in title_lower:
                score += penalty
        return score

    # 2. Вычисляем динамическую сложность
    df["Base_Score"] = df["Level"].apply(lambda x: level_map.get(x, 2))
    df["Advanced_Score"] = df.apply(adjust_score, axis=1)

    # 3. Нормализация (MinMaxScaler), как было в прототипе
    scaler = MinMaxScaler()
    df["Level_Score"] = scaler.fit_transform(df[["Advanced_Score"]])

    if use_cache:
        _cache["dataframe"] = df
        _cache["timestamp"] = now

    return df
