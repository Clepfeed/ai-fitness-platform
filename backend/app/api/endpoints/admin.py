import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session, selectinload

from app.api.endpoints.users import get_current_admin
from app.api.utils import _parse_filter, paginate_query
from app.core.database import get_db
from app.core.security import get_password_hash
from app.models.models import (
    DifficultyLevelWord,
    Exercise,
    ExerciseMovementPattern,
    Injury,
    SystemSettings,
    User,
)
from app.schemas.low_code import (
    DifficultyWordCreate,
    DifficultyWordOut,
    DifficultyWordUpdate,
    ExerciseAdminOut,
    ExerciseCreate,
    ExercisePatternsUpdate,
    ExerciseUpdate,
    InjuryCreate,
    InjuryOut,
    InjuryUpdate,
    SystemSettingsCreate,
    SystemSettingsOut,
    SystemSettingsUpdate,
)
from app.schemas.user import UserAdminUpdate, UserCreate, UserOut
from app.services.data_bridge import invalidate_exercises_cache
from app.services.movement_classifier import get_classifier
from app.services.movement_patterns import is_known_pattern

logger = logging.getLogger(__name__)

# Весь админский роутер доступен только администраторам
router = APIRouter(dependencies=[Depends(get_current_admin)])


# ================= DIFFICULTY WORDS =================
@router.get("/difficulty-words", response_model=List[DifficultyWordOut])
def get_difficulty_words(
    response: Response,
    range_: str | None = Query(None, alias="range"),
    sort: str | None = None,
    filter_: str | None = Query(None, alias="filter"),
    db: Session = Depends(get_db),
):
    return paginate_query(
        db, DifficultyLevelWord, response, range_, sort, filter_,
        resource_name="words", search_fields=["word"],
    )


@router.get("/difficulty-words/{word_id}", response_model=DifficultyWordOut)
def get_difficulty_word(word_id: int, db: Session = Depends(get_db)):
    word = db.query(DifficultyLevelWord).filter(DifficultyLevelWord.id == word_id).first()
    if not word:
        raise HTTPException(status_code=404, detail="Word not found")
    return word


@router.post("/difficulty-words", response_model=DifficultyWordOut)
def create_difficulty_word(word_in: DifficultyWordCreate, db: Session = Depends(get_db)):
    existing = db.query(DifficultyLevelWord).filter(DifficultyLevelWord.word == word_in.word).first()
    if existing:
        raise HTTPException(status_code=400, detail="This word already exists")

    new_word = DifficultyLevelWord(word=word_in.word, difficulty_mod=word_in.difficulty_mod)
    db.add(new_word)
    db.commit()
    db.refresh(new_word)
    return new_word


@router.put("/difficulty-words/{word_id}", response_model=DifficultyWordOut)
def update_difficulty_word(word_id: int, word_in: DifficultyWordUpdate, db: Session = Depends(get_db)):
    word = db.query(DifficultyLevelWord).filter(DifficultyLevelWord.id == word_id).first()
    if not word:
        raise HTTPException(status_code=404, detail="Word not found")

    word.word = word_in.word
    word.difficulty_mod = word_in.difficulty_mod
    db.commit()
    db.refresh(word)
    return word


@router.delete("/difficulty-words/{word_id}")
def delete_difficulty_word(word_id: int, db: Session = Depends(get_db)):
    word = db.query(DifficultyLevelWord).filter(DifficultyLevelWord.id == word_id).first()
    if not word:
        raise HTTPException(status_code=404, detail="Word not found")

    db.delete(word)
    db.commit()
    return {"id": word_id, "message": "Deleted successfully"}


# ================= INJURIES =================
@router.get("/injuries", response_model=List[InjuryOut])
def get_injuries(
    response: Response,
    range_: str | None = Query(None, alias="range"),
    sort: str | None = None,
    filter_: str | None = Query(None, alias="filter"),
    db: Session = Depends(get_db),
):
    return paginate_query(
        db, Injury, response, range_, sort, filter_,
        resource_name="injuries", search_fields=["name", "word"],
    )


@router.post("/injuries", response_model=InjuryOut)
def create_injury(item_in: InjuryCreate, db: Session = Depends(get_db)):
    new_item = Injury(**item_in.model_dump())
    db.add(new_item)
    db.commit()
    db.refresh(new_item)
    return new_item


@router.get("/injuries/{injury_id}", response_model=InjuryOut)
def get_injury(injury_id: int, db: Session = Depends(get_db)):
    item = db.query(Injury).filter(Injury.id == injury_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Injury not found")
    return item


@router.put("/injuries/{injury_id}", response_model=InjuryOut)
def update_injury(injury_id: int, payload: InjuryUpdate, db: Session = Depends(get_db)):
    item = db.query(Injury).filter(Injury.id == injury_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Injury not found")

    item.name = payload.name
    item.word = payload.word
    db.commit()
    db.refresh(item)
    return item


@router.delete("/injuries/{injury_id}")
def delete_injury(injury_id: int, db: Session = Depends(get_db)):
    item = db.query(Injury).filter(Injury.id == injury_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Injury not found")

    db.delete(item)
    db.commit()
    return {"id": injury_id, "message": "Deleted"}


# ================= SYSTEM SETTINGS =================
@router.get("/settings", response_model=List[SystemSettingsOut])
def get_settings(
    response: Response,
    range_: str | None = Query(None, alias="range"),
    sort: str | None = None,
    filter_: str | None = Query(None, alias="filter"),
    db: Session = Depends(get_db),
):
    return paginate_query(
        db, SystemSettings, response, range_, sort, filter_,
        resource_name="settings", search_fields=["name"],
    )


@router.post("/settings", response_model=SystemSettingsOut)
def create_setting(item_in: SystemSettingsCreate, db: Session = Depends(get_db)):
    if item_in.is_active:
        db.query(SystemSettings).update({"is_active": False})
    new_item = SystemSettings(**item_in.model_dump())
    db.add(new_item)
    db.commit()
    db.refresh(new_item)
    return new_item


@router.get("/settings/{setting_id}", response_model=SystemSettingsOut)
def get_setting(setting_id: int, db: Session = Depends(get_db)):
    item = db.query(SystemSettings).filter(SystemSettings.id == setting_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Setting not found")
    return item


@router.put("/settings/{setting_id}", response_model=SystemSettingsOut)
def update_setting(setting_id: int, payload: SystemSettingsUpdate, db: Session = Depends(get_db)):
    item = db.query(SystemSettings).filter(SystemSettings.id == setting_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Setting not found")

    if payload.is_active:
        db.query(SystemSettings).update({"is_active": False})

    item.name = payload.name
    item.weight_body = payload.weight_body
    item.weight_equip = payload.weight_equip
    item.weight_level = payload.weight_level
    item.is_active = payload.is_active
    db.commit()
    db.refresh(item)
    return item


@router.delete("/settings/{setting_id}")
def delete_setting(setting_id: int, db: Session = Depends(get_db)):
    item = db.query(SystemSettings).filter(SystemSettings.id == setting_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Setting not found")

    db.delete(item)
    db.commit()
    return {"id": setting_id, "message": "Deleted"}


# ================= USERS =================
@router.get("/users", response_model=List[UserOut])
def get_users_list(
    response: Response,
    range_: str | None = Query(None, alias="range"),
    sort: str | None = None,
    filter_: str | None = Query(None, alias="filter"),
    db: Session = Depends(get_db),
):
    return paginate_query(
        db, User, response, range_, sort, filter_,
        resource_name="users", search_fields=["name", "email"],
    )


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(user_in: UserCreate, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == user_in.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Пользователь с таким email уже существует")

    new_user = User(
        name=user_in.name,
        email=user_in.email,
        password_hash=get_password_hash(user_in.password),
        role="user",
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user


@router.get("/users/{user_id}", response_model=UserOut)
def get_user(user_id: int, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.put("/users/{user_id}", response_model=UserOut)
def update_user(user_id: int, payload: UserAdminUpdate, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    data = payload.model_dump(exclude_unset=True)

    new_email = data.get("email")
    if new_email and new_email != user.email:
        existing = db.query(User).filter(User.email == new_email, User.id != user_id).first()
        if existing:
            raise HTTPException(status_code=400, detail="Пользователь с таким email уже существует")

    for field, value in data.items():
        setattr(user, field, value)

    db.commit()
    db.refresh(user)
    return user


# ================= EXERCISES =================
def _exercise_query(db: Session):
    return db.query(Exercise).options(selectinload(Exercise.movement_patterns))


def _get_exercise_or_404(db: Session, exercise_id: int) -> Exercise:
    item = _exercise_query(db).filter(Exercise.id == exercise_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Exercise not found")
    return item


def _replace_patterns(
    db: Session,
    exercise: Exercise,
    patterns: list[dict],
    is_verified: bool,
    model_version: str,
) -> None:
    """Идемпотентно заменяет паттерны упражнения."""
    db.query(ExerciseMovementPattern).filter(
        ExerciseMovementPattern.exercise_id == exercise.id
    ).delete(synchronize_session=False)

    seen: set[str] = set()
    for item in patterns:
        pattern = item["pattern"]
        if pattern in seen:
            continue
        seen.add(pattern)
        db.add(
            ExerciseMovementPattern(
                exercise_id=exercise.id,
                pattern=pattern,
                confidence=float(item.get("confidence") or 0.0),
                is_verified=bool(item.get("is_verified", is_verified)),
                model_version=item.get("model_version", model_version),
            )
        )
    db.flush()


def _apply_model_patterns(db: Session, exercise: Exercise) -> None:
    classifier = get_classifier()
    predicted = classifier.classify(exercise.title, exercise.desc)
    _replace_patterns(
        db,
        exercise,
        predicted,
        is_verified=False,
        model_version=classifier.model_version,
    )


@router.get("/exercises", response_model=List[ExerciseAdminOut])
def get_admin_exercises(
    response: Response,
    range_: str | None = Query(None, alias="range"),
    sort: str | None = None,
    filter_: str | None = Query(None, alias="filter"),
    db: Session = Depends(get_db),
):
    filters = _parse_filter(filter_)
    query = _exercise_query(db)

    pattern = filters.get("pattern")
    if pattern:
        query = query.filter(
            Exercise.movement_patterns.any(
                ExerciseMovementPattern.pattern == str(pattern)
            )
        )

    return paginate_query(
        db, Exercise, response, range_, sort, filter_,
        resource_name="exercises", search_fields=["title"], query=query,
    )


@router.post("/exercises", response_model=ExerciseAdminOut, status_code=201)
def create_admin_exercise(payload: ExerciseCreate, db: Session = Depends(get_db)):
    data = payload.model_dump()
    if not data.get("desc_source"):
        data["desc_source"] = "manual" if (data.get("desc") or "").strip() else None

    exercise = Exercise(**data)
    db.add(exercise)
    db.flush()

    try:
        _apply_model_patterns(db, exercise)
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        logger.exception("Auto-classification failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Упражнение не создано: модель классификации недоступна",
        ) from exc

    db.commit()
    invalidate_exercises_cache()
    return _get_exercise_or_404(db, exercise.id)


@router.put("/exercises/{ex_id}", response_model=ExerciseAdminOut)
def update_admin_exercise(
    ex_id: int, payload: ExerciseUpdate, db: Session = Depends(get_db)
):
    item = _get_exercise_or_404(db, ex_id)
    data = payload.model_dump(exclude_unset=True)
    for field, value in data.items():
        setattr(item, field, value)
    db.commit()
    invalidate_exercises_cache()
    return _get_exercise_or_404(db, ex_id)


@router.put("/exercises/{ex_id}/patterns", response_model=ExerciseAdminOut)
def update_exercise_patterns(
    ex_id: int, payload: ExercisePatternsUpdate, db: Session = Depends(get_db)
):
    item = _get_exercise_or_404(db, ex_id)

    unknown = [p.pattern for p in payload.patterns if not is_known_pattern(p.pattern)]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестные паттерны: {', '.join(unknown)}",
        )

    patterns = [
        {
            "pattern": p.pattern,
            "confidence": p.confidence if p.confidence is not None else 1.0,
            "is_verified": True,
            "model_version": "manual",
        }
        for p in payload.patterns
    ]
    _replace_patterns(db, item, patterns, is_verified=True, model_version="manual")
    db.commit()
    invalidate_exercises_cache()
    return _get_exercise_or_404(db, ex_id)


@router.post("/exercises/{ex_id}/reclassify", response_model=ExerciseAdminOut)
def reclassify_exercise(ex_id: int, db: Session = Depends(get_db)):
    item = _get_exercise_or_404(db, ex_id)
    try:
        _apply_model_patterns(db, item)
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        logger.exception("Reclassification failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Не удалось пересчитать паттерны: модель недоступна",
        ) from exc

    db.commit()
    invalidate_exercises_cache()
    return _get_exercise_or_404(db, ex_id)


@router.get("/exercises/{ex_id}", response_model=ExerciseAdminOut)
def get_admin_exercise(ex_id: int, db: Session = Depends(get_db)):
    return _get_exercise_or_404(db, ex_id)
