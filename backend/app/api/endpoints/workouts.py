import math
from datetime import timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session, selectinload

from app.api.endpoints.users import get_current_user
from app.core.database import get_db
from app.models.models import Exercise, Feedback, Injury, SystemSettings, User, WorkoutHistory, WorkoutItem
from app.schemas.workout import FeedbackCreate, GenerateWorkoutRequest, WorkoutResponse
from app.services.data_bridge import get_exercises_dataframe
from app.services.filters import SafetyFilter
from app.services.movement_patterns import movement_pattern_catalog
from app.services.template_engine import TemplateEngine

router = APIRouter()


def _safe_text(value, default: str = "") -> str:
    """Преобразует значение в строку, заменяя None/NaN на default."""
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    return str(value)


def _optional_text(value) -> str | None:
    """Преобразует значение в Optional[str], заменяя None/NaN на None."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return str(value)


def _patterns_for_response(row) -> list[dict]:
    details = row.get("Movement_Pattern_Details")
    if isinstance(details, (list, tuple)):
        patterns = []
        for item in details:
            if not isinstance(item, dict) or not item.get("pattern"):
                continue
            patterns.append({
                "pattern": str(item["pattern"]),
                "confidence": float(item.get("confidence", 0.0) or 0.0),
                "is_verified": bool(item.get("is_verified", False)),
            })
        return patterns
    patterns = row.get("Movement_Patterns")
    if not isinstance(patterns, (list, tuple, set)):
        return []
    return [
        {"pattern": str(pattern), "confidence": 0.0, "is_verified": False}
        for pattern in patterns
        if pattern
    ]


@router.get("/form-data")
def get_form_data(db: Session = Depends(get_db)):
    muscles = db.query(Exercise.body_part).distinct().all()
    equipment = db.query(Exercise.equipment).distinct().all()
    injuries = db.query(Injury.name).all()
    return {
        "muscles": sorted([m[0] for m in muscles if m[0]]),
        "equipment": sorted([e[0] for e in equipment if e[0] and e[0] != "Body Only"]),
        "injuries": sorted([i[0] for i in injuries if i[0]]),
        "movement_patterns": movement_pattern_catalog(),
    }


@router.post("/generate", response_model=WorkoutResponse)
def generate_workout_plan(
    request: GenerateWorkoutRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    df_all = get_exercises_dataframe(db)
    if df_all.empty:
        raise HTTPException(status_code=500, detail="База пуста")

    db_injuries = db.query(Injury).all()
    injury_mapping = {inj.name: inj.word for inj in db_injuries}

    settings = db.query(SystemSettings).filter(SystemSettings.is_active == True).first()  # noqa: E712
    weights = (
        {"body": settings.weight_body, "equip": settings.weight_equip, "level": settings.weight_level}
        if settings
        else None
    )

    valid_muscles = {row[0] for row in db.query(Exercise.body_part).distinct().all() if row[0]}
    unknown_muscles = sorted(set(request.target_muscles) - valid_muscles)
    if unknown_muscles:
        return WorkoutResponse(
            error=True,
            message=f"Неизвестные группы мышц: {', '.join(unknown_muscles)}",
        )

    safety = SafetyFilter(df_all, injury_mapping)
    df_filtered = safety.filter_data(request.equipment, request.injuries)
    if df_filtered.empty:
        return WorkoutResponse(error=True, message="Нет упражнений.")

    level_map = {"Beginner": 0.0, "Intermediate": 0.5, "Expert": 1.0}
    calculated_level_val = level_map.get(request.user_level_str, 0.5)

    engine = TemplateEngine(df_filtered, weights)
    result = engine.generate_workout(
        request.target_muscles,
        request.duration,
        calculated_level_val,
        request.user_level_str,
        preferred_patterns=request.preferred_patterns,
    )
    if result["error"]:
        return WorkoutResponse(error=True, message=result["message"])
    if result["plan"].empty:
        return WorkoutResponse(
            error=True,
            message="Не удалось подобрать упражнения под заданные условия. Измените параметры.",
        )

    plan_list = []
    try:
        history = WorkoutHistory(user_id=current_user.id, plan_data=request.model_dump())
        db.add(history)
        db.flush()

        for idx, row in enumerate(result["plan"].to_dict("records")):
            item = WorkoutItem(
                workout_history_id=history.id,
                exercise_id=int(row["id"]),
                order=idx + 1,
                slot_type=row.get("Slot_Type", ""),
            )
            db.add(item)
            db.flush()

            plan_list.append({
                "id": item.id,
                "title": _safe_text(row.get("Title")),
                "desc": _safe_text(row.get("Desc")),
                "desc_source": _optional_text(row.get("Desc_Source")),
                "body_part": _safe_text(row.get("BodyPart")),
                "equipment": _safe_text(row.get("Equipment")),
                "type": _safe_text(row.get("Type")),
                "slot_type": _safe_text(row.get("Slot_Type")),
                "movement_patterns": _patterns_for_response(row),
            })

        # Заминку в БД не пишем, отдаём только в ответе.
        cooldown_list = []
        if not result["cooldown"].empty:
            for r in result["cooldown"].to_dict("records"):
                cooldown_list.append({
                    "id": r.get("id", 0),
                    "title": _safe_text(r.get("Title")),
                    "desc": _safe_text(r.get("Desc")),
                    "desc_source": _optional_text(r.get("Desc_Source")),
                    "body_part": _safe_text(r.get("BodyPart")),
                    "equipment": _safe_text(r.get("Equipment"), "Body Only"),
                    "type": _safe_text(r.get("Type"), "Stretching"),
                    "slot_type": _safe_text(r.get("Slot_Type"), "Растяжка (Cool-down)"),
                    "movement_patterns": _patterns_for_response(r),
                })

        # Валидируем ответ до commit: при ошибке сериализации не должно
        # оставаться «осиротевшей» записи истории тренировки.
        response = WorkoutResponse(error=False, plan=plan_list, cooldown=cooldown_list)
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="Не удалось сохранить тренировку")

    return response


@router.post("/feedback")
def submit_feedback(
    feedback: FeedbackCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    item = (
        db.query(WorkoutItem)
        .join(WorkoutHistory, WorkoutItem.workout_history_id == WorkoutHistory.id)
        .filter(
            WorkoutItem.id == feedback.workout_item_id,
            WorkoutHistory.user_id == current_user.id,
        )
        .first()
    )
    if not item:
        raise HTTPException(status_code=404, detail="Упражнение не найдено")

    existing = (
        db.query(Feedback)
        .filter(
            Feedback.workout_item_id == item.id,
            Feedback.user_id == current_user.id,
        )
        .first()
    )

    if existing:
        existing.rating = feedback.rating
        existing.perceived_difficulty = feedback.difficulty
    else:
        db.add(Feedback(
            user_id=current_user.id,
            workout_item_id=item.id,
            rating=feedback.rating,
            perceived_difficulty=feedback.difficulty,
        ))

    # Оценка -1 означает «пропустить»; положительная оценка снимает пометку
    item.is_skipped = feedback.rating == -1

    db.commit()
    return {"success": True}


@router.get("/history")
def get_workout_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    history = (
        db.query(WorkoutHistory)
        .options(selectinload(WorkoutHistory.items).selectinload(WorkoutItem.exercise))
        .filter(WorkoutHistory.user_id == current_user.id)
        .order_by(WorkoutHistory.date.desc())
        .all()
    )
    result = []
    for h in history:
        exercises = [
            {"title": item.exercise.title, "skipped": item.is_skipped}
            for item in h.items
        ]

        result.append({
            "id": h.id,
            "date": h.date.replace(tzinfo=timezone.utc).isoformat(),
            "duration": h.plan_data.get("duration", 0),
            "muscles": h.plan_data.get("target_muscles", []),
            "level": h.plan_data.get("user_level_str", ""),
            "exercises_count": len(h.items),
            "exercises": exercises,
        })
    return result
