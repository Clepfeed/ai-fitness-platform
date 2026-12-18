from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import or_
from sqlalchemy.orm import Session, selectinload

from app.api.utils import set_pagination_headers
from app.core.database import get_db
from app.models.models import Exercise, ExerciseMovementPattern
from app.schemas.exercise import ExerciseCatalogOut

router = APIRouter()


@router.get("", response_model=List[ExerciseCatalogOut])
def list_exercises(
    response: Response,
    q: Optional[str] = Query(None, description="Поиск по названию и описанию"),
    body_part: Optional[str] = Query(None),
    equipment: Optional[str] = Query(None),
    pattern: Optional[str] = Query(None, description="Код паттерна движения"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    query = db.query(Exercise).options(selectinload(Exercise.movement_patterns))

    if q:
        like = f"%{q.strip()}%"
        query = query.filter(
            or_(Exercise.title.ilike(like), Exercise.desc.ilike(like))
        )
    if body_part:
        query = query.filter(Exercise.body_part.ilike(f"%{body_part.strip()}%"))
    if equipment:
        query = query.filter(Exercise.equipment.ilike(f"%{equipment.strip()}%"))
    if pattern:
        query = query.filter(
            Exercise.movement_patterns.any(
                ExerciseMovementPattern.pattern == pattern.strip()
            )
        )

    total = query.count()
    items = (
        query.order_by(Exercise.id.asc()).offset(skip).limit(limit).all()
    )
    set_pagination_headers(response, total, skip, limit, "exercises")
    return items


@router.get("/{exercise_id}", response_model=ExerciseCatalogOut)
def get_exercise(exercise_id: int, db: Session = Depends(get_db)):
    item = (
        db.query(Exercise)
        .options(selectinload(Exercise.movement_patterns))
        .filter(Exercise.id == exercise_id)
        .first()
    )
    if not item:
        raise HTTPException(status_code=404, detail="Exercise not found")
    return item
