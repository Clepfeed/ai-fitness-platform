from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.workout import MovementPatternOut


class ExerciseCatalogOut(BaseModel):
    id: int
    title: str
    desc: Optional[str] = None
    desc_source: Optional[str] = None
    body_part: str
    equipment: str
    level: str
    type: str
    is_compound: int = 0
    movement_patterns: List[MovementPatternOut] = Field(default_factory=list)

    class Config:
        from_attributes = True
