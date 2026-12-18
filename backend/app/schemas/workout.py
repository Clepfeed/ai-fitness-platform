from pydantic import BaseModel, Field
from typing import List, Literal, Optional


class GenerateWorkoutRequest(BaseModel):
    target_muscles: List[str] = Field(min_length=1)
    duration: int = Field(ge=15, le=180)
    user_level_str: Literal["Beginner", "Intermediate", "Expert"] = "Intermediate"
    equipment: List[str] = Field(default_factory=list)
    injuries: List[str] = Field(default_factory=list)
    # Опциональные предпочтения по паттернам движения (обратная совместимость).
    preferred_patterns: Optional[List[str]] = None


class MovementPatternOut(BaseModel):
    pattern: str
    confidence: float
    is_verified: bool = False


class ExerciseOut(BaseModel):
    id: int
    title: str
    desc: Optional[str] = ""
    desc_source: Optional[str] = None
    body_part: str
    equipment: str
    type: str
    slot_type: str
    movement_patterns: List[MovementPatternOut] = Field(default_factory=list)


class WorkoutResponse(BaseModel):
    error: bool
    message: Optional[str] = None
    plan: List[ExerciseOut] = []
    cooldown: List[ExerciseOut] = []


class FeedbackCreate(BaseModel):
    workout_item_id: int
    rating: int = Field(ge=-1, le=10)
    difficulty: Optional[str] = None
