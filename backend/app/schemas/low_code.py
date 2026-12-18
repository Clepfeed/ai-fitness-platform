from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.workout import MovementPatternOut

class DifficultyWordBase(BaseModel):
    word: str
    difficulty_mod: float

class DifficultyWordCreate(DifficultyWordBase):
    pass

class DifficultyWordUpdate(DifficultyWordBase):
    pass

class DifficultyWordOut(DifficultyWordBase):
    id: int

    class Config:
        from_attributes = True

class InjuryBase(BaseModel):
    name: str
    word: str

class InjuryCreate(InjuryBase): pass
class InjuryUpdate(InjuryBase): pass
class InjuryOut(InjuryBase):
    id: int
    class Config: from_attributes = True

class SystemSettingsBase(BaseModel):
    name: str
    weight_body: float
    weight_equip: float
    weight_level: float
    is_active: bool

class SystemSettingsCreate(SystemSettingsBase): pass
class SystemSettingsUpdate(SystemSettingsBase): pass
class SystemSettingsOut(SystemSettingsBase):
    id: int
    class Config: from_attributes = True


# ================= EXERCISES (ADMIN) =================
class ExerciseAdminOut(BaseModel):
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


class ExerciseCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    desc: Optional[str] = None
    desc_source: Optional[str] = None
    body_part: str
    equipment: str
    level: str = "Beginner"
    type: str = "Strength"
    is_compound: int = 0
    features: Optional[dict] = None


class ExerciseUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    desc: Optional[str] = None
    desc_source: Optional[str] = None
    body_part: Optional[str] = None
    equipment: Optional[str] = None
    level: Optional[str] = None
    type: Optional[str] = None
    is_compound: Optional[int] = None
    features: Optional[dict] = None


class PatternInput(BaseModel):
    pattern: str = Field(min_length=1, max_length=50)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_verified: bool = True


class ExercisePatternsUpdate(BaseModel):
    patterns: List[PatternInput] = Field(default_factory=list)
