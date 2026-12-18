from datetime import datetime
from typing import List, Optional
from sqlalchemy import String, Integer, Float, Boolean, ForeignKey, DateTime, Text, Index
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

# ================= M2M ТАБЛИЦЫ (Связи многие-ко-многим) =================
class UserEquipment(Base):
    __tablename__ = 'user_equipment'
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id', ondelete='CASCADE'), primary_key=True)
    equipment_id: Mapped[int] = mapped_column(ForeignKey('equipment.id', ondelete='CASCADE'), primary_key=True)

class UserInjury(Base):
    __tablename__ = 'user_injuries'
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id', ondelete='CASCADE'), primary_key=True)
    injury_id: Mapped[int] = mapped_column(ForeignKey('injuries.id', ondelete='CASCADE'), primary_key=True)

# ================= ОСНОВНЫЕ СУЩНОСТИ =================
class User(Base):
    __tablename__ = 'users'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    role: Mapped[str] = mapped_column(String(50), default="user") # user / admin
    password_hash: Mapped[str] = mapped_column(String(255))
    level: Mapped[Optional[str]] = mapped_column(String(50)) # Beginner, Intermediate, Expert

    # Отношения
    equipments: Mapped[List["Equipment"]] = relationship(secondary="user_equipment", backref="users")
    injuries: Mapped[List["Injury"]] = relationship(secondary="user_injuries", backref="users")
    saved_plans: Mapped[List["SavedPlan"]] = relationship(back_populates="user")
    workouts: Mapped[List["WorkoutHistory"]] = relationship(back_populates="user")

class Equipment(Base):
    __tablename__ = 'equipment'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    word: Mapped[str] = mapped_column(String(100))

class Injury(Base):
    __tablename__ = 'injuries'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    word: Mapped[str] = mapped_column(String(100))

class Exercise(Base):
    __tablename__ = 'exercises'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), index=True)
    desc: Mapped[Optional[str]] = mapped_column(Text)
    # Источник описания: original / free_exercise_db / llm_composed / ddgs_web /
    # gemini_search / not_found.
    desc_source: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    body_part: Mapped[str] = mapped_column(String(100))
    equipment: Mapped[str] = mapped_column(String(100))
    level: Mapped[str] = mapped_column(String(50))
    type: Mapped[str] = mapped_column(String(100))
    is_compound: Mapped[int] = mapped_column(Integer)
    # Сюда мы запакуем все one-hot столбцы из CSV
    features: Mapped[Optional[dict]] = mapped_column(JSONB)

    movement_patterns: Mapped[List["ExerciseMovementPattern"]] = relationship(
        back_populates="exercise",
        cascade="all, delete-orphan",
        order_by="ExerciseMovementPattern.id",
    )


class ExerciseMovementPattern(Base):
    """Предсказанные/подтверждённые биомеханические паттерны упражнения."""

    __tablename__ = 'exercise_movement_patterns'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    exercise_id: Mapped[int] = mapped_column(
        ForeignKey('exercises.id', ondelete='CASCADE'), index=True
    )
    pattern: Mapped[str] = mapped_column(String(50), index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str] = mapped_column(String(100), default="")

    exercise: Mapped["Exercise"] = relationship(back_populates="movement_patterns")

    __table_args__ = (
        Index('uq_exercise_movement_pattern', 'exercise_id', 'pattern', unique=True),
    )

# ================= ПЛАНЫ И ИСТОРИЯ =================
class SavedPlan(Base):
    __tablename__ = 'saved_plans'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id', ondelete='CASCADE'))
    plan_data: Mapped[dict] = mapped_column(JSONB) # {Duration, Level, muscles}

    user: Mapped["User"] = relationship(back_populates="saved_plans")

class WorkoutHistory(Base):
    __tablename__ = 'workout_history'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id', ondelete='CASCADE'))
    date: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    plan_data: Mapped[dict] = mapped_column(JSONB) # {Duration, Level, muscles}

    user: Mapped["User"] = relationship(back_populates="workouts")
    items: Mapped[List["WorkoutItem"]] = relationship(back_populates="workout")

class WorkoutItem(Base):
    __tablename__ = 'workout_items'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    workout_history_id: Mapped[int] = mapped_column(ForeignKey('workout_history.id', ondelete='CASCADE'))
    exercise_id: Mapped[int] = mapped_column(ForeignKey('exercises.id', ondelete='CASCADE'))
    order: Mapped[int] = mapped_column(Integer)
    slot_type: Mapped[str] = mapped_column(String(100))
    is_skipped: Mapped[bool] = mapped_column(Boolean, default=False)

    workout: Mapped["WorkoutHistory"] = relationship(back_populates="items")
    exercise: Mapped["Exercise"] = relationship()
    feedback: Mapped[Optional["Feedback"]] = relationship(back_populates="workout_item")

class Feedback(Base):
    __tablename__ = 'feedback'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id', ondelete='CASCADE'))
    workout_item_id: Mapped[int] = mapped_column(ForeignKey('workout_items.id', ondelete='CASCADE'), unique=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    rating: Mapped[int] = mapped_column(Integer)
    perceived_difficulty: Mapped[Optional[str]] = mapped_column(String(50))
    comment: Mapped[Optional[str]] = mapped_column(Text)

    workout_item: Mapped["WorkoutItem"] = relationship(back_populates="feedback")

# ================= НАСТРОЙКИ (LOW-CODE) =================
class DifficultyLevelWord(Base):
    __tablename__ = 'difficulty_level_words'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    word: Mapped[str] = mapped_column(String(100), unique=True)
    difficulty_mod: Mapped[float] = mapped_column(Float)

class SystemSettings(Base):
    __tablename__ = 'system_settings'
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    weight_body: Mapped[float] = mapped_column(Float, default=0.6)
    weight_equip: Mapped[float] = mapped_column(Float, default=0.3)
    weight_level: Mapped[float] = mapped_column(Float, default=0.4)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)