"""Этап 5: большой профильный прогон интеграции паттернов движения.

Что делает
----------
1. Строит большое пространство «анкет»: уровень, длительность, целевые мышцы,
   инвентарь, травмы, цель и предпочтённые паттерны.
2. Для каждой анкеты генерирует тренировку тремя вариантами:
   * ``legacy`` — старый TemplateEngine (только BodyPart / Is_Compound /
     Type='Stretching', без паттернов);
   * ``pattern_balance`` — новый TemplateEngine с биомеханическим балансом,
     но без пользовательских предпочтений;
   * ``pattern_preferred`` — новый TemplateEngine + ``preferred_patterns``.
3. Считает метрики: покрытие слотов и мышц, pattern coverage, push/pull и
   knee/hip дисбаланс, дубликаты паттернов, preferred-hits, safety violations,
   cool-down mobility, latency.
4. Сохраняет:
   - ``research/artifacts/tables/stage_05_integration_profiles.csv``
   - ``research/artifacts/tables/stage_05_integration_summary.csv``
   - ``research/artifacts/tables/stage_05_integration_comparison.csv``
   - ``research/artifacts/tables/stage_05_integration_by_level.csv``
   - ``research/artifacts/tables/stage_05_integration_by_duration.csv``
   - ``research/artifacts/tables/stage_05_integration_by_goal.csv``
   - ``research/artifacts/predictions/stage_05_generated_plans.jsonl``
   - ``research/artifacts/predictions/stage_05_showcase_plans.json``
   - ``research/reports/stage_05_integration_report.md``

Запуск из корня проекта (backend venv):
    backend\\venv\\Scripts\\python.exe research/scripts/eval_stage5_integration.py --profiles 600

Для быстрой проверки:
    ... eval_stage5_integration.py --profiles 60
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
RESEARCH_DIR = PROJECT_ROOT / "research"
TABLES_DIR = RESEARCH_DIR / "artifacts" / "tables"
PREDICTIONS_DIR = RESEARCH_DIR / "artifacts" / "predictions"
REPORTS_DIR = RESEARCH_DIR / "reports"
for _dir in (TABLES_DIR, PREDICTIONS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# .env и app.* ищем относительно backend.
os.chdir(BACKEND_DIR)
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import SessionLocal  # noqa: E402
from app.models.models import Injury, SystemSettings  # noqa: E402
from app.services.data_bridge import (  # noqa: E402
    get_exercises_dataframe,
    invalidate_exercises_cache,
)
from app.services.filters import SafetyFilter  # noqa: E402
from app.services.movement_patterns import (  # noqa: E402
    HIP_PATTERNS,
    KNEE_PATTERNS,
    PULL_PATTERNS,
    PUSH_PATTERNS,
)
from app.services.recommender import RecommenderSystem  # noqa: E402
from app.services.template_engine import (  # noqa: E402
    TemplateEngine,
    _patterns_of,
    _primary_pattern,
)

RANDOM_SEED = 42
LEVELS = ["Beginner", "Intermediate", "Expert"]
DURATIONS = [30, 45, 60, 90, 120]
LEVEL_VALUE = {"Beginner": 0.0, "Intermediate": 0.5, "Expert": 1.0}

MUSCLE_COMBOS: List[Tuple[str, List[str]]] = [
    ("chest", ["Chest"]),
    ("back", ["Middle Back"]),
    ("quads", ["Quadriceps"]),
    ("shoulders", ["Shoulders"]),
    ("arms", ["Biceps", "Triceps"]),
    ("push_upper", ["Chest", "Shoulders", "Triceps"]),
    ("pull_upper", ["Middle Back", "Lats", "Biceps"]),
    ("chest_back", ["Chest", "Middle Back"]),
    ("legs_3", ["Quadriceps", "Hamstrings", "Glutes"]),
    ("legs_4", ["Quadriceps", "Hamstrings", "Glutes", "Calves"]),
    ("core", ["Abdominals", "Lower Back"]),
    ("full_body", ["Chest", "Middle Back", "Quadriceps", "Abdominals"]),
    ("posterior", ["Hamstrings", "Glutes", "Lower Back"]),
    ("upper_full", ["Chest", "Shoulders", "Middle Back", "Biceps", "Triceps"]),
]

EQUIPMENT_SETS: List[Tuple[str, List[str]]] = [
    ("bodyweight", []),
    ("home", ["Dumbbell", "Bands", "Kettlebells", "Exercise Ball"]),
    ("gym", ["Barbell", "Dumbbell", "Cable", "Machine", "E-Z Curl Bar"]),
    ("mixed", ["Dumbbell", "Barbell", "Kettlebells", "Medicine Ball"]),
]

GOALS = ["strength", "hypertrophy", "conditioning", "mobility"]

BASE_PREFERRED: Dict[str, List[str]] = {
    "chest": ["horizontal_push", "vertical_push"],
    "back": ["horizontal_pull", "vertical_pull"],
    "quads": ["knee_dominant", "lunge_unilateral"],
    "shoulders": ["vertical_push", "horizontal_push"],
    "arms": ["local_isolation"],
    "push_upper": ["horizontal_push", "vertical_push", "local_isolation"],
    "pull_upper": ["horizontal_pull", "vertical_pull", "local_isolation"],
    "chest_back": ["horizontal_push", "horizontal_pull", "core_anti_movement"],
    "legs_3": ["knee_dominant", "hip_dominant", "lunge_unilateral"],
    "legs_4": ["knee_dominant", "hip_dominant", "lunge_unilateral"],
    "core": ["core_anti_movement", "rotation_spiral", "core_flexion_ext"],
    "full_body": [
        "knee_dominant",
        "horizontal_push",
        "horizontal_pull",
        "core_anti_movement",
    ],
    "posterior": ["hip_dominant", "horizontal_pull", "core_anti_movement"],
    "upper_full": ["horizontal_push", "vertical_pull", "local_isolation"],
}

GOAL_EXTRA: Dict[str, List[str]] = {
    "strength": [],
    "hypertrophy": ["local_isolation"],
    "conditioning": ["carry_locomotion", "explosive_plyometric"],
    "mobility": ["mobility_stretch", "core_anti_movement"],
}

FAMILIES: Dict[str, set] = {
    "lower": {"knee_dominant", "hip_dominant", "lunge_unilateral"},
    "push": set(PUSH_PATTERNS),
    "pull": set(PULL_PATTERNS),
    "core": {"core_flexion_ext", "core_anti_movement"},
    "rotation": {"rotation_spiral"},
    "carry": {"carry_locomotion"},
    "explosive": {"explosive_plyometric"},
    "mobility": {"mobility_stretch"},
    "isolation": {"local_isolation"},
}


# ---------------------------------------------------------------------------
# Legacy TemplateEngine (точная копия логики до Этапа 5)
# ---------------------------------------------------------------------------
class LegacyTemplateEngine:
    def __init__(self, df, weights=None):
        self.df = df
        self.weights = weights
        self.recommender = RecommenderSystem(df, weights)

    def calculate_slots(self, duration_minutes, user_level_str):
        WARMUP_TIME = 15
        COOLDOWN_TIME = 10 if duration_minutes >= 90 else 0
        available_time = duration_minutes - WARMUP_TIME - COOLDOWN_TIME
        sets_map = {"Beginner": 3, "Intermediate": 3, "Expert": 4}
        n_sets = sets_map.get(user_level_str, 3)
        time_per_ex = (n_sets * 2) + 3
        n_slots = int(available_time // time_per_ex)
        return max(1, min(n_slots, 15))

    def generate_workout(self, target_muscles, duration, user_level_val, user_level_str):
        total_slots = self.calculate_slots(duration, user_level_str)
        if total_slots < len(target_muscles):
            return {
                "error": True,
                "message": (
                    f"Время ({duration} мин) слишком короткое для "
                    f"{len(target_muscles)} групп мышц."
                ),
            }

        slots_per_muscle = total_slots // len(target_muscles)
        extra_slots = total_slots % len(target_muscles)
        used_ids = set()
        exercises_by_muscle = {muscle: [] for muscle in target_muscles}

        for i, muscle in enumerate(target_muscles):
            target_count = slots_per_muscle + (1 if i < extra_slots else 0)
            plan_compound = target_count // 2
            if plan_compound < 1 and target_count > 0:
                plan_compound = 1

            df_comp = self.df[
                (self.df["Is_Compound"] == 1) & (self.df["BodyPart"] == muscle)
            ]
            found_compound_count = 0
            if not df_comp.empty:
                rec_sys_comp = RecommenderSystem(df_comp, self.weights)
                recs_comp = rec_sys_comp.get_recommendations(
                    muscle, user_level_val, top_k=plan_compound * 5
                )
                for _, row in recs_comp.iterrows():
                    if found_compound_count >= plan_compound:
                        break
                    if row["Title"] not in used_ids:
                        row["Slot_Type"] = "Базовое (Compound)"
                        row["Target_Muscle"] = muscle
                        exercises_by_muscle[muscle].append(row)
                        used_ids.add(row["Title"])
                        found_compound_count += 1

            n_isolation_needed = target_count - found_compound_count
            if n_isolation_needed > 0:
                df_iso = self.df[
                    (self.df["Is_Compound"] == 0) & (self.df["BodyPart"] == muscle)
                ]
                if not df_iso.empty:
                    rec_sys_iso = RecommenderSystem(df_iso, self.weights)
                    recs_iso = rec_sys_iso.get_recommendations(
                        muscle, user_level_val, top_k=n_isolation_needed * 5
                    )
                    found_iso_count = 0
                    for _, row in recs_iso.iterrows():
                        if found_iso_count >= n_isolation_needed:
                            break
                        if row["Title"] not in used_ids:
                            row["Slot_Type"] = "Изолирующее (Isolation)"
                            row["Target_Muscle"] = muscle
                            exercises_by_muscle[muscle].append(row)
                            used_ids.add(row["Title"])
                            found_iso_count += 1

        final_workout_list = []
        max_len = (
            max(len(exs) for exs in exercises_by_muscle.values())
            if exercises_by_muscle
            else 0
        )
        for i in range(max_len):
            for muscle in target_muscles:
                ex_list = exercises_by_muscle[muscle]
                if i < len(ex_list):
                    final_workout_list.append(ex_list[i])

        cooldown_list = []
        for muscle in target_muscles:
            df_stretch = self.df[
                (self.df["Type"] == "Stretching") & (self.df["BodyPart"] == muscle)
            ]
            if not df_stretch.empty:
                rec_stretch = RecommenderSystem(df_stretch, self.weights)
                best_stretch = rec_stretch.get_recommendations(
                    muscle, user_level_val, top_k=1
                )
                if not best_stretch.empty:
                    row = best_stretch.iloc[0].copy()
                    row["Slot_Type"] = "Растяжка (Cool-down)"
                    cooldown_list.append(row)

        return {
            "error": False,
            "plan": pd.DataFrame(final_workout_list),
            "cooldown": pd.DataFrame(cooldown_list),
        }


# ---------------------------------------------------------------------------
# Построение анкет
# ---------------------------------------------------------------------------
def calculate_slots(duration: int, level: str) -> int:
    WARMUP_TIME = 15
    COOLDOWN_TIME = 10 if duration >= 90 else 0
    available_time = duration - WARMUP_TIME - COOLDOWN_TIME
    n_sets = {"Beginner": 3, "Intermediate": 3, "Expert": 4}.get(level, 3)
    time_per_ex = (n_sets * 2) + 3
    return max(1, min(int(available_time // time_per_ex), 15))


def build_injury_sets(db) -> List[Tuple[str, List[str]]]:
    by_word = {injury.word: injury.name for injury in db.query(Injury).all()}
    knee = by_word.get("Knee_Load")
    spine = by_word.get("Spine_Load")
    shoulder = by_word.get("Overhead_Mvmt")
    sets: List[Tuple[str, List[str]]] = [("none", [])]
    if knee:
        sets.append(("knee", [knee]))
    if spine:
        sets.append(("spine", [spine]))
    if shoulder:
        sets.append(("shoulder", [shoulder]))
    if knee and shoulder:
        sets.append(("knee_shoulder", [knee, shoulder]))
    return sets


def preferred_for(combo_key: str, goal: str) -> List[str]:
    patterns = list(BASE_PREFERRED.get(combo_key, []))
    patterns += GOAL_EXTRA.get(goal, [])
    # dedupe, сохраняя порядок, и ограничиваем 5 паттернами
    return list(dict.fromkeys(patterns))[:5]


def build_profiles(
    profiles_count: int,
    seed: int,
    injury_sets: Sequence[Tuple[str, List[str]]],
) -> List[dict]:
    rng = random.Random(seed)
    all_valid: List[dict] = []
    for level in LEVELS:
        for duration in DURATIONS:
            slots = calculate_slots(duration, level)
            for combo_key, muscles in MUSCLE_COMBOS:
                if slots < len(muscles):
                    continue
                for equip_key, equipment in EQUIPMENT_SETS:
                    for injury_key, injuries in injury_sets:
                        all_valid.append(
                            {
                                "level": level,
                                "duration": duration,
                                "combo": combo_key,
                                "target_muscles": list(muscles),
                                "equipment_profile": equip_key,
                                "equipment": list(equipment),
                                "injury_profile": injury_key,
                                "injuries": list(injuries),
                                "expected_slots": slots,
                            }
                        )

    # Стратификация по (level, duration), чтобы не потерять редкие ячейки.
    cells: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for item in all_valid:
        cells[(item["level"], item["duration"])].append(item)

    per_cell = max(1, math.ceil(profiles_count / len(cells)))
    selected: List[dict] = []
    leftovers: List[dict] = []
    for key in sorted(cells):
        bucket = cells[key]
        rng.shuffle(bucket)
        selected.extend(bucket[:per_cell])
        leftovers.extend(bucket[per_cell:])

    if len(selected) < profiles_count:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: profiles_count - len(selected)])

    rng.shuffle(selected)
    selected = selected[:profiles_count]

    for idx, item in enumerate(selected, start=1):
        goal = GOALS[(idx - 1) % len(GOALS)]
        item["id"] = f"P{idx:04d}"
        item["goal"] = goal
        item["preferred_patterns"] = preferred_for(item["combo"], goal)
    return selected


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------
def _family_set(patterns: Iterable[str]) -> set:
    result = set()
    for family, members in FAMILIES.items():
        if set(patterns) & members:
            result.add(family)
    return result


def _safety_violations(
    plan: pd.DataFrame,
    valid_equipment: set,
    injury_mapping: dict,
    profile_injuries: Sequence[str],
) -> int:
    violations = 0
    for _, row in plan.iterrows():
        if row.get("Equipment") not in valid_equipment:
            violations += 1
        for injury in profile_injuries:
            column = injury_mapping.get(injury)
            if column and column in row.index and int(row.get(column) or 0) == 1:
                violations += 1
    return violations


def evaluate_plan(
    profile: dict,
    variant: str,
    plan: pd.DataFrame,
    cooldown: pd.DataFrame,
    elapsed_ms: float,
    valid_equipment: set,
    injury_mapping: dict,
) -> dict:
    base = {
        "profile_id": profile["id"],
        "variant": variant,
        "level": profile["level"],
        "duration": profile["duration"],
        "combo": profile["combo"],
        "goal": profile["goal"],
        "equipment_profile": profile["equipment_profile"],
        "injury_profile": profile["injury_profile"],
        "preferred_patterns": ";".join(profile["preferred_patterns"]),
        "generation_ms": elapsed_ms,
        "status": "ok",
    }
    if plan is None or plan.empty:
        base.update({"status": "no_plan"})
        return base

    patterns: List[str] = []
    primaries: List[Optional[str]] = []
    for _, row in plan.iterrows():
        patterns.extend(_patterns_of(row))
        primaries.append(_primary_pattern(row))

    primary_sequence = [p for p in primaries if p]
    adjacent_primary_duplicates = sum(
        1
        for i in range(1, len(primary_sequence))
        if primary_sequence[i] == primary_sequence[i - 1]
    )
    counts = Counter(primary_sequence)
    push = sum(counts[p] for p in PUSH_PATTERNS)
    pull = sum(counts[p] for p in PULL_PATTERNS)
    knee = sum(counts[p] for p in KNEE_PATTERNS)
    hip = sum(counts[p] for p in HIP_PATTERNS)

    unique_patterns = set(patterns)
    families = _family_set(patterns)
    preferred = set(profile["preferred_patterns"])
    preferred_hits = sum(1 for pattern in patterns if pattern in preferred)
    preferred_covered = unique_patterns & preferred

    target_muscles = set(profile["target_muscles"])
    covered_muscles = {
        row.get("BodyPart") for _, row in plan.iterrows() if row.get("BodyPart") in target_muscles
    }

    cooldown_patterns = []
    cooldown_mobility_hits = 0
    for _, row in cooldown.iterrows():
        row_patterns = _patterns_of(row)
        cooldown_patterns.extend(row_patterns)
        if "mobility_stretch" in row_patterns:
            cooldown_mobility_hits += 1
    cooldown_ok = all(
        (row.get("Type") == "Stretching")
        or ("mobility_stretch" in _patterns_of(row))
        for _, row in cooldown.iterrows()
    ) if not cooldown.empty else True

    base.update(
        {
            "exercises": len(plan),
            "expected_slots": profile["expected_slots"],
            "slot_fulfillment": min(1.0, len(plan) / profile["expected_slots"]),
            "muscle_coverage": len(covered_muscles) / max(1, len(target_muscles)),
            "pattern_assignments": len(patterns),
            "unique_patterns": len(unique_patterns),
            "duplicate_pattern_occurrences": len(patterns) - len(unique_patterns),
            "duplicate_pattern_rate": (
                (len(patterns) - len(unique_patterns)) / len(patterns)
                if patterns
                else 0.0
            ),
            "family_coverage": len(families) / len(FAMILIES),
            "adjacent_primary_duplicates": adjacent_primary_duplicates,
            "push": push,
            "pull": pull,
            "push_pull_abs_diff": abs(push - pull),
            "knee": knee,
            "hip": hip,
            "knee_hip_abs_diff": abs(knee - hip),
            "preferred_hits": preferred_hits,
            "preferred_coverage": (
                len(preferred_covered) / len(preferred) if preferred else 0.0
            ),
            "cooldown_count": len(cooldown),
            "cooldown_mobility_hits": cooldown_mobility_hits,
            "cooldown_ok": cooldown_ok,
            "safety_violations": _safety_violations(
                plan, valid_equipment, injury_mapping, profile["injuries"]
            ),
            "primary_sequence": " > ".join(primary_sequence),
        }
    )
    return base


# ---------------------------------------------------------------------------
# Агрегация
# ---------------------------------------------------------------------------
METRICS = [
    "slot_fulfillment",
    "muscle_coverage",
    "pattern_assignments",
    "unique_patterns",
    "duplicate_pattern_rate",
    "family_coverage",
    "adjacent_primary_duplicates",
    "push_pull_abs_diff",
    "knee_hip_abs_diff",
    "preferred_hits",
    "preferred_coverage",
    "cooldown_mobility_hits",
    "safety_violations",
    "generation_ms",
]

LOWER_IS_BETTER = {
    "duplicate_pattern_rate",
    "adjacent_primary_duplicates",
    "push_pull_abs_diff",
    "knee_hip_abs_diff",
    "safety_violations",
    "generation_ms",
}

VARIANT_LABELS = {
    "legacy": "Legacy (до паттернов)",
    "pattern_balance": "Pattern balance (без preferred)",
    "pattern_preferred": "Pattern + preferred",
}


def summary_for(df: pd.DataFrame, group_cols: Optional[List[str]] = None) -> pd.DataFrame:
    group_cols = group_cols or []
    rows = []
    grouped = df.groupby(group_cols, dropna=False) if group_cols else [((), df)]
    for key, sub in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        ok = sub[sub["status"] == "ok"]
        row = {col: value for col, value in zip(group_cols, key)}
        row.update(
            {
                "n_profiles": len(sub),
                "n_ok": len(ok),
                "success_rate": len(ok) / len(sub) if len(sub) else 0.0,
            }
        )
        for metric in METRICS:
            row[metric] = float(ok[metric].mean()) if len(ok) and metric in ok else float("nan")
        row["p95_generation_ms"] = (
            float(ok["generation_ms"].quantile(0.95)) if len(ok) else float("nan")
        )
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, n_resamples: int = 1000, seed: int = RANDOM_SEED) -> Tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [
        float(np.mean(rng.choice(values, size=len(values), replace=True)))
        for _ in range(n_resamples)
    ]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def paired_comparison(
    df: pd.DataFrame,
    first: str,
    second: str,
) -> pd.DataFrame:
    first_df = df[(df["variant"] == first) & (df["status"] == "ok")].set_index("profile_id")
    second_df = df[(df["variant"] == second) & (df["status"] == "ok")].set_index("profile_id")
    common = sorted(set(first_df.index) & set(second_df.index))
    rows = []
    for metric in METRICS:
        a = first_df.loc[common, metric].to_numpy(dtype=float)
        b = second_df.loc[common, metric].to_numpy(dtype=float)
        diff = b - a
        ci_low, ci_high = bootstrap_ci(diff)
        lower_better = metric in LOWER_IS_BETTER
        if abs(float(np.mean(diff))) < 1e-12:
            verdict = "="
        elif (float(np.mean(diff)) < 0) == lower_better:
            verdict = "лучше"
        else:
            verdict = "хуже"
        rows.append(
            {
                "metric": metric,
                "n_pairs": len(common),
                "first": first,
                "second": second,
                "mean_first": float(np.mean(a)) if len(a) else float("nan"),
                "mean_second": float(np.mean(b)) if len(b) else float("nan"),
                "mean_delta_second_minus_first": float(np.mean(diff)) if len(diff) else float("nan"),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Markdown / сохранение
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if df.empty:
        return "_Нет данных._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                if math.isnan(value):
                    cells.append("—")
                else:
                    cells.append(f"{value:{floatfmt}}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plan_to_records(plan: pd.DataFrame) -> List[dict]:
    records = []
    for _, row in plan.iterrows():
        records.append(
            {
                "title": row.get("Title"),
                "body_part": row.get("BodyPart"),
                "equipment": row.get("Equipment"),
                "slot_type": row.get("Slot_Type"),
                "patterns": [
                    {
                        "pattern": item.get("pattern"),
                        "confidence": round(float(item.get("confidence", 0.0)), 4),
                    }
                    for item in (row.get("Movement_Pattern_Details") or [])
                ],
            }
        )
    return records


def choose_showcase(profiles: List[dict]) -> List[dict]:
    """Подбирает 4 разнообразных примера, постепенно ослабляя критерии."""
    wanted = [
        ("Intermediate", 60, "chest_back", "strength"),
        ("Beginner", 45, "legs_3", "hypertrophy"),
        ("Expert", 90, "full_body", "conditioning"),
        ("Intermediate", 60, "core", "mobility"),
    ]
    chosen: List[dict] = []
    for level, duration, combo, goal in wanted:
        candidates = [p for p in profiles if p not in chosen]
        predicates = [
            lambda p: p["level"] == level and p["duration"] == duration
            and p["combo"] == combo and p["goal"] == goal,
            lambda p: p["combo"] == combo and p["goal"] == goal,
            lambda p: p["level"] == level and p["goal"] == goal,
            lambda p: p["goal"] == goal,
            lambda p: True,
        ]
        for predicate in predicates:
            found = next((p for p in candidates if predicate(p)), None)
            if found is not None:
                chosen.append(found)
                break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", type=int, default=600)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--showcase", type=int, default=4)
    args = parser.parse_args()

    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)

    db = SessionLocal()
    try:
        injury_mapping = {injury.name: injury.word for injury in db.query(Injury).all()}
        injury_sets = build_injury_sets(db)
        settings = (
            db.query(SystemSettings)
            .filter(SystemSettings.is_active == True)  # noqa: E712
            .first()
        )
        weights = (
            {
                "body": settings.weight_body,
                "equip": settings.weight_equip,
                "level": settings.weight_level,
            }
            if settings
            else None
        )
    finally:
        db.close()

    invalidate_exercises_cache()
    db = SessionLocal()
    try:
        df = get_exercises_dataframe(db)
    finally:
        db.close()
    if df.empty:
        raise RuntimeError("DataFrame упражнений пуст")

    profiles = build_profiles(args.profiles, args.seed, injury_sets)
    questionnaires_path = TABLES_DIR / "stage_05_questionnaires.csv"
    pd.DataFrame(
        [
            {
                "profile_id": p["id"],
                "level": p["level"],
                "duration": p["duration"],
                "combo": p["combo"],
                "target_muscles": ";".join(p["target_muscles"]),
                "equipment_profile": p["equipment_profile"],
                "equipment": ";".join(p["equipment"]),
                "injury_profile": p["injury_profile"],
                "injuries": ";".join(p["injuries"]),
                "goal": p["goal"],
                "preferred_patterns": ";".join(p["preferred_patterns"]),
                "expected_slots": p["expected_slots"],
            }
            for p in profiles
        ]
    ).to_csv(questionnaires_path, index=False, encoding="utf-8-sig")
    print(f"Профилей: {len(profiles)} | упражнений в каталоге: {len(df)}")
    print(
        "Покрытие анкет:",
        dict(Counter((p["level"], p["duration"]) for p in profiles)),
    )

    rows: List[dict] = []
    plan_records: List[dict] = []
    showcase_records: Dict[str, dict] = {}
    showcase_ids = {p["id"] for p in choose_showcase(profiles)}

    for idx, profile in enumerate(profiles, start=1):
        df_filtered = SafetyFilter(df, injury_mapping).filter_data(
            profile["equipment"], profile["injuries"]
        )
        valid_equipment = (
            set(profile["equipment"]) | {"Body Only"}
            if profile["equipment"]
            else {"Body Only"}
        )

        variants = [
            ("legacy", LegacyTemplateEngine(df_filtered, weights), None),
            ("pattern_balance", TemplateEngine(df_filtered, weights), None),
            (
                "pattern_preferred",
                TemplateEngine(df_filtered, weights),
                profile["preferred_patterns"],
            ),
        ]

        for variant, engine, preferred in variants:
            started_variant = time.perf_counter()
            if df_filtered.empty:
                result = {"error": True, "message": "Нет упражнений после SafetyFilter"}
            elif variant == "legacy":
                result = engine.generate_workout(
                    profile["target_muscles"],
                    profile["duration"],
                    LEVEL_VALUE[profile["level"]],
                    profile["level"],
                )
            else:
                result = engine.generate_workout(
                    profile["target_muscles"],
                    profile["duration"],
                    LEVEL_VALUE[profile["level"]],
                    profile["level"],
                    preferred_patterns=preferred,
                )
            elapsed_ms = (time.perf_counter() - started_variant) * 1000.0

            if result.get("error"):
                rows.append(
                    {
                        "profile_id": profile["id"],
                        "variant": variant,
                        "level": profile["level"],
                        "duration": profile["duration"],
                        "combo": profile["combo"],
                        "goal": profile["goal"],
                        "equipment_profile": profile["equipment_profile"],
                        "injury_profile": profile["injury_profile"],
                        "preferred_patterns": ";".join(profile["preferred_patterns"]),
                        "generation_ms": elapsed_ms,
                        "status": "error",
                        "message": result.get("message", ""),
                    }
                )
                continue

            plan = result["plan"]
            cooldown = result["cooldown"]
            row = evaluate_plan(
                profile,
                variant,
                plan,
                cooldown,
                elapsed_ms,
                valid_equipment,
                injury_mapping,
            )
            rows.append(row)

            if row["status"] == "ok":
                record = {
                    "profile_id": profile["id"],
                    "variant": variant,
                    "questionnaire": {
                        "level": profile["level"],
                        "duration": profile["duration"],
                        "target_muscles": profile["target_muscles"],
                        "equipment": profile["equipment"],
                        "equipment_profile": profile["equipment_profile"],
                        "injuries": profile["injuries"],
                        "injury_profile": profile["injury_profile"],
                        "goal": profile["goal"],
                        "preferred_patterns": profile["preferred_patterns"],
                    },
                    "metrics": {
                        key: row.get(key)
                        for key in [
                            "exercises",
                            "expected_slots",
                            "slot_fulfillment",
                            "muscle_coverage",
                            "pattern_assignments",
                            "unique_patterns",
                            "duplicate_pattern_rate",
                            "family_coverage",
                            "adjacent_primary_duplicates",
                            "push",
                            "pull",
                            "push_pull_abs_diff",
                            "knee",
                            "hip",
                            "knee_hip_abs_diff",
                            "preferred_hits",
                            "preferred_coverage",
                            "cooldown_mobility_hits",
                            "safety_violations",
                            "generation_ms",
                            "primary_sequence",
                        ]
                    },
                    "plan": plan_to_records(plan),
                    "cooldown": plan_to_records(cooldown),
                }
                plan_records.append(record)
                if profile["id"] in showcase_ids:
                    showcase_records.setdefault(profile["id"], {})[variant] = record

        if idx % 25 == 0 or idx == len(profiles):
            print(f"  обработано {idx}/{len(profiles)} профилей...", flush=True)

    results = pd.DataFrame(rows)
    results_path = TABLES_DIR / "stage_05_integration_profiles.csv"
    results.to_csv(results_path, index=False, encoding="utf-8-sig")

    summary = summary_for(results, ["variant"])
    summary = summary.sort_values(
        "variant",
        key=lambda s: s.map(
            {"legacy": 0, "pattern_balance": 1, "pattern_preferred": 2}
        ),
    )
    summary_path = TABLES_DIR / "stage_05_integration_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    comparison_balance = paired_comparison(results, "legacy", "pattern_balance")
    comparison_preferred = paired_comparison(
        results, "pattern_balance", "pattern_preferred"
    )
    comparison = pd.concat(
        [
            comparison_balance.assign(pair="legacy → pattern_balance"),
            comparison_preferred.assign(pair="pattern_balance → pattern_preferred"),
        ],
        ignore_index=True,
    )
    comparison_path = TABLES_DIR / "stage_05_integration_comparison.csv"
    comparison.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    by_level = summary_for(results, ["level", "variant"])
    by_level_path = TABLES_DIR / "stage_05_integration_by_level.csv"
    by_level.to_csv(by_level_path, index=False, encoding="utf-8-sig")

    by_duration = summary_for(results, ["duration", "variant"])
    by_duration_path = TABLES_DIR / "stage_05_integration_by_duration.csv"
    by_duration.to_csv(by_duration_path, index=False, encoding="utf-8-sig")

    by_goal = summary_for(results, ["goal", "variant"])
    by_goal_path = TABLES_DIR / "stage_05_integration_by_goal.csv"
    by_goal.to_csv(by_goal_path, index=False, encoding="utf-8-sig")

    plans_path = PREDICTIONS_DIR / "stage_05_generated_plans.jsonl"
    with open(plans_path, "w", encoding="utf-8") as fh:
        for record in plan_records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    showcase_path = PREDICTIONS_DIR / "stage_05_showcase_plans.json"
    with open(showcase_path, "w", encoding="utf-8") as fh:
        json.dump(showcase_records, fh, ensure_ascii=False, indent=2)

    # --- отчёт ---------------------------------------------------------
    summary_view = summary[
        [
            "variant",
            "n_profiles",
            "n_ok",
            "success_rate",
            "slot_fulfillment",
            "muscle_coverage",
            "pattern_assignments",
            "unique_patterns",
            "duplicate_pattern_rate",
            "family_coverage",
            "adjacent_primary_duplicates",
            "push_pull_abs_diff",
            "knee_hip_abs_diff",
            "preferred_hits",
            "cooldown_mobility_hits",
            "safety_violations",
            "generation_ms",
            "p95_generation_ms",
        ]
    ].copy()
    summary_view["variant"] = summary_view["variant"].map(VARIANT_LABELS).fillna(
        summary_view["variant"]
    )

    comparison_view = comparison[
        [
            "pair",
            "metric",
            "n_pairs",
            "mean_first",
            "mean_second",
            "mean_delta_second_minus_first",
            "ci95_low",
            "ci95_high",
            "verdict",
        ]
    ].copy()

    by_level_view = by_level[
        [
            "level",
            "variant",
            "n_ok",
            "slot_fulfillment",
            "duplicate_pattern_rate",
            "push_pull_abs_diff",
            "knee_hip_abs_diff",
            "preferred_hits",
        ]
    ].copy()
    by_level_view["variant"] = by_level_view["variant"].map(VARIANT_LABELS).fillna(
        by_level_view["variant"]
    )

    by_duration_view = by_duration[
        [
            "duration",
            "variant",
            "n_ok",
            "slot_fulfillment",
            "duplicate_pattern_rate",
            "push_pull_abs_diff",
            "generation_ms",
        ]
    ].copy()
    by_duration_view["variant"] = by_duration_view["variant"].map(VARIANT_LABELS).fillna(
        by_duration_view["variant"]
    )

    by_goal_view = by_goal[
        [
            "goal",
            "variant",
            "n_ok",
            "preferred_hits",
            "preferred_coverage",
            "family_coverage",
        ]
    ].copy()
    by_goal_view["variant"] = by_goal_view["variant"].map(VARIANT_LABELS).fillna(
        by_goal_view["variant"]
    )

    grid_rows = []
    for level in LEVELS:
        for duration in DURATIONS:
            sub = [p for p in profiles if p["level"] == level and p["duration"] == duration]
            grid_rows.append(
                {
                    "level": level,
                    "duration": duration,
                    "profiles": len(sub),
                    "combos": len({p["combo"] for p in sub}),
                    "equipment_profiles": len({p["equipment_profile"] for p in sub}),
                    "injury_profiles": len({p["injury_profile"] for p in sub}),
                }
            )
    grid = pd.DataFrame(grid_rows)

    examples_md = []
    for profile in choose_showcase(profiles)[: args.showcase]:
        variants = showcase_records.get(profile["id"], {})
        if not variants:
            continue
        examples_md.append(
            f"### {profile['id']} — {profile['level']}, {profile['duration']} мин, "
            f"{', '.join(profile['target_muscles'])}\n\n"
            f"Цель: **{profile['goal']}**, инвентарь: `{profile['equipment_profile']}`, "
            f"травмы: `{profile['injury_profile']}`, "
            f"preferred: `{', '.join(profile['preferred_patterns'])}`\n"
        )
        for variant in ("legacy", "pattern_balance", "pattern_preferred"):
            record = variants.get(variant)
            if not record:
                continue
            examples_md.append(
                f"**{VARIANT_LABELS[variant]}** — "
                f"push/pull {record['metrics']['push']}/{record['metrics']['pull']}, "
                f"preferred-hits {record['metrics']['preferred_hits']}, "
                f"дубликаты {record['metrics']['duplicate_pattern_rate']:.2f}, "
                f"primary: `{record['metrics']['primary_sequence']}`\n"
            )
            for i, item in enumerate(record["plan"], start=1):
                tags = ", ".join(
                    f"{p['pattern']} {p['confidence'] * 100:.0f}%"
                    for p in item["patterns"]
                )
                examples_md.append(f"{i}. {item['title']} — {tags}")
            examples_md.append("")

    report = f"""# Этап 5 — большой профильный прогон интеграции

Дата: 07.12.2026. Скрипт: `research/scripts/eval_stage5_integration.py`.
`RANDOM_SEED = {args.seed}`. Backend: FastAPI 0.165.0, scikit-learn 1.9.1,
PostgreSQL. Модель: `tfidf_logreg_v1` (TF-IDF + LogReg, Enriched Text-only).

## 1. Дизайн

- Анкет: **{len(profiles)}** (стратифицированная выборка из полного факторного
  пространства; невалидные комбинации «слишком много мышц на короткую
  тренировку» отброшены).
- Уровни: {', '.join(LEVELS)}.
- Длительности: {', '.join(map(str, DURATIONS))} мин.
- Комбинации мышц: {len(MUSCLE_COMBOS)}.
- Профили инвентаря: {len(EQUIPMENT_SETS)}.
- Профили травм: {len(injury_sets)}.
- Цели: {', '.join(GOALS)}; для каждой цели строится свой набор
  `preferred_patterns`.
- Варианты генератора:
  1. `legacy` — старая логика без паттернов;
  2. `pattern_balance` — новый баланс без preferred;
  3. `pattern_preferred` — новый баланс + `preferred_patterns`.
- Всего генераций: **{len(results)}** (успешных: {int((results['status'] == 'ok').sum())}).

### Сетка анкет

{md_table(grid)}

## 2. Сводка по вариантам

{md_table(summary_view)}

## 3. Парные сравнения (bootstrap 95% CI, 1000 ресемплов)

{md_table(comparison_view)}

## 4. Срез по уровню

{md_table(by_level_view)}

## 5. Срез по длительности

{md_table(by_duration_view)}

## 6. Срез по цели

{md_table(by_goal_view)}

## 7. Примеры планов

{chr(10).join(examples_md)}

## 8. Артефакты

- `research/artifacts/tables/stage_05_questionnaires.csv`
- `research/artifacts/tables/stage_05_integration_profiles.csv`
- `research/artifacts/tables/stage_05_integration_summary.csv`
- `research/artifacts/tables/stage_05_integration_comparison.csv`
- `research/artifacts/tables/stage_05_integration_by_level.csv`
- `research/artifacts/tables/stage_05_integration_by_duration.csv`
- `research/artifacts/tables/stage_05_integration_by_goal.csv`
- `research/artifacts/predictions/stage_05_generated_plans.jsonl`
- `research/artifacts/predictions/stage_05_showcase_plans.json`

## 9. Ограничения

- Оценивается структурная сбалансированность плана, а не физиологический
  эффект; выводы не заменяют RCT/спортивную физиологию.
- `preferred_patterns` — синтетические предпочтения по цели и мышечной группе,
  а не реальные ответы пользователей.
- Часть анкет с травмами и ограниченным инвентарём может иметь меньше
  кандидатов; это отражено в `success_rate` и `slot_fulfillment`.
- Метрики считаются по предсказанным паттернам модели (`tfidf_logreg_v1`), а не
  по ручной разметке; ошибки модели наследуются.
"""
    report_path = REPORTS_DIR / "stage_05_integration_report.md"
    report_path.write_text(report, encoding="utf-8")

    elapsed = time.perf_counter() - started
    print(f"\nСохранено:")
    for path in (
        questionnaires_path,
        results_path,
        summary_path,
        comparison_path,
        by_level_path,
        by_duration_path,
        by_goal_path,
        plans_path,
        showcase_path,
        report_path,
    ):
        print(f"  {path}")
    print(f"Готово за {elapsed:.1f} c")


if __name__ == "__main__":
    main()
