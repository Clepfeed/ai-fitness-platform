from typing import Iterable, List, Optional, Sequence

import pandas as pd

from app.services.movement_patterns import (
    HIP_PATTERNS,
    KNEE_PATTERNS,
    PULL_PATTERNS,
    PUSH_PATTERNS,
)
from app.services.recommender import RecommenderSystem


def _patterns_of(row) -> List[str]:
    value = row.get("Movement_Patterns")
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    return []


def _primary_pattern(row) -> Optional[str]:
    details = row.get("Movement_Pattern_Details")
    if isinstance(details, (list, tuple)) and details:
        try:
            best = max(details, key=lambda item: float(item.get("confidence", 0.0)))
            pattern = best.get("pattern")
            if pattern:
                return str(pattern)
        except (TypeError, ValueError, AttributeError):
            pass
    patterns = _patterns_of(row)
    return patterns[0] if patterns else None


class TemplateEngine:
    def __init__(self, df, weights=None):
        self.df = df
        self.weights = weights
        self.recommender = RecommenderSystem(df, weights)

    # ------------------------------------------------------------------
    # Слоты и паттерны
    # ------------------------------------------------------------------
    def calculate_slots(self, duration_minutes, user_level_str):
        WARMUP_TIME = 15
        COOLDOWN_TIME = 10 if duration_minutes >= 90 else 0

        available_time = duration_minutes - WARMUP_TIME - COOLDOWN_TIME

        sets_map = {'Beginner': 3, 'Intermediate': 3, 'Expert': 4}
        n_sets = sets_map.get(user_level_str, 3)

        time_per_ex = (n_sets * 2) + 3
        n_slots = int(available_time // time_per_ex)

        return max(1, min(n_slots, 15))

    def _new_balance_context(self) -> dict:
        return {
            "used_patterns": set(),
            "last_primary": None,
            "counts": {},
            "push": 0,
            "pull": 0,
            "knee": 0,
            "hip": 0,
        }

    def _update_context(self, context: dict, row) -> None:
        patterns = set(_patterns_of(row))
        primary = _primary_pattern(row)
        context["used_patterns"].update(patterns)
        context["last_primary"] = primary
        if primary:
            context["counts"][primary] = context["counts"].get(primary, 0) + 1
            if primary in PUSH_PATTERNS:
                context["push"] += 1
            elif primary in PULL_PATTERNS:
                context["pull"] += 1
            elif primary in KNEE_PATTERNS:
                context["knee"] += 1
            elif primary in HIP_PATTERNS:
                context["hip"] += 1

    def _pattern_score(self, row, context: dict, preferred: Sequence[str]) -> float:
        """Добавка/штраф к similarity за биомеханический баланс."""
        score = float(row.get("Similarity", 0.0) or 0.0)
        patterns = set(_patterns_of(row))
        primary = _primary_pattern(row)

        if preferred:
            hits = patterns.intersection(preferred)
            if hits:
                # Явное предпочтение пользователя сильнее similarity.
                score += 1.0 + 0.25 * (len(hits) - 1)

        if patterns - context["used_patterns"]:
            score += 0.06

        if primary:
            if primary == context["last_primary"]:
                score -= 0.45
            if context["counts"].get(primary, 0) >= 2:
                score -= 0.25

            # Push/pull и knee/hip: поощряем именно отстающую сторону,
            # чтобы закрывать перекос, а не усиливать его.
            if primary in PUSH_PATTERNS and context["push"] < context["pull"]:
                score += 0.12
            if primary in PULL_PATTERNS and context["pull"] < context["push"]:
                score += 0.12
            if primary in KNEE_PATTERNS and context["knee"] < context["hip"]:
                score += 0.10
            if primary in HIP_PATTERNS and context["hip"] < context["knee"]:
                score += 0.10
        return score

    def _recommend_with_preferences(
        self,
        subset: pd.DataFrame,
        muscle: str,
        user_level_val: float,
        top_k: int,
        preferred: Sequence[str],
    ) -> pd.DataFrame:
        """Рекомендации + отдельный пул явно предпочтённых паттернов."""
        if subset.empty:
            return subset

        recommender = RecommenderSystem(subset, self.weights)
        recommendations = recommender.get_recommendations(
            muscle, user_level_val, top_k=top_k
        )
        if preferred and "Movement_Patterns" in subset.columns:
            mask = subset["Movement_Patterns"].apply(
                lambda value: bool(set(_patterns_of({"Movement_Patterns": value})) & set(preferred))
            )
            preferred_subset = subset[mask]
            if not preferred_subset.empty:
                preferred_recs = RecommenderSystem(
                    preferred_subset, self.weights
                ).get_recommendations(muscle, user_level_val, top_k=top_k)
                recommendations = pd.concat(
                    [recommendations, preferred_recs], ignore_index=True
                )
                if "id" in recommendations.columns:
                    recommendations = recommendations.drop_duplicates(subset=["id"])
        return recommendations

    def _pick_balanced(
        self,
        candidates: pd.DataFrame,
        count: int,
        used_ids: set,
        context: dict,
        preferred: Sequence[str],
    ) -> List[pd.Series]:
        picked: List[pd.Series] = []
        pool = candidates[~candidates["Title"].isin(used_ids)].copy()
        for _ in range(count):
            if pool.empty:
                break
            scores = pool.apply(
                lambda row: self._pattern_score(row, context, preferred), axis=1
            )
            best_idx = scores.idxmax()
            row = pool.loc[best_idx].copy()
            picked.append(row)
            used_ids.add(row["Title"])
            self._update_context(context, row)
            pool = pool.drop(index=best_idx)
        return picked

    def _balance_order(self, items: List[pd.Series]) -> List[pd.Series]:
        """Жадная перестановка: не ставит один паттерн/мышцу подряд."""
        remaining = list(items)
        ordered: List[pd.Series] = []
        last_pattern = None
        last_muscle = None
        while remaining:
            def key(row):
                primary = _primary_pattern(row)
                muscle = row.get("BodyPart")
                try:
                    row_id = int(row.get("id", 0) or 0)
                except (TypeError, ValueError):
                    row_id = 0
                return (
                    primary != last_pattern,
                    muscle != last_muscle,
                    float(row.get("Similarity", 0.0) or 0.0),
                    -row_id,
                )

            best_pos = max(range(len(remaining)), key=lambda i: key(remaining[i]))
            best = remaining.pop(best_pos)
            ordered.append(best)
            last_pattern = _primary_pattern(best)
            last_muscle = best.get("BodyPart")
        return ordered

    # ------------------------------------------------------------------
    # Генерация
    # ------------------------------------------------------------------
    def generate_workout(
        self,
        target_muscles,
        duration,
        user_level_val,
        user_level_str,
        preferred_patterns: Optional[List[str]] = None,
    ):
        preferred = list(dict.fromkeys(preferred_patterns or []))
        total_slots = self.calculate_slots(duration, user_level_str)

        if total_slots < len(target_muscles):
            return {
                "error": True,
                "message": f"Время ({duration} мин) слишком короткое для {len(target_muscles)} групп мышц. Увеличьте время."
            }

        slots_per_muscle = total_slots // len(target_muscles)
        extra_slots = total_slots % len(target_muscles)

        used_ids = set()
        context = self._new_balance_context()
        exercises_by_muscle = {muscle: [] for muscle in target_muscles}

        # 2. Генерация основного блока
        for i, muscle in enumerate(target_muscles):
            target_count = slots_per_muscle + (1 if i < extra_slots else 0)

            plan_compound = target_count // 2
            if plan_compound < 1 and target_count > 0:
                plan_compound = 1

            # --- База ---
            df_comp = self.df[
                (self.df['Is_Compound'] == 1) & (self.df['BodyPart'] == muscle)
            ]
            found_compound_count = 0

            if not df_comp.empty:
                recs_comp = self._recommend_with_preferences(
                    df_comp,
                    muscle,
                    user_level_val,
                    top_k=max(plan_compound * 8 + 5, 25),
                    preferred=preferred,
                )
                picked_comp = self._pick_balanced(
                    recs_comp, plan_compound, used_ids, context, preferred
                )
                for row in picked_comp:
                    row['Slot_Type'] = 'Базовое (Compound)'
                    row['Target_Muscle'] = muscle
                    exercises_by_muscle[muscle].append(row)
                    found_compound_count += 1

            # --- Изоляция ---
            n_isolation_needed = target_count - found_compound_count
            if n_isolation_needed > 0:
                df_iso = self.df[
                    (self.df['Is_Compound'] == 0) & (self.df['BodyPart'] == muscle)
                ]
                if not df_iso.empty:
                    recs_iso = self._recommend_with_preferences(
                        df_iso,
                        muscle,
                        user_level_val,
                        top_k=max(n_isolation_needed * 8 + 5, 25),
                        preferred=preferred,
                    )
                    picked_iso = self._pick_balanced(
                        recs_iso, n_isolation_needed, used_ids, context, preferred
                    )
                    for row in picked_iso:
                        row['Slot_Type'] = 'Изолирующее (Isolation)'
                        row['Target_Muscle'] = muscle
                        exercises_by_muscle[muscle].append(row)

        # 3. Чередование (Interleaving)
        final_workout_list = []
        max_len = max([len(exs) for exs in exercises_by_muscle.values()]) if exercises_by_muscle else 0
        for i in range(max_len):
            for muscle in target_muscles:
                ex_list = exercises_by_muscle[muscle]
                if i < len(ex_list):
                    final_workout_list.append(ex_list[i])

        # 3.1. Балансировка порядка: без одинаковых паттернов подряд.
        final_workout_list = self._balance_order(final_workout_list)

        # --- 4. Генерация ЗАМИНКИ (Stretching + mobility_stretch) ---
        cooldown_list = []
        cooldown_ids = {row['Title'] for row in final_workout_list}
        for muscle in target_muscles:
            df_stretch = self.df[
                self.df.apply(
                    lambda row: row.get('Type') == 'Stretching'
                    or 'mobility_stretch' in _patterns_of(row),
                    axis=1,
                )
                & (self.df['BodyPart'] == muscle)
            ]

            if df_stretch.empty:
                # Fallback: мобильность для любой мышцы (SafetyFilter уже применён).
                df_stretch = self.df[
                    self.df.apply(
                        lambda row: row.get('Type') == 'Stretching'
                        or 'mobility_stretch' in _patterns_of(row),
                        axis=1,
                    )
                ]

            if not df_stretch.empty:
                rec_stretch = RecommenderSystem(df_stretch, self.weights)
                best_stretch = rec_stretch.get_recommendations(
                    muscle, user_level_val, top_k=5
                )

                for _, row in best_stretch.iterrows():
                    if row['Title'] in cooldown_ids:
                        continue
                    row = row.copy()
                    row['Slot_Type'] = 'Растяжка (Cool-down)'
                    cooldown_list.append(row)
                    cooldown_ids.add(row['Title'])
                    break

        return {
            "error": False,
            "plan": pd.DataFrame(final_workout_list),
            "cooldown": pd.DataFrame(cooldown_list)
        }
