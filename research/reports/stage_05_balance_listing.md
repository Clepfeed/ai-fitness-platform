# Листинг: балансировка тренировки по паттернам движения

Этап 5, `backend/app/services/template_engine.py`.
Файл содержит два механизма:

1. **Подбор упражнений** — жадный выбор кандидата по балансировочной функции
   `_pattern_score` (формула ниже).
2. **Перестановка готового плана** — жадная перестановка `_balance_order`,
   убирающая соседние повторы primary-паттерна и целевой мышцы.

Нумерация листингов условная и соответствует порядку вызова.

---

## 1. Обозначения

| Обозначение | Смысл |
|---|---|
| `x` | упражнение-кандидат из пула |
| `Sim(x)` | косинусное сходство из `RecommenderSystem` (one-hot + `Level_Score`) |
| `P(x)` | множество всех паттернов упражнения `x` |
| `p(x)` | primary-паттерн — паттерн с максимальной уверенностью |
| `P*` | `preferred_patterns` — паттерны, выбранные пользователем |
| `H(x) = P(x) ∩ P*` | попадания в предпочтения |
| `U` | множество паттернов, уже использованных в текущем плане |
| `c(p)` | сколько раз `p` уже был primary в плане |
| `last_p` | primary-паттерн последнего выбранного упражнения |
| `push, pull` | счётчики primary-паттернов из групп push / pull |
| `knee, hip` | то же для knee / hip |
| `[·]` | индикатор: 1, если условие истинно, иначе 0 |

---

## 2. Формула балансировочного скора

$$
S(x \mid C) =
\underbrace{Sim(x)}_{\text{релевантность}}
\;+\; [H(x)\neq\varnothing]\bigl(1.0 + 0.25\,(|H(x)|-1)\bigr)
\;+\; 0.06\,[P(x)\setminus U \neq \varnothing]
$$
$$
-\;0.45\,[p(x)=last_p]
\;-\;0.25\,[c(p(x))\ge 2]
\;+\;0.12\,[p(x)\in Push \wedge push<pull]
\;+\;0.12\,[p(x)\in Pull \wedge pull<push]
$$
$$
+\;0.10\,[p(x)\in Knee \wedge knee<hip]
\;+\;0.10\,[p(x)\in Hip \wedge hip<knee]
$$

Смысл слагаемых:

| Слагаемое | Коэффициент | Что поощряет / штрафует |
|---|---|---|
| `Sim(x)` | — | релевантность запросу (мышца, инвентарь, уровень) |
| попадание в `P*` | `+1.0` за первое, `+0.25` за каждое следующее | явное предпочтение пользователя сильнее сходства |
| новый паттерн | `+0.06` | разнообразие: паттерн ещё не встречался в плане |
| повтор `last_p` | `−0.45` | запрет ставить одинаковый primary подряд |
| третий повтор `p` | `−0.25` | не даёт «залипнуть» на одном паттерне |
| отстающая сторона push/pull | `+0.12` | закрывает перекос «жимы/тяги» |
| отстающая сторона knee/hip | `+0.10` | закрывает перекос «колено/таз» |

Выбор на шаге:

$$
x^* = \operatorname*{arg\,max}_{x \in Pool} S(x \mid C)
$$

При равенстве побеждает кандидат, который раньше стоит в пуле; пул уже
отсортирован рекомендателем по убыванию `Similarity`, поэтому фактически
срабатывает «сначала более похожее».

> В листингах ниже убран один уровень вложенности: методы класса показаны как
> функции. Порядок строк и содержимое не менялись — код можно сверять с
> `template_engine.py` построчно.

---

## 3. Листинг 1. Контекст и балансировочная функция

*Источник: `app/services/template_engine.py`, строки 67–125.*

```python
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
```

Вспомогательные функции, восстанавливающие primary-паттерн
(`app/services/template_engine.py`, строки 14–41):

```python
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
```

---

## 4. Листинг 2. Жадный подбор упражнений `_pick_balanced`

*Источник: `app/services/template_engine.py`, строки 159–181.*

```python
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
```

Алгоритм:

1. исключить уже взятые упражнения (`used_ids`);
2. посчитать `S(x | C)` для всех кандидатов пула;
3. взять `argmax`, добавить в план;
4. обновить контекст `C` (счётчики push/pull, knee/hip, `last_p`, `used_patterns`);
5. удалить выбранное из пула и повторить `count` раз.

Сложность: `O(count · |Pool| · |P|)`, где `count ≤ 15`, `|Pool| ≈ 25–30` —
доминирует не она, а подготовка пула рекомендателем.

### 4.1. Трассировка на демо-данных

Профиль: `Chest + Shoulders`, 60 минут, `Intermediate`,
`preferred = [horizontal_push]`. Демо-база: 2909 упражнений.
Столбцы — слагаемые формулы; `S` — итоговый скор.

| Шаг | Кандидат (top-1) | Sim | pref | new | rep | third | S | Выбрано |
|---|---|---|---|---|---|---|---|---|
| Chest, compound | Total Fitness Weighted Push-Up | 0.905 | +1.00 | +0.06 | 0 | 0 | **1.965** | да |
| Chest, isolation, шаг 1 | Total Fitness Plyo Push-Up | 0.902 | +1.00 | +0.06 | −0.45 | 0 | **1.512** | да |
| Chest, isolation, шаг 2 | Weighted Push-Up | 0.905 | +1.00 | 0 | −0.45 | −0.25 | **1.205** | да |
| Shoulders, compound | AA Incline Bench Dumbbell Reverse Fly | 0.904 | +1.00 | +0.06 | 0 | 0 | **1.964** | да |
| Shoulders, isolation | Battle ropes | 0.899 | +1.00 | +0.06 | 0 | 0 | **1.959** | да |

Как читать таблицу:

- **Chest, compound:** `0.905 + 1.0 + 0.06 = 1.965` — упражнение релевантно,
  попадает в предпочтение `horizontal_push` и добавляет новый паттерн;
- **Chest, isolation, шаг 1:** `0.902 + 1.0 + 0.06 − 0.45 = 1.512` — тот же
  primary-паттерн, что у предыдущего упражнения, поэтому штраф `−0.45`; при этом
  кандидат с `Sim = 0.905` и без нового паттерна получает `1.455` и проигрывает;
- **Chest, isolation, шаг 2:** `0.905 + 1.0 − 0.45 − 0.25 = 1.205` — primary уже
  встречался дважды, включается второй штраф; упражнение всё равно выбрано,
  потому что у остальных кандидатов нет попадания в предпочтение, и их скор ниже;
- **Shoulders, compound:** «AA Incline Bench Dumbbell Reverse Fly» имеет primary
  `local_isolation`, но вторичный `horizontal_push` (0.49), поэтому попадает в
  предпочтение и получает `+1.0`.

Пример без предпочтений (ветка `preferred = []`):

| Кандидат | Sim | new | rep | pp | S |
|---|---|---|---|---|---|
| Total Fitness Weighted Push-Up | 0.905 | +0.06 | 0 | 0 | **0.965** |
| Total Fitness Plyo Push-Up (после push) | 0.902 | +0.06 | −0.45 | 0 | **0.512** |
| Holman Weighted Burpee to Row (pull при перекосе) | 0.905 | +0.06 | 0 | +0.12 | **1.085** |

Последняя строка показывает работу компенсации перекоса: если push-упражнений
уже больше, чем pull, тяговое упражнение получает `+0.12` и обгоняет более
похожее жимовое.

---

## 5. Листинг 3. Жадная перестановка `_balance_order`

*Источник: `app/services/template_engine.py`, строки 183–209.*

```python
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
```

Ключ сортировки — лексикографический кортеж из четырёх компонент:

1. `primary != last_pattern` — упражнение с другим primary-паттерном важнее
   любого упражнения с тем же (это булев `True/False`, `True > False`);
2. `muscle != last_muscle` — то же для целевой мышцы;
3. `Similarity` — при прочих равных берём более релевантное;
4. `−id` — детерминированный tie-break: при равном сходстве меньшее `id`
   идёт раньше.

На каждом шаге выбирается максимум по этому ключу, выбранное удаляется из
`remaining`, обновляются `last_pattern` и `last_muscle`.

Сложность: `O(m²)`, где `m` — число упражнений в основном блоке (`m ≤ 15`).

### 5.1. Пример перестановки

Профиль: `Chest + Quadriceps + Abdominals`, 60 минут, без предпочтений.
Последовательность «primary-паттерн / мышца» до и после:

```text
до:    horizontal_push/Chest, knee_dominant/Quadriceps,
       explosive_plyometric/Abdominals, local_isolation/Chest,
       horizontal_pull/Quadriceps
после: horizontal_push/Chest, knee_dominant/Quadriceps,
       explosive_plyometric/Abdominals, horizontal_pull/Quadriceps,
       local_isolation/Chest
```

Обратите внимание: соседних дубликатов не было и до перестановки, но алгоритм
всё равно поменял последние два места. Это не «минимальная правка», а
**жадная пересборка**: на каждом шаге он заново выбирает лучшего кандидата, и
при равных первых двух критериях побеждает более высокий `Similarity`
(у `horizontal_pull` он выше, чем у `local_isolation`).

Если же в исходном списке есть подряд два упражнения с одинаковым primary,
ключ гарантированно поставит между ними упражнение с другим паттерном (при
наличии такого в `remaining`).

---

## 6. Где это вызывается

```python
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
```

Сначала упражнения чередуются по мышцам (по одному из каждой группы), затем
`_balance_order` правит порядок по паттернам. Подбор (`_pick_balanced`)
вызывается раньше — отдельно для compound- и isolation-пулов каждой мышцы.

---

## 7. Что даёт балансировка (Stage 5)

По 600 синтетическим профилям (`research/reports/stage_05_integration_report.md`):

| Метрика | Legacy | Pattern balance |
|---|---|---|
| `duplicate_pattern_rate` | 0.331 | **0.202** |
| `adjacent_primary_duplicates` | 1.017 | **0.042** |
| `push_pull_abs_diff` | 1.380 | **0.738** |
| `knee_hip_abs_diff` | 0.450 | **0.227** |
| `unique_patterns` | 3.647 | **5.123** |
| медиана генерации, мс | 59.1 | 98.9 |
| p95 генерации, мс | 129.8 | 215.7 |

С подключением `preferred_patterns` (`pattern_preferred`):

| Метрика | Pattern balance | Pattern + preferred |
|---|---|---|
| `preferred_hits` | 3.735 | **7.398** |
| медиана генерации, мс | 98.9 | 134.0 |
| p95 генерации, мс | 215.7 | 282.2 |

Цена — рост времени генерации примерно в 2.3 раза относительно legacy, при
абсолютных значениях в сотни миллисекунд.

---

## 8. Ограничения

1. **Жадность не гарантирует глобальный оптимум.** `_pick_balanced` и
   `_balance_order` — эвристики: на каждом шаге выбирается локально лучший
   кандидат, поэтому возможен случай, когда другая комбинация дала бы меньший
   перекос.
2. **Штрафы считаются только по primary-паттерну.** Остальные паттерны
   упражнения влияют лишь на `preferred` и на «новизну» (`+0.06`).
3. **Счётчики push/pull и knee/hip обновляются только по primary**, поэтому
   вторичные паттерны не участвуют в компенсации перекоса.
4. **`_balance_order` не минимизирует число перестановок** — это пересборка
   порядка, а не «починка» существующего.
5. **Веса фиксированы в коде** (`1.0`, `0.25`, `0.06`, `0.45`, `0.25`, `0.12`,
   `0.10`). Они подобраны эмпирически и не обучаются; в перспективе — вынести
   в конфигурацию или оптимизировать по метрикам Stage 5.

---

## 9. Воспроизведение трассировки

Скрипт: `Project-demo/tools/trace_balance.py` (вне репозитория, демо-артефакт).
Он подключается к демо-базе `ai_fitness_demo`, подменяет `_pick_balanced` и
`_balance_order` на версии с логированием и печатает слагаемые формулы для
top-3 кандидатов на каждом шаге.

```powershell
cd <demo-tools-dir>
$env:DATABASE_URL='postgresql+psycopg://user:password@localhost:5432/ai_fitness'
$env:JWT_SECRET_KEY='<jwt-secret>'
$env:CORS_ORIGINS='http://localhost:3000'
python trace_balance.py
```
