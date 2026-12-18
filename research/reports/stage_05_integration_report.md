# Этап 5 — большой профильный прогон интеграции

Дата: 07.12.2026. Скрипт: `research/scripts/eval_stage5_integration.py`.
`RANDOM_SEED = 42`. Backend: FastAPI 0.165.0, scikit-learn 1.9.1,
PostgreSQL. Модель: `tfidf_logreg_v1` (TF-IDF + LogReg, Enriched Text-only).

## 1. Дизайн

- Анкет: **600** (стратифицированная выборка из полного факторного
  пространства; невалидные комбинации «слишком много мышц на короткую
  тренировку» отброшены).
- Уровни: Beginner, Intermediate, Expert.
- Длительности: 30, 45, 60, 90, 120 мин.
- Комбинации мышц: 14.
- Профили инвентаря: 4.
- Профили травм: 5.
- Цели: strength, hypertrophy, conditioning, mobility; для каждой цели строится свой набор
  `preferred_patterns`.
- Варианты генератора:
  1. `legacy` — старая логика без паттернов;
  2. `pattern_balance` — новый баланс без preferred;
  3. `pattern_preferred` — новый баланс + `preferred_patterns`.
- Всего генераций: **1800** (успешных: 1800).

### Сетка анкет

| level | duration | profiles | combos | equipment_profiles | injury_profiles |
|---|---|---|---|---|---|
| Beginner | 30 | 40 | 4 | 4 | 5 |
| Beginner | 45 | 40 | 11 | 4 | 5 |
| Beginner | 60 | 40 | 12 | 4 | 5 |
| Beginner | 90 | 40 | 14 | 4 | 5 |
| Beginner | 120 | 40 | 13 | 4 | 5 |
| Intermediate | 30 | 40 | 4 | 4 | 5 |
| Intermediate | 45 | 40 | 11 | 4 | 5 |
| Intermediate | 60 | 40 | 14 | 4 | 5 |
| Intermediate | 90 | 40 | 14 | 4 | 5 |
| Intermediate | 120 | 40 | 13 | 4 | 5 |
| Expert | 30 | 40 | 4 | 4 | 5 |
| Expert | 45 | 40 | 7 | 4 | 5 |
| Expert | 60 | 40 | 13 | 4 | 5 |
| Expert | 90 | 40 | 14 | 4 | 5 |
| Expert | 120 | 40 | 14 | 4 | 5 |

## 2. Сводка по вариантам

| variant | n_profiles | n_ok | success_rate | slot_fulfillment | muscle_coverage | pattern_assignments | unique_patterns | duplicate_pattern_rate | family_coverage | adjacent_primary_duplicates | push_pull_abs_diff | knee_hip_abs_diff | preferred_hits | cooldown_mobility_hits | safety_violations | generation_ms | p95_generation_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Legacy (до паттернов) | 600 | 600 | 1.000 | 1.000 | 1.000 | 6.680 | 3.647 | 0.331 | 0.346 | 1.017 | 1.380 | 0.450 | 4.170 | 1.680 | 0.000 | 59.133 | 129.779 |
| Pattern balance (без preferred) | 600 | 600 | 1.000 | 1.000 | 1.000 | 7.475 | 5.123 | 0.202 | 0.467 | 0.042 | 0.738 | 0.227 | 3.735 | 1.960 | 0.000 | 98.859 | 215.684 |
| Pattern + preferred | 600 | 600 | 1.000 | 1.000 | 1.000 | 10.187 | 4.887 | 0.374 | 0.441 | 0.213 | 1.330 | 0.350 | 7.398 | 2.005 | 0.000 | 134.002 | 282.221 |

## 3. Парные сравнения (bootstrap 95% CI, 1000 ресемплов)

| pair | metric | n_pairs | mean_first | mean_second | mean_delta_second_minus_first | ci95_low | ci95_high | verdict |
|---|---|---|---|---|---|---|---|---|
| legacy → pattern_balance | slot_fulfillment | 600 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | = |
| legacy → pattern_balance | muscle_coverage | 600 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | = |
| legacy → pattern_balance | pattern_assignments | 600 | 6.680 | 7.475 | 0.795 | 0.657 | 0.928 | лучше |
| legacy → pattern_balance | unique_patterns | 600 | 3.647 | 5.123 | 1.477 | 1.343 | 1.608 | лучше |
| legacy → pattern_balance | duplicate_pattern_rate | 600 | 0.331 | 0.202 | -0.130 | -0.143 | -0.117 | лучше |
| legacy → pattern_balance | family_coverage | 600 | 0.346 | 0.467 | 0.121 | 0.110 | 0.133 | лучше |
| legacy → pattern_balance | adjacent_primary_duplicates | 600 | 1.017 | 0.042 | -0.975 | -1.100 | -0.855 | лучше |
| legacy → pattern_balance | push_pull_abs_diff | 600 | 1.380 | 0.738 | -0.642 | -0.748 | -0.530 | лучше |
| legacy → pattern_balance | knee_hip_abs_diff | 600 | 0.450 | 0.227 | -0.223 | -0.288 | -0.165 | лучше |
| legacy → pattern_balance | preferred_hits | 600 | 4.170 | 3.735 | -0.435 | -0.543 | -0.330 | хуже |
| legacy → pattern_balance | preferred_coverage | 600 | 0.537 | 0.623 | 0.086 | 0.072 | 0.101 | лучше |
| legacy → pattern_balance | cooldown_mobility_hits | 600 | 1.680 | 1.960 | 0.280 | 0.232 | 0.330 | лучше |
| legacy → pattern_balance | safety_violations | 600 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | = |
| legacy → pattern_balance | generation_ms | 600 | 59.133 | 98.859 | 39.726 | 37.367 | 42.178 | хуже |
| pattern_balance → pattern_preferred | slot_fulfillment | 600 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | = |
| pattern_balance → pattern_preferred | muscle_coverage | 600 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | = |
| pattern_balance → pattern_preferred | pattern_assignments | 600 | 7.475 | 10.187 | 2.712 | 2.493 | 2.950 | лучше |
| pattern_balance → pattern_preferred | unique_patterns | 600 | 5.123 | 4.887 | -0.237 | -0.360 | -0.120 | хуже |
| pattern_balance → pattern_preferred | duplicate_pattern_rate | 600 | 0.202 | 0.374 | 0.172 | 0.161 | 0.185 | хуже |
| pattern_balance → pattern_preferred | family_coverage | 600 | 0.467 | 0.441 | -0.026 | -0.038 | -0.014 | хуже |
| pattern_balance → pattern_preferred | adjacent_primary_duplicates | 600 | 0.042 | 0.213 | 0.172 | 0.115 | 0.232 | хуже |
| pattern_balance → pattern_preferred | push_pull_abs_diff | 600 | 0.738 | 1.330 | 0.592 | 0.500 | 0.692 | хуже |
| pattern_balance → pattern_preferred | knee_hip_abs_diff | 600 | 0.227 | 0.350 | 0.123 | 0.077 | 0.172 | хуже |
| pattern_balance → pattern_preferred | preferred_hits | 600 | 3.735 | 7.398 | 3.663 | 3.408 | 3.930 | лучше |
| pattern_balance → pattern_preferred | preferred_coverage | 600 | 0.623 | 0.793 | 0.170 | 0.153 | 0.189 | лучше |
| pattern_balance → pattern_preferred | cooldown_mobility_hits | 600 | 1.960 | 2.005 | 0.045 | 0.028 | 0.063 | лучше |
| pattern_balance → pattern_preferred | safety_violations | 600 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | = |
| pattern_balance → pattern_preferred | generation_ms | 600 | 98.859 | 134.002 | 35.143 | 32.929 | 37.595 | хуже |

## 4. Срез по уровню

| level | variant | n_ok | slot_fulfillment | duplicate_pattern_rate | push_pull_abs_diff | knee_hip_abs_diff | preferred_hits |
|---|---|---|---|---|---|---|---|
| Beginner | Legacy (до паттернов) | 200 | 1.000 | 0.345 | 1.410 | 0.500 | 4.330 |
| Beginner | Pattern balance (без preferred) | 200 | 1.000 | 0.221 | 0.785 | 0.195 | 4.000 |
| Beginner | Pattern + preferred | 200 | 1.000 | 0.386 | 1.420 | 0.340 | 7.800 |
| Expert | Legacy (до паттернов) | 200 | 1.000 | 0.304 | 1.140 | 0.415 | 3.415 |
| Expert | Pattern balance (без preferred) | 200 | 1.000 | 0.160 | 0.590 | 0.245 | 3.010 |
| Expert | Pattern + preferred | 200 | 1.000 | 0.335 | 1.185 | 0.360 | 6.295 |
| Intermediate | Legacy (до паттернов) | 200 | 1.000 | 0.345 | 1.590 | 0.435 | 4.765 |
| Intermediate | Pattern balance (без preferred) | 200 | 1.000 | 0.224 | 0.840 | 0.240 | 4.195 |
| Intermediate | Pattern + preferred | 200 | 1.000 | 0.400 | 1.385 | 0.350 | 8.100 |

## 5. Срез по длительности

| duration | variant | n_ok | slot_fulfillment | duplicate_pattern_rate | push_pull_abs_diff | generation_ms |
|---|---|---|---|---|---|---|
| 30 | Legacy (до паттернов) | 120 | 1.000 | 0.000 | 0.583 | 24.631 |
| 30 | Pattern balance (без preferred) | 120 | 1.000 | 0.000 | 0.583 | 41.927 |
| 30 | Pattern + preferred | 120 | 1.000 | 0.000 | 0.608 | 53.728 |
| 45 | Legacy (до паттернов) | 120 | 1.000 | 0.226 | 0.908 | 47.391 |
| 45 | Pattern balance (без preferred) | 120 | 1.000 | 0.088 | 0.617 | 81.102 |
| 45 | Pattern + preferred | 120 | 1.000 | 0.255 | 0.917 | 106.944 |
| 60 | Legacy (до паттернов) | 120 | 1.000 | 0.386 | 1.392 | 66.116 |
| 60 | Pattern balance (без preferred) | 120 | 1.000 | 0.209 | 0.642 | 110.295 |
| 60 | Pattern + preferred | 120 | 1.000 | 0.443 | 1.308 | 152.497 |
| 90 | Legacy (до паттернов) | 120 | 1.000 | 0.464 | 1.708 | 75.390 |
| 90 | Pattern balance (без preferred) | 120 | 1.000 | 0.282 | 0.775 | 124.473 |
| 90 | Pattern + preferred | 120 | 1.000 | 0.537 | 1.608 | 173.012 |
| 120 | Legacy (до паттернов) | 120 | 1.000 | 0.581 | 2.308 | 82.137 |
| 120 | Pattern balance (без preferred) | 120 | 1.000 | 0.428 | 1.075 | 136.498 |
| 120 | Pattern + preferred | 120 | 1.000 | 0.634 | 2.208 | 183.828 |

## 6. Срез по цели

| goal | variant | n_ok | preferred_hits | preferred_coverage | family_coverage |
|---|---|---|---|---|---|
| conditioning | Legacy (до паттернов) | 150 | 5.460 | 0.568 | 0.374 |
| conditioning | Pattern balance (без preferred) | 150 | 5.073 | 0.650 | 0.501 |
| conditioning | Pattern + preferred | 150 | 9.927 | 0.800 | 0.485 |
| hypertrophy | Legacy (до паттернов) | 150 | 3.127 | 0.473 | 0.310 |
| hypertrophy | Pattern balance (без preferred) | 150 | 2.713 | 0.552 | 0.407 |
| hypertrophy | Pattern + preferred | 150 | 5.633 | 0.754 | 0.383 |
| mobility | Legacy (до паттернов) | 150 | 4.427 | 0.476 | 0.359 |
| mobility | Pattern balance (без preferred) | 150 | 4.093 | 0.589 | 0.481 |
| mobility | Pattern + preferred | 150 | 7.600 | 0.745 | 0.490 |
| strength | Legacy (до паттернов) | 150 | 3.667 | 0.631 | 0.339 |
| strength | Pattern balance (без preferred) | 150 | 3.060 | 0.701 | 0.479 |
| strength | Pattern + preferred | 150 | 6.433 | 0.873 | 0.407 |

## 7. Примеры планов

### P0321 — Intermediate, 60 мин, Chest, Middle Back

Цель: **strength**, инвентарь: `mixed`, травмы: `knee_shoulder`, preferred: `horizontal_push, horizontal_pull, core_anti_movement`

**Legacy (до паттернов)** — push/pull 3/2, preferred-hits 4, дубликаты 0.40, primary: `horizontal_push > horizontal_pull > horizontal_push > vertical_pull > horizontal_push`

1. Total Fitness Weighted Push-Up — horizontal_push 94%
2. Alternating Kettlebell Row — horizontal_pull 88%
3. Holman Alternating Staggered Push-Up — horizontal_push 97%
4. Mixed Grip Chin — vertical_pull 95%
5. Incline Push-Up — horizontal_push 98%

**Pattern balance (без preferred)** — push/pull 2/2, preferred-hits 3, дубликаты 0.17, primary: `horizontal_push > horizontal_pull > horizontal_push > vertical_pull > carry_locomotion`

1. Total Fitness Weighted Push-Up — horizontal_push 94%
2. Alternating Kettlebell Row — horizontal_pull 88%
3. Total Fitness Plyo Push-Up — horizontal_push 97%, explosive_plyometric 86%
4. Mixed Grip Chin — vertical_pull 95%
5. Swimming — carry_locomotion 91%

**Pattern + preferred** — push/pull 2/2, preferred-hits 8, дубликаты 0.55, primary: `horizontal_push > horizontal_pull > horizontal_push > vertical_pull > core_anti_movement`

1. Total Fitness Weighted Push-Up — horizontal_push 94%
2. Kettlebell alternating renegade row — horizontal_pull 95%, core_anti_movement 89%, explosive_plyometric 40%
3. Holman Hand-Elevated Push-Up with Hand Row — horizontal_push 67%, core_anti_movement 64%, horizontal_pull 57%
4. Mixed Grip Chin — vertical_pull 95%
5. Holman Dynamo Push-Up — core_anti_movement 76%, horizontal_push 73%, explosive_plyometric 73%

### P0154 — Beginner, 60 мин, Quadriceps, Hamstrings, Glutes

Цель: **hypertrophy**, инвентарь: `mixed`, травмы: `shoulder`, preferred: `knee_dominant, hip_dominant, lunge_unilateral, local_isolation`

**Legacy (до паттернов)** — push/pull 0/0, preferred-hits 5, дубликаты 0.43, primary: `hip_dominant > hip_dominant > hip_dominant > explosive_plyometric > mobility_stretch`

1. Squat with Chains — hip_dominant 76%, knee_dominant 62%
2. Clean Deadlift — hip_dominant 98%
3. Kneeling Squat — hip_dominant 77%
4. Frog Hops — explosive_plyometric 93%, knee_dominant 93%
5. 90/90 Hamstring — mobility_stretch 89%

**Pattern balance (без preferred)** — push/pull 0/0, preferred-hits 7, дубликаты 0.42, primary: `hip_dominant > local_isolation > hip_dominant > knee_dominant > knee_dominant`

1. Kettlebell Dead Clean — hip_dominant 97%, explosive_plyometric 92%, vertical_push 44%
2. Single-arm triceps kick-back — local_isolation 96%
3. Squat with Chains — hip_dominant 76%, knee_dominant 62%
4. Alternating lunge jump — knee_dominant 99%, explosive_plyometric 99%, lunge_unilateral 97%
5. Holman Burpee with Belly Touch — knee_dominant 95%, explosive_plyometric 77%, horizontal_push 66%

**Pattern + preferred** — push/pull 0/0, preferred-hits 10, дубликаты 0.58, primary: `hip_dominant > knee_dominant > lunge_unilateral > hip_dominant > knee_dominant`

1. Squat with Chains — hip_dominant 76%, knee_dominant 62%
2. Alternating lunge jump — knee_dominant 99%, explosive_plyometric 99%, lunge_unilateral 97%
3. UN Rear Foot Elevated Split Squat — lunge_unilateral 95%, knee_dominant 91%
4. Dumbbell Lying Hamstring Curl — hip_dominant 92%, local_isolation 86%
5. Holman Lunge Jump to Squat Jump — knee_dominant 100%, explosive_plyometric 98%, lunge_unilateral 98%

### P0007 — Expert, 60 мин, Chest, Middle Back, Quadriceps, Abdominals

Цель: **conditioning**, инвентарь: `mixed`, травмы: `knee`, preferred: `knee_dominant, horizontal_push, horizontal_pull, core_anti_movement, carry_locomotion`

**Legacy (до паттернов)** — push/pull 2/0, preferred-hits 4, дубликаты 0.40, primary: `horizontal_push > horizontal_push > hip_dominant > core_anti_movement`

1. Decline barbell bench press — horizontal_push 90%
2. Decline dumbbell chest fly — horizontal_push 91%
3. Single-arm side deadlift — hip_dominant 90%, core_anti_movement 65%
4. Mountain climber — core_anti_movement 97%

**Pattern balance (без preferred)** — push/pull 1/1, preferred-hits 5, дубликаты 0.17, primary: `horizontal_push > hip_dominant > horizontal_pull > core_anti_movement`

1. Decline barbell bench press — horizontal_push 90%
2. Single-arm side deadlift — hip_dominant 90%, core_anti_movement 65%
3. HM Alternating Bent-Over Quick Row — horizontal_pull 96%
4. Wall mountain climber — core_anti_movement 90%, carry_locomotion 42%

**Pattern + preferred** — push/pull 1/1, preferred-hits 7, дубликаты 0.33, primary: `horizontal_push > horizontal_pull > core_anti_movement > explosive_plyometric`

1. Decline barbell bench press — horizontal_push 90%
2. Kettlebell alternating renegade row — horizontal_pull 95%, core_anti_movement 89%, explosive_plyometric 40%
3. Wall mountain climber — core_anti_movement 90%, carry_locomotion 42%
4. Dumbbell lateral hop — explosive_plyometric 91%, knee_dominant 78%, carry_locomotion 49%

### P0048 — Intermediate, 90 мин, Abdominals, Lower Back

Цель: **mobility**, инвентарь: `home`, травмы: `knee_shoulder`, preferred: `core_anti_movement, rotation_spiral, core_flexion_ext, mobility_stretch`

**Legacy (до паттернов)** — push/pull 0/0, preferred-hits 6, дубликаты 0.40, primary: `core_anti_movement > hip_dominant > core_anti_movement > core_flexion_ext > carry_locomotion > core_flexion_ext > rotation_spiral`

1. Mountain climber — core_anti_movement 97%
2. HM Kettlebell Swing — hip_dominant 98%, explosive_plyometric 97%
3. Wall mountain climber — core_anti_movement 90%, carry_locomotion 42%
4. Weighted back extension — core_flexion_ext 69%
5. Total Fitness Spider Crawl (Unweighted) — carry_locomotion 98%
6. MetaBurn Alternating Superman — core_flexion_ext 55%
7. Holman Weighted Seated Killer Abs to Russian Twist — rotation_spiral 98%, core_flexion_ext 90%

**Pattern balance (без preferred)** — push/pull 0/1, preferred-hits 6, дубликаты 0.18, primary: `rotation_spiral > hip_dominant > horizontal_pull > mobility_stretch > core_anti_movement > local_isolation > core_anti_movement`

1. Holman Weighted Seated Killer Abs to Russian Twist — rotation_spiral 98%, core_flexion_ext 90%
2. HM Kettlebell Swing — hip_dominant 98%, explosive_plyometric 97%
3. HM Alternating Dumbbell Plank Row — horizontal_pull 93%, core_anti_movement 91%
4. Hug A Ball — mobility_stretch 61%
5. Mountain climber — core_anti_movement 97%
6. Lying rear delt Y — local_isolation 89%
7. Wall mountain climber — core_anti_movement 90%, carry_locomotion 42%

**Pattern + preferred** — push/pull 0/0, preferred-hits 10, дубликаты 0.43, primary: `rotation_spiral > hip_dominant > core_anti_movement > mobility_stretch > core_anti_movement > rotation_spiral > core_anti_movement`

1. Holman Weighted Seated Killer Abs to Russian Twist — rotation_spiral 98%, core_flexion_ext 90%
2. HM Kettlebell Swing — hip_dominant 98%, explosive_plyometric 97%
3. Holman Alternating Crab Reach — core_anti_movement 88%, rotation_spiral 84%, mobility_stretch 66%
4. HM Dive-Bomber — mobility_stretch 75%, horizontal_push 50%
5. Mountain climber — core_anti_movement 97%
6. HM Spine Twist — rotation_spiral 93%, mobility_stretch 91%
7. Wall mountain climber — core_anti_movement 90%, carry_locomotion 42%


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
