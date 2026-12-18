# Stage 01 — Gold annotation statistics & audit

- **Сгенерировано:** `2026-12-04 14:24:06`
- **Каталог данных:** `research\data\splits`
- **Источники:** `gold_dev.csv`, `gold_test.csv` (Gold = 450 строк)
- **Критерий полной разметки:** все 14 целевых колонок принимают строго `0` или `1`, сумма меток ≥ 1.
- **Статус:** **ГОТОВО** — полностью размечено 450 из 450 строк.
- **Найдено аномалий:** 52
- **Строк с annotation_notes:** 101

## 1. Полнота и типы

Проверялись все 14 целевых колонок. Пустые значения, `NaN` и любые значения кроме `0`/`1` считаются пропусками; такие строки исключаются из статистики и аудита аномалий.

### 1.1 Сводка

| Выборка | Строк | Полностью размечено | Неполных строк | Пропущено ячеек | Строк с 0 меток | С annotation_notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gold_dev | 150 | 150 | 0 | 0 | 0 | 32 |
| gold_test | 300 | 300 | 0 | 0 | 0 | 69 |
| **Gold** | 450 | 450 | 0 | 0 | 0 | 101 |

### 1.2 Пропуски и недопустимые значения

_Пропусков нет: все строки Gold имеют полную разметку 14 меток._

### 1.3 Строки с нулевой суммой меток

_Строк с суммой меток `0` среди полностью размеченных нет._

## 2. Аудит аномалий

Аудит выполнен только по полностью размеченным строкам. Предупреждения не меняют данные — спорные случаи нужно проверить вручную.

### 2.1 Сводка по правилам

| Правило | Условие | Найдено |
| --- | --- | ---: |
| `stretching_without_mobility` | `Type=Stretching`, но `mobility_stretch=0` | 3 |
| `plyometrics_without_explosive` | `Type=Plyometrics`, но `explosive_plyometric=0` | 2 |
| `compound_only_isolation` | `Is_Compound=1`, но единственная метка — `local_isolation` | 13 |
| `isolation_many_patterns` | `Is_Compound=0`, но выбрано ≥3 паттернов | 34 |
| `loaded_mobility_only` | `Equipment` = Barbell/Dumbbell и только `mobility_stretch` без других меток | 0 |

### 2.2 Детали

#### `stretching_without_mobility` — `Type=Stretching`, но `mobility_stretch=0`

Найдено: **3**.

| Файл | row_idx | Title | Type | Equipment | Is_Compound | Метки |
| --- | --- | --- | --- | --- | --- | --- |
| gold_dev.csv | `2737` | Shoulder T | Stretching | Body Only | 0 | local_isolation |
| gold_test.csv | `220` | Toe Touchers | Stretching | Body Only | 0 | core_flexion_ext |
| gold_test.csv | `221` | Lower Back Curl | Stretching | Body Only | 0 | core_flexion_ext |


#### `plyometrics_without_explosive` — `Type=Plyometrics`, но `explosive_plyometric=0`

Найдено: **2**.

| Файл | row_idx | Title | Type | Equipment | Is_Compound | Метки |
| --- | --- | --- | --- | --- | --- | --- |
| gold_dev.csv | `976` | Isometric Chest Squeezes | Plyometrics | Body Only | 1 | horizontal_push |
| gold_test.csv | `231` | Wall mountain climber | Plyometrics | Body Only | 1 | core_anti_movement |


#### `compound_only_isolation` — `Is_Compound=1`, но единственная метка — `local_isolation`

Найдено: **13**.

| Файл | row_idx | Title | Type | Equipment | Is_Compound | Метки |
| --- | --- | --- | --- | --- | --- | --- |
| gold_dev.csv | `1434` | Bent-over dumbbell rear delt fly | Strength | Dumbbell | 1 | local_isolation |
| gold_dev.csv | `2466` | Incline Front Barbell Raise - Gethin Variation | Strength | Barbell | 1 | local_isolation |
| gold_dev.csv | `2574` | Incline Rear-Delt Fly - Gethin Variation | Strength | Dumbbell | 1 | local_isolation |
| gold_dev.csv | `2622` | King Maker Dumbbell Shrug | Strength | Dumbbell | 1 | local_isolation |
| gold_test.csv | `1135` | Machine rear delt fly | Strength | Dumbbell | 1 | local_isolation |
| gold_test.csv | `1752` | Standing dumbbell upright row | Strength | Dumbbell | 1 | local_isolation |
| gold_test.csv | `2449` | Barbell upright row | Strength | Barbell | 1 | local_isolation |
| gold_test.csv | `2469` | AM Upright Row | Strength | Barbell | 1 | local_isolation |
| gold_test.csv | `2539` | Dumbbell external shoulder rotation | Strength | Dumbbell | 1 | local_isolation |
| gold_test.csv | `2547` | Reverse Flyes With External Rotation | Strength | Dumbbell | 1 | local_isolation |
| gold_test.csv | `2550` | Dumbbell Scaption | Strength | Dumbbell | 1 | local_isolation |
| gold_test.csv | `2562` | FYR Dumbbell Tempo L-Raise | Strength | Dumbbell | 1 | local_isolation |
| gold_test.csv | `2632` | 30 Shoulders Standing Dumbbell Upright Row | Strength | Dumbbell | 1 | local_isolation |


#### `isolation_many_patterns` — `Is_Compound=0`, но выбрано ≥3 паттернов

Найдено: **34**.

| Файл | row_idx | Title | Type | Equipment | Is_Compound | Метки |
| --- | --- | --- | --- | --- | --- | --- |
| gold_dev.csv | `59` | Dumbbell V-sit cross jab- | Strength | Dumbbell | 0 | horizontal_push, core_anti_movement, rotation_spiral |
| gold_dev.csv | `294` | Gorilla burpee | Strength | Body Only | 0 | knee_dominant, lunge_unilateral, horizontal_push, explosive_plyometric |
| gold_dev.csv | `489` | Holman Straight Plank Pike to Renegade Row | Strength | Body Only | 0 | horizontal_pull, core_flexion_ext, core_anti_movement |
| gold_dev.csv | `1005` | Holman Hand-Elevated Push-Up with Hand Row | Strength | Body Only | 0 | horizontal_push, horizontal_pull, core_anti_movement |
| gold_dev.csv | `1016` | Holman Jump to Push-Up | Strength | Body Only | 0 | knee_dominant, horizontal_push, explosive_plyometric |
| gold_dev.csv | `1991` | Tire flip | Strongman | Other | 0 | hip_dominant, horizontal_push, explosive_plyometric |
| gold_dev.csv | `2048` | Holman Weighted Burpee to 180 Jump | Strength | Other | 0 | knee_dominant, rotation_spiral, explosive_plyometric |
| gold_dev.csv | `2054` | ACFT Sprint-drag-carry | Strength | Other | 0 | core_anti_movement, carry_locomotion, explosive_plyometric |
| gold_dev.csv | `2187` | Walking lunge with hip extension | Strength | Body Only | 0 | knee_dominant, hip_dominant, lunge_unilateral |
| gold_dev.csv | `2221` | HM Tuck-Up Burpee | Strength | Body Only | 0 | knee_dominant, core_flexion_ext, explosive_plyometric |
| gold_dev.csv | `2275` | Holman Hands-Elevated Lunge Jump | Strength | Body Only | 0 | knee_dominant, lunge_unilateral, explosive_plyometric |
| gold_dev.csv | `2350` | Holman Left Squat Thrust | Strength | Body Only | 0 | knee_dominant, lunge_unilateral, explosive_plyometric |
| gold_dev.csv | `2355` | Holman 180 Jump Hop Forward Hop Back | Strength | Body Only | 0 | knee_dominant, rotation_spiral, explosive_plyometric |
| gold_dev.csv | `2398` | FYR2 Reverse Burpee | Strength | Body Only | 0 | knee_dominant, core_flexion_ext, explosive_plyometric |
| gold_dev.csv | `2400` | FYR2 Reverse Burpee Tuck Jump | Strength | Body Only | 0 | knee_dominant, core_flexion_ext, explosive_plyometric |
| gold_dev.csv | `2461` | Axle Clean And Press | Strongman | Barbell | 0 | hip_dominant, vertical_push, explosive_plyometric |
| gold_test.csv | `117` | Holman Boat with Weighted Cross Punch | Strength | Other | 0 | horizontal_push, core_anti_movement, rotation_spiral |
| gold_test.csv | `128` | Holman Plate Burpee | Strength | Other | 0 | knee_dominant, horizontal_push, explosive_plyometric |
| gold_test.csv | `328` | Prison Push-Up | Strength | Body Only | 0 | knee_dominant, horizontal_push, explosive_plyometric |
| gold_test.csv | `536` | Holman Left Hip Drop Push-Up | Strength | Body Only | 0 | horizontal_push, core_anti_movement, rotation_spiral |
| gold_test.csv | `1038` | FYR2 Push-Up-Breakdancer-Shoulder-Tap Complex | Strength | Body Only | 0 | horizontal_push, core_anti_movement, rotation_spiral |
| gold_test.csv | `1610` | HM Downward Dog To Left Leg Extension To Warrior Pose | Strength | Body Only | 0 | knee_dominant, lunge_unilateral, mobility_stretch |
| gold_test.csv | `2045` | Holman Squat Jump to Overhead Press | Strength | Other | 0 | knee_dominant, vertical_push, explosive_plyometric |
| gold_test.csv | `2156` | Side Lunge Touching Heel | Strength | Body Only | 0 | knee_dominant, lunge_unilateral, rotation_spiral |
| gold_test.csv | `2272` | Holman 180 Jump | Strength | Body Only | 0 | knee_dominant, rotation_spiral, explosive_plyometric |
| gold_test.csv | `2278` | Holman Hands-Elevated Squat Thrust to Split Jack | Strength | Body Only | 0 | knee_dominant, core_anti_movement, explosive_plyometric |
| gold_test.csv | `2296` | Holman Lunge Jump | Strength | Body Only | 0 | knee_dominant, lunge_unilateral, explosive_plyometric |
| gold_test.csv | `2302` | Holman Plyometric Jump to 180 Jump | Strength | Body Only | 0 | knee_dominant, rotation_spiral, explosive_plyometric |
| gold_test.csv | `2306` | Holman Flying Squat Thrust to Shoulder Tap | Strength | Body Only | 0 | knee_dominant, core_anti_movement, explosive_plyometric |
| gold_test.csv | `2326` | Holman Wide-to-Narrow Donkey Kick | Strength | Body Only | 0 | knee_dominant, core_anti_movement, explosive_plyometric |
| gold_test.csv | `2352` | Holman Alternating Single-Leg Hop to Squat to 180 Jump | Strength | Body Only | 0 | knee_dominant, lunge_unilateral, rotation_spiral, explosive_plyometric |
| gold_test.csv | `2362` | Holman Burpee with Belly Touch | Strength | Body Only | 0 | knee_dominant, horizontal_push, explosive_plyometric |
| gold_test.csv | `2384` | MetaBurn Alternating Diagonal Sprawl | Strength | Body Only | 0 | knee_dominant, rotation_spiral, explosive_plyometric |
| gold_test.csv | `2399` | FYR2 Reverse Burpee to Regular Burpee | Strength | Body Only | 0 | knee_dominant, core_flexion_ext, explosive_plyometric |


## 3. Статистика для курсовой

Все метрики рассчитаны по полностью размеченным строкам. Для Gold объединены `gold_dev` и `gold_test`.

### 3.1 Число меток на упражнение

| Показатель | gold_dev | gold_test | Gold |
| --- | ---: | ---: | ---: |
| Всего строк | 150 | 300 | 450 |
| Полностью размечено | 150 | 300 | 450 |
| Среднее | 1.52 | 1.50 | 1.51 |
| Медиана | 1.00 | 1.00 | 1.00 |
| Минимум | 1 | 1 | 1 |
| Максимум | 4 | 4 | 4 |

### 3.2 Распределение числа меток

| Число меток | gold_dev | gold_test | Gold |
| --- | ---: | ---: | ---: |
| 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 1 | 98 (65.3%) | 181 (60.3%) | 279 (62.0%) |
| 2 | 28 (18.7%) | 90 (30.0%) | 118 (26.2%) |
| 3 | 22 (14.7%) | 26 (8.7%) | 48 (10.7%) |
| 4+ | 2 (1.3%) | 3 (1.0%) | 5 (1.1%) |

_`4+` — четыре и более меток; `0` показан отдельно как нарушение полноты._

### 3.3 Частота и доля паттернов

Доли считаются от числа полностью размеченных строк. Разметка multi-label, поэтому сумма долей по 14 меткам может превышать 100%.

#### gold_dev (N=150; has_desc=True: 75, has_desc=False: 75)

| Метка | Всего | Доля | has_desc=True | Доля True | has_desc=False | Доля False |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `knee_dominant` — Коленно-доминантное | 34 | 22.7% | 13 | 17.3% | 21 | 28.0% |
| `hip_dominant` — Тазово-доминантное | 20 | 13.3% | 11 | 14.7% | 9 | 12.0% |
| `lunge_unilateral` — Выпад / односторонняя опора | 14 | 9.3% | 7 | 9.3% | 7 | 9.3% |
| `horizontal_push` — Горизонтальный жим | 24 | 16.0% | 15 | 20.0% | 9 | 12.0% |
| `vertical_push` — Вертикальный жим | 10 | 6.7% | 3 | 4.0% | 7 | 9.3% |
| `horizontal_pull` — Горизонтальная тяга | 8 | 5.3% | 2 | 2.7% | 6 | 8.0% |
| `vertical_pull` — Вертикальная тяга | 4 | 2.7% | 2 | 2.7% | 2 | 2.7% |
| `core_flexion_ext` — Сгибание / разгибание корпуса | 17 | 11.3% | 8 | 10.7% | 9 | 12.0% |
| `core_anti_movement` — Стабилизация кора / изометрия | 16 | 10.7% | 6 | 8.0% | 10 | 13.3% |
| `rotation_spiral` — Вращение / ротация | 8 | 5.3% | 3 | 4.0% | 5 | 6.7% |
| `carry_locomotion` — Перенос груза / локомоция | 6 | 4.0% | 3 | 4.0% | 3 | 4.0% |
| `explosive_plyometric` — Взрывное / плиометрика | 31 | 20.7% | 13 | 17.3% | 18 | 24.0% |
| `mobility_stretch` — Растяжка / мобильность | 12 | 8.0% | 2 | 2.7% | 10 | 13.3% |
| `local_isolation` — Локальная изоляция | 24 | 16.0% | 16 | 21.3% | 8 | 10.7% |


#### gold_test (N=300; has_desc=True: 150, has_desc=False: 150)

| Метка | Всего | Доля | has_desc=True | Доля True | has_desc=False | Доля False |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `knee_dominant` — Коленно-доминантное | 65 | 21.7% | 30 | 20.0% | 35 | 23.3% |
| `hip_dominant` — Тазово-доминантное | 26 | 8.7% | 12 | 8.0% | 14 | 9.3% |
| `lunge_unilateral` — Выпад / односторонняя опора | 24 | 8.0% | 9 | 6.0% | 15 | 10.0% |
| `horizontal_push` — Горизонтальный жим | 46 | 15.3% | 23 | 15.3% | 23 | 15.3% |
| `vertical_push` — Вертикальный жим | 19 | 6.3% | 7 | 4.7% | 12 | 8.0% |
| `horizontal_pull` — Горизонтальная тяга | 15 | 5.0% | 9 | 6.0% | 6 | 4.0% |
| `vertical_pull` — Вертикальная тяга | 10 | 3.3% | 9 | 6.0% | 1 | 0.7% |
| `core_flexion_ext` — Сгибание / разгибание корпуса | 31 | 10.3% | 16 | 10.7% | 15 | 10.0% |
| `core_anti_movement` — Стабилизация кора / изометрия | 51 | 17.0% | 16 | 10.7% | 35 | 23.3% |
| `rotation_spiral` — Вращение / ротация | 20 | 6.7% | 5 | 3.3% | 15 | 10.0% |
| `carry_locomotion` — Перенос груза / локомоция | 18 | 6.0% | 7 | 4.7% | 11 | 7.3% |
| `explosive_plyometric` — Взрывное / плиометрика | 54 | 18.0% | 15 | 10.0% | 39 | 26.0% |
| `mobility_stretch` — Растяжка / мобильность | 19 | 6.3% | 6 | 4.0% | 13 | 8.7% |
| `local_isolation` — Локальная изоляция | 53 | 17.7% | 32 | 21.3% | 21 | 14.0% |


#### Gold (N=450; has_desc=True: 225, has_desc=False: 225)

| Метка | Всего | Доля | has_desc=True | Доля True | has_desc=False | Доля False |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `knee_dominant` — Коленно-доминантное | 99 | 22.0% | 43 | 19.1% | 56 | 24.9% |
| `hip_dominant` — Тазово-доминантное | 46 | 10.2% | 23 | 10.2% | 23 | 10.2% |
| `lunge_unilateral` — Выпад / односторонняя опора | 38 | 8.4% | 16 | 7.1% | 22 | 9.8% |
| `horizontal_push` — Горизонтальный жим | 70 | 15.6% | 38 | 16.9% | 32 | 14.2% |
| `vertical_push` — Вертикальный жим | 29 | 6.4% | 10 | 4.4% | 19 | 8.4% |
| `horizontal_pull` — Горизонтальная тяга | 23 | 5.1% | 11 | 4.9% | 12 | 5.3% |
| `vertical_pull` — Вертикальная тяга | 14 | 3.1% | 11 | 4.9% | 3 | 1.3% |
| `core_flexion_ext` — Сгибание / разгибание корпуса | 48 | 10.7% | 24 | 10.7% | 24 | 10.7% |
| `core_anti_movement` — Стабилизация кора / изометрия | 67 | 14.9% | 22 | 9.8% | 45 | 20.0% |
| `rotation_spiral` — Вращение / ротация | 28 | 6.2% | 8 | 3.6% | 20 | 8.9% |
| `carry_locomotion` — Перенос груза / локомоция | 24 | 5.3% | 10 | 4.4% | 14 | 6.2% |
| `explosive_plyometric` — Взрывное / плиометрика | 85 | 18.9% | 28 | 12.4% | 57 | 25.3% |
| `mobility_stretch` — Растяжка / мобильность | 31 | 6.9% | 8 | 3.6% | 23 | 10.2% |
| `local_isolation` — Локальная изоляция | 77 | 17.1% | 48 | 21.3% | 29 | 12.9% |


### 3.4 Топ-10 пар совместно встречающихся меток

#### gold_dev

| # | Пара меток | Совместно | Доля строк |
| ---: | --- | ---: | ---: |
| 1 | `explosive_plyometric` + `knee_dominant` | 17 | 11.3% |
| 2 | `knee_dominant` + `lunge_unilateral` | 12 | 8.0% |
| 3 | `explosive_plyometric` + `hip_dominant` | 7 | 4.7% |
| 4 | `explosive_plyometric` + `lunge_unilateral` | 7 | 4.7% |
| 5 | `explosive_plyometric` + `horizontal_push` | 6 | 4.0% |
| 6 | `core_flexion_ext` + `explosive_plyometric` | 4 | 2.7% |
| 7 | `explosive_plyometric` + `vertical_push` | 4 | 2.7% |
| 8 | `core_anti_movement` + `horizontal_pull` | 3 | 2.0% |
| 9 | `core_anti_movement` + `knee_dominant` | 3 | 2.0% |
| 10 | `core_flexion_ext` + `knee_dominant` | 3 | 2.0% |


#### gold_test

| # | Пара меток | Совместно | Доля строк |
| ---: | --- | ---: | ---: |
| 1 | `explosive_plyometric` + `knee_dominant` | 28 | 9.3% |
| 2 | `knee_dominant` + `lunge_unilateral` | 20 | 6.7% |
| 3 | `explosive_plyometric` + `hip_dominant` | 13 | 4.3% |
| 4 | `explosive_plyometric` + `horizontal_push` | 9 | 3.0% |
| 5 | `explosive_plyometric` + `vertical_push` | 8 | 2.7% |
| 6 | `carry_locomotion` + `core_anti_movement` | 7 | 2.3% |
| 7 | `core_anti_movement` + `core_flexion_ext` | 7 | 2.3% |
| 8 | `core_anti_movement` + `rotation_spiral` | 7 | 2.3% |
| 9 | `explosive_plyometric` + `lunge_unilateral` | 6 | 2.0% |
| 10 | `knee_dominant` + `local_isolation` | 6 | 2.0% |


#### Gold

| # | Пара меток | Совместно | Доля строк |
| ---: | --- | ---: | ---: |
| 1 | `explosive_plyometric` + `knee_dominant` | 45 | 10.0% |
| 2 | `knee_dominant` + `lunge_unilateral` | 32 | 7.1% |
| 3 | `explosive_plyometric` + `hip_dominant` | 20 | 4.4% |
| 4 | `explosive_plyometric` + `horizontal_push` | 15 | 3.3% |
| 5 | `explosive_plyometric` + `lunge_unilateral` | 13 | 2.9% |
| 6 | `explosive_plyometric` + `vertical_push` | 12 | 2.7% |
| 7 | `carry_locomotion` + `core_anti_movement` | 9 | 2.0% |
| 8 | `core_anti_movement` + `rotation_spiral` | 9 | 2.0% |
| 9 | `core_anti_movement` + `core_flexion_ext` | 8 | 1.8% |
| 10 | `hip_dominant` + `lunge_unilateral` | 8 | 1.8% |


## 4. Заполненные annotation_notes

Всего строк с заметками: **101** (gold_dev: 32, gold_test: 69).

| Файл | row_idx | Title | Метки | annotation_notes |
| --- | --- | --- | --- | --- |
| gold_dev.csv | `59` | Dumbbell V-sit cross jab- | horizontal_push, core_anti_movement, rotation_spiral | conf=medium; удержание V-sit с кросс-ударами |
| gold_dev.csv | `294` | Gorilla burpee | knee_dominant, lunge_unilateral, horizontal_push, explosive_plyometric | noise: BodyPart=Abdominals, Isolation в датасете; по факту выпад, присед и бёрпи |
| gold_dev.csv | `333` | Lateral ape | knee_dominant, explosive_plyometric | noise: BodyPart=Abdominals, Isolation в датасете; по факту прыжковое перемещение в приседе |
| gold_dev.csv | `336` | HM Alternating Lunge Reach | knee_dominant, lunge_unilateral | noise: BodyPart=Abdominals в датасете; по факту выпады |
| gold_dev.csv | `398` | UNS Foam Roll | mobility_stretch | noise: Type=Strength, BodyPart=Abdominals в датасете; по факту МФР (foam roll) |
| gold_dev.csv | `400` | UNS Rocking Adductor Stretch | mobility_stretch | noise: Type=Strength, BodyPart=Abdominals в датасете; по факту растяжка приводящих |
| gold_dev.csv | `452` | Holman Seated Pike | core_flexion_ext | conf=medium; динамический подъём прямых ног сидя с удержанием корпуса |
| gold_dev.csv | `522` | Holman Towel Burpee | knee_dominant, core_anti_movement | conf=medium; в Desc нет отжимания и прыжка (скольжение на полотенце) |
| gold_dev.csv | `583` | MetaBurn Plyo Push-Up | horizontal_push, explosive_plyometric | noise: BodyPart=Abdominals в датасете; по факту плиометрические отжимания |
| gold_dev.csv | `673` | Side Leg Raises | mobility_stretch | conf=medium; Type=Stretching, если силовое отведение — local_isolation |
| gold_dev.csv | `969` | Sphinx push-up | horizontal_push | conf=medium; трицепсовый вариант отжиманий |
| gold_dev.csv | `976` | Isometric Chest Squeezes | horizontal_push | noise: Type=Plyometrics, Is_Compound=1 в исходном датасете, по факту изометрия грудных |
| gold_dev.csv | `1141` | Total Fitness Weighted Push-Up | horizontal_push | noise: Equipment=Dumbbell в датасете; в Desc указан блин (plate) |
| gold_dev.csv | `1254` | HM Right Side Iron Cross | mobility_stretch | noise: Type=Strength, BodyPart=Glutes в датасете; по Desc это растяжка |
| gold_dev.csv | `1274` | Holman Daisy Cutter | knee_dominant, hip_dominant | conf=medium; в Desc подконтрольное движение без прыжка |
| gold_dev.csv | `1434` | Bent-over dumbbell rear delt fly | local_isolation | noise: BodyPart=Lats, Compound в датасете; по факту изоляция задних дельт |
| gold_dev.csv | `1464` | Standing dumbbell knee crunch | core_flexion_ext | noise: BodyPart=Lats в датасете; по факту скручивания на пресс стоя с гантелями над головой |
| gold_dev.csv | `1737` | HM Angel Stretch | mobility_stretch | noise: Type=Strength в датасете; по факту мобилизация/растяжка |
| gold_dev.csv | `1795` | Push-press | vertical_push, explosive_plyometric | noise: BodyPart=Quadriceps в датасете; по факту толчковый жим над головой |
| gold_dev.csv | `1812` | Hack Squat | knee_dominant | noise: Equipment=Barbell в датасете, в Desc указан тренажёр |
| gold_dev.csv | `1991` | Tire flip | hip_dominant, horizontal_push, explosive_plyometric | conf=medium; подъём из положения тяги с взрывным опрокидыванием шины |
| gold_dev.csv | `1993` | Bear crawl sled drag | core_anti_movement, carry_locomotion | conf=medium; ползание (bear crawl) с буксировкой саней |
| gold_dev.csv | `2048` | Holman Weighted Burpee to 180 Jump | knee_dominant, rotation_spiral, explosive_plyometric | conf=medium; в Desc нет отжимания |
| gold_dev.csv | `2113` | Side-to-side box skip | knee_dominant, lunge_unilateral, explosive_plyometric | conf=medium; латеральные прыжки со сменой опорной ноги на боксе |
| gold_dev.csv | `2221` | HM Tuck-Up Burpee | knee_dominant, core_flexion_ext, explosive_plyometric | conf=medium; в Desc нет отжимания |
| gold_dev.csv | `2233` | HM Comet | knee_dominant, explosive_plyometric | conf=low; пустое Desc, вероятны прыжки/приседания |
| gold_dev.csv | `2410` | Medicine ball jumping jill | explosive_plyometric | conf=medium; плиометрическое упражнение по типу jumping jack с медболом |
| gold_dev.csv | `2473` | Single-arm incline cable cross-over | horizontal_push | noise: BodyPart=Shoulders, Equipment=Barbell в датасете; по факту сведение в кроссовере на грудные |
| gold_dev.csv | `2593` | CM Forward Shoulder Press | vertical_push | conf=medium; угол жима не уточнён (нет Desc) |
| gold_dev.csv | `2729` | Shadow boxing | horizontal_push, rotation_spiral | conf=medium; удары руками (жимовый паттерн) с ротацией корпуса |
| gold_dev.csv | `2737` | Shoulder T | local_isolation | noise: Type=Stretching, Equipment=Body Only в датасете; по Desc это разведения в наклоне на задние дельты |
| gold_dev.csv | `2818` | Body Triceps Press Using Flat Bench | local_isolation | conf=medium; разгибания рук на трицепс с весом тела |
| gold_test.csv | `31` | Holman Kettlebell Up to Elbow Down | core_anti_movement | conf=low; пустое Desc, вероятна планка с переходом на локти или полуподъём с гирей |
| gold_test.csv | `61` | Dumbbell Get-Up Sit-Up | core_flexion_ext, core_anti_movement | conf=medium; подъём корпуса (sit-up) с удержанием гантели над плечом |
| gold_test.csv | `64` | Holman Boat with Feet Push-Out and Overhead Press | vertical_push, core_anti_movement | conf=medium; удержание лодочки с выпрямлением ног и жимом гантели над головой |
| gold_test.csv | `94` | Otis-Up | core_flexion_ext | conf=medium; ситап с отягощением на наклонной скамье |
| gold_test.csv | `100` | FYR Rope Jumping | explosive_plyometric | noise: BodyPart=Abdominals в датасете; по факту прыжки на скакалке |
| gold_test.csv | `117` | Holman Boat with Weighted Cross Punch | horizontal_push, core_anti_movement, rotation_spiral | conf=medium; удержание лодочки с ротационными кросс-ударами |
| gold_test.csv | `128` | Holman Plate Burpee | knee_dominant, horizontal_push, explosive_plyometric | noise: BodyPart=Abdominals, Isolation в датасете; по факту бёрпи |
| gold_test.csv | `142` | Holman Seated Killer Abs Overhead Press | vertical_push, core_anti_movement | conf=medium; пустое Desc, жим над головой в сидячем удержании корпуса |
| gold_test.csv | `220` | Toe Touchers | core_flexion_ext | noise: Type=Stretching, по факту скручивания на пресс |
| gold_test.csv | `221` | Lower Back Curl | core_flexion_ext | noise: Type=Stretching, BodyPart=Abdominals в датасете; по факту разгибание спины (back extension) |
| gold_test.csv | `231` | Wall mountain climber | core_anti_movement | conf=medium; упор в стену (наклонная планка) с подъёмом коленей |
| gold_test.csv | `304` | Front kick-through | core_anti_movement, rotation_spiral | conf=medium; смена опоры из позиции медведя с ротацией и выносом ноги |
| gold_test.csv | `328` | Prison Push-Up | knee_dominant, horizontal_push, explosive_plyometric | noise: BodyPart=Abdominals, Isolation в датасете; по факту бёрпи с отжиманием и прыжком |
| gold_test.csv | `352` | HM Side-Plank with Hip Touch | core_flexion_ext, core_anti_movement | conf=medium; динамическая боковая планка с латеральным сгибанием |
| gold_test.csv | `392` | UNS Foam Roll Thigh | mobility_stretch | noise: Type=Strength, BodyPart=Abdominals в датасете; по факту МФР бедра (foam roll) |
| gold_test.csv | `397` | UNS Lat stretch | mobility_stretch | noise: Type=Strength, BodyPart=Abdominals в датасете; по факту статическая растяжка широчайших |
| gold_test.csv | `477` | Holman Straight Plank Right-Left Jack to Split Jack | core_anti_movement, explosive_plyometric | conf=medium; планка с прыжковыми разведениями ног |
| gold_test.csv | `482` | Holman Boat Press with Leg Extension | core_flexion_ext, core_anti_movement | conf=medium; динамическая лодочка с выпрямлением ног и подъёмом рук без веса |
| gold_test.csv | `567` | Hang from bar | vertical_pull | conf=medium; noise: BodyPart=Abdominals в датасете; статический вис на перекладине |
| gold_test.csv | `573` | MetaBurn Alternating Knee-to-Elbow Mountain Climber | core_anti_movement, rotation_spiral | conf=medium; альпинист с приведением колена к локтю в поперечной плоскости |
| gold_test.csv | `587` | MetaBurn Scorpion | rotation_spiral, mobility_stretch | conf=medium; динамическая мобилизация с ротацией корпуса |
| gold_test.csv | `672` | Windmills | rotation_spiral, mobility_stretch | conf=medium; динамическая мобилизация с махами прямой ногой в ротацию |
| gold_test.csv | `681` | Lateral cone hop | knee_dominant, explosive_plyometric | noise: BodyPart=Adductors в датасете; по факту латеральные плиометрические прыжки |
| gold_test.csv | `685` | Traveling thigh killa | knee_dominant, explosive_plyometric | noise: BodyPart=Abductors, Isolation в датасете; по факту прыжки и приседания |
| gold_test.csv | `687` | HM Straddle Stretch | mobility_stretch | noise: BodyPart=Abductors в датасете; по Desc растяжка приводящих (adductors) и бицепса бедра |
| gold_test.csv | `700` | Banded Hammer Press - Gethin Variation | horizontal_push | noise: BodyPart=Biceps в датасете; по факту жим на грудные с резиной |
| gold_test.csv | `1020` | Scapular push-up | horizontal_push, mobility_stretch | conf=medium; динамическая мобилизация лопаток в упоре лёжа |
| gold_test.csv | `1043` | Cross-over push-up | horizontal_push, core_anti_movement | conf=medium; отжимания с перемещением рук через тумбу и стабилизацией корпуса |
| gold_test.csv | `1114` | Bent-arm dumbbell pull-over | vertical_pull | conf=medium; пуловер с акцентом на грудные и широчайшие (паттерн разгибания плеча сверху вниз) |
| gold_test.csv | `1135` | Machine rear delt fly | local_isolation | noise: BodyPart=Chest, Equipment=Dumbbell, Compound в датасете; по факту обратные разведения в тренажёре на задние дельты |
| gold_test.csv | `1239` | Neck Bridge Supine | hip_dominant, core_anti_movement | conf=medium; мост на спине с упором головой (разгибание бедра и изометрия шеи/корпуса) |
| gold_test.csv | `1241` | Walking Butt Kicks | carry_locomotion, mobility_stretch | conf=medium; noise: BodyPart=Glutes в датасете; динамическая ходьба с захлёстом голени |
| gold_test.csv | `1256` | HM Hi-Low | hip_dominant | conf=low; пустое Desc, механика неясна из названия, опора на BodyPart=Glutes |
| gold_test.csv | `1263` | Barbell hip thrust- | hip_dominant | noise: Equipment=Body Only в датасете, по факту ягодичный мост со штангой |
| gold_test.csv | `1393` | HM Ninja Crawl | core_anti_movement, carry_locomotion | noise: BodyPart=Hamstrings в датасете; по факту ползание в низкой планке |
| gold_test.csv | `1395` | Single-Leg Deadlift Walk | hip_dominant, lunge_unilateral | conf=medium; шагающая румынская тяга на одной ноге |
| gold_test.csv | `1415` | Barbell pull-over to press | horizontal_push, vertical_pull | conf=medium; связка пуловера и жима лёжа со штангой |
| gold_test.csv | `1420` | FYR2 Alternating Kettlebell Swing | hip_dominant, explosive_plyometric | noise: BodyPart=Lats в датасете; по факту махи гирей |
| gold_test.csv | `1421` | FYR2 American Kettlebell Swing | hip_dominant, explosive_plyometric | noise: BodyPart=Lats в датасете; по факту американские махи гирей |
| gold_test.csv | `1424` | FYR2 Kettlebell Swing-Clean-Press Combo | hip_dominant, vertical_push, explosive_plyometric | noise: BodyPart=Lats в датасете; связка мах-взятие-жим гири |
| gold_test.csv | `1454` | Back Flyes - Gethin Variation | local_isolation | noise: BodyPart=Lats в датасете; по факту обратные разведения на задние дельты |
| gold_test.csv | `1550` | FYR Sumo Deadlift High Pull | hip_dominant, explosive_plyometric | conf=medium; тяга сумо с высокой протяжкой гири |
| gold_test.csv | `1564` | Holman Staggered-Stance Deadlift | hip_dominant, lunge_unilateral | conf=medium; становая тяга в разножке (B-stance) |
| gold_test.csv | `1596` | Pyramid | mobility_stretch | noise: Equipment=Body Only в датасете, в Desc указан фитбол |
| gold_test.csv | `1601` | Hyperextension - Gethin Variation | core_flexion_ext | conf=medium; пограничный случай между core_flexion_ext и hip_dominant |
| gold_test.csv | `1610` | HM Downward Dog To Left Leg Extension To Warrior Pose | knee_dominant, lunge_unilateral, mobility_stretch | conf=medium; динамическая йога-связка с выходом в позу воина |
| gold_test.csv | `1675` | Decline dumbbell chest fly | horizontal_push | noise: BodyPart=Middle Back в датасете; по факту сведения гантелей на нижнюю часть груди |
| gold_test.csv | `1752` | Standing dumbbell upright row | local_isolation | conf=medium; вертикальная протяжка гантелей к подбородку на дельты и трапеции |
| gold_test.csv | `1778` | Forward Band Walk | carry_locomotion, local_isolation | conf=medium; ходьба вперёд с мини-лентой на щиколотках |
| gold_test.csv | `1828` | Split Clean | hip_dominant, lunge_unilateral, explosive_plyometric | conf=medium; взятие на грудь в разножку (split) |
| gold_test.csv | `1855` | Banded Split Jerk | vertical_push, explosive_plyometric | conf=medium; сплит-приём |
| gold_test.csv | `1938` | Single-arm stiff-legged deadlift | hip_dominant | noise: BodyPart=Quadriceps, по факту задняя цепь (deadlift) |
| gold_test.csv | `1985` | MetaBurn Reverse Lunge To High Pull | knee_dominant, lunge_unilateral, local_isolation | conf=medium; high pull как отведение плеч/тяга к подбородку |
| gold_test.csv | `2025` | Hybrid deadlift | hip_dominant | noise: BodyPart=Quadriceps, по факту становая тяга (deadlift) |
| gold_test.csv | `2156` | Side Lunge Touching Heel | knee_dominant, lunge_unilateral, rotation_spiral | conf=medium; ротация корпуса при касании пятки |
| gold_test.csv | `2158` | Fast Kick With Arm Circles | carry_locomotion | conf=medium; кардио-движение на месте с махами |
| gold_test.csv | `2255` | HM Mountain Pose | core_anti_movement | noise: Type=Strength, BodyPart=Quadriceps, по факту статическая постуральная поза; conf=low |
| gold_test.csv | `2268` | Holman Towel Squat Thrust | core_flexion_ext, core_anti_movement | noise: BodyPart=Quadriceps, по факту планка со скольжением ног (core); conf=medium |
| gold_test.csv | `2373` | King Maker Burpee | knee_dominant, explosive_plyometric | conf=medium; в Desc нет явного указания отжимания |
| gold_test.csv | `2731` | Wall sprawl | core_anti_movement, explosive_plyometric | conf=medium; выход ногами на стену из упора |
| gold_test.csv | `2743` | HM Jumping Arm Circle | explosive_plyometric, local_isolation | conf=medium |
| gold_test.csv | `2747` | Shoulder extension stretch | mobility_stretch | noise: Type=Strength, по факту растяжка плечевых суставов |
| gold_test.csv | `2749` | Medicine ball scoop throw | hip_dominant, explosive_plyometric | noise: BodyPart=Shoulders, по факту взрывной бросок от бедра (hips/abs) |
| gold_test.csv | `2752` | Incline anti-gravity shoulder press | vertical_push | conf=medium; жим над головой лёжа на наклонной скамье |
| gold_test.csv | `2867` | Smith machine end-grip shoulder press | vertical_push | noise: BodyPart=Triceps, по факту жим на дельты (vertical_push) |
| gold_test.csv | `2890` | HM Chair Dip | horizontal_push | conf=medium; обратные отжимания на трицепс от стула |
| gold_test.csv | `2891` | Bench dip | horizontal_push | conf=medium; обратные отжимания на трицепс от скамьи |
| gold_test.csv | `2892` | Holman Step Triceps Dip | horizontal_push | conf=medium; обратные отжимания на трицепс от степа |
| gold_test.csv | `2893` | Holman Chair Triceps Dip | horizontal_push | conf=medium; обратные отжимания на трицепс от стула |


## 5. Артефакты и воспроизводимость

- Подробный отчёт: `research\reports\stage_01_gold_annotation_stats.md`
- График: отключён (--no-figure)
- Журнал эксперимента: `research\EXPERIMENT_LOG.md`
- Команда запуска: `python research/scripts/validate_gold.py`
- Строгий режим (ненулевой код возврата при неполной разметке): `python research/scripts/validate_gold.py --strict`

## 6. Краткий вывод

- Полнота: **OK** — все строки Gold размечены, нулевых сумм нет. Выборку можно использовать как эталон после просмотра аномалий.
- Аномалии: **52** находок по 5 правилам; они требуют ручной проверки, но не блокируют формальную готовность.
- Топ-3 паттерна Gold: `knee_dominant` (99, 22.0%), `explosive_plyometric` (85, 18.9%), `local_isolation` (77, 17.1%).
