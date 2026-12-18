# Stage 03 — Labeling audit & statistics

- **Сгенерировано:** `2026-12-06 22:46:56`
- **Каталог данных:** `research\data\splits`
- **Выборки:** `gold_dev.csv` (150), `gold_test.csv` (300), `silver_labeled.csv` (2459); ожидается **2909** строк.
- **Критерий готовности:** все 14 меток — строго `0`/`1`, сумма ≥ 1; `row_idx` 0..2908 распределены без пропусков, дублей и пересечений.
- **Статус:** **ГОТОВО**
- **Полностью размечено:** 2909 / 2909
- **Строк с суммой меток 0:** 0
- **Обогащение пустых Desc:** найдено 1463 / 1550 (94.4%); итоговое покрытие описаниями — 97.0%.
- **Найдено аномалий:** 297

## 1. Полнота и инварианты 2909 строк

### 1.1 Сводка по выборкам

| Выборка | Строк | Ожидается | Полностью размечено | Неполных | Пропущено ячеек | Строк с 0 меток | annotation_notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gold_dev | 150 | 150 | 150 | 0 | 0 | 0 | 32 |
| gold_test | 300 | 300 | 300 | 0 | 0 | 0 | 69 |
| silver_labeled | 2459 | 2459 | 2459 | 0 | 0 | 0 | 614 |

### 1.2 Инварианты распределения

- [x] Нет дублей `row_idx` внутри выборок
- [x] Нет пересечений `row_idx` между выборками
- [x] Все `row_idx` 0..2908 присутствуют
- [x] Нет `row_idx` вне диапазона 0..2908
- [x] Размеры выборок совпадают с ожидаемыми
- [x] `silver_labeled` — подмножество `silver_pool`
- [x] В `silver_labeled` присутствуют все строки `silver_pool`

### 1.3 Неполные строки и недопустимые значения

_Все строки имеют полную разметку 14 меток._

### 1.4 Полностью размеченные строки с суммой меток 0

_Нет строк с суммой меток `0`._

## 2. Воронка обогащения `desc_enriched`

- **Кэш описаний:** `research\data\caches\enriched_descriptions.json`
- **Итоговый датасет:** `research\data\processed\all_exercises_labeled.csv` (2909 / 2909 строк)

### 2.1 Общая воронка

| Показатель | Значение |
| --- | ---: |
| Всего строк источника | 2909 |
| С оригинальным `Desc` | 1359 |
| Пустых `Desc` | 1550 |
| Проверено Gemini (`checked=true`) | 1550 |
| Найдено описаний (`found=true`) | 1463 |
| `found=false` | 87 |
| Ещё не проверено | 0 |
| Выявлено `conflict` | 64 |
| Покрытие пустых `Desc` | 1463 / 1550 (94.4%) |
| Итоговое покрытие описаниями | 2822 / 2909 (97.0%) |

### 2.2 По выборкам

| Выборка | Всего | Оригинальный Desc | Пустых Desc | Проверено | found=true | found=false | conflict | Не проверено | Покрытие описаниями |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gold_dev | 150 | 75 | 75 | 75 | 74 | 1 | 16 | 0 | 99.3% |
| gold_test | 300 | 150 | 150 | 150 | 147 | 3 | 18 | 0 | 99.0% |
| silver_labeled | 2459 | 1134 | 1325 | 1325 | 1242 | 83 | 30 | 0 | 96.6% |

_`desc_effective` = `Desc`, если он не пуст, иначе `desc_enriched`; исходные `Desc`/`has_desc` в CSV не перезаписываются._

## 3. Аудит подозрительных аномалий

Проверяются только полностью размеченные строки. Аномалии не блокируют готовность — их нужно просмотреть вручную.

### 3.1 Сводка

| Правило | Условие | gold_dev | gold_test | silver_labeled | Всего |
| --- | --- | ---: | ---: | ---: | ---: |
| `stretching_without_mobility` | `Type=Stretching`, но `mobility_stretch=0` | 1 | 2 | 15 | 18 |
| `stretching_multi_label` | `Type=Stretching`, больше одной метки, Desc не про пресс | 0 | 1 | 4 | 5 |
| `plyometrics_without_explosive` | `Type=Plyometrics`, но `explosive_plyometric=0` | 1 | 1 | 6 | 8 |
| `compound_only_isolation` | `Is_Compound=1`, но единственная метка — `local_isolation` | 4 | 9 | 83 | 96 |
| `isolation_many_patterns` | `Is_Compound=0`, но выбрано ≥3 паттернов | 16 | 18 | 116 | 150 |
| `loaded_mobility_only` | Barbell/Dumbbell и только `mobility_stretch` | 0 | 0 | 2 | 2 |
| `lunge_without_leg_driver` | `lunge_unilateral` без `knee_dominant`/`hip_dominant` | 0 | 0 | 5 | 5 |
| `isolation_keyword_wrong_pattern` | Reverse Fly/Back Fly/Tricep/Bicep/Curl/Lateral Raise/Shrug с составной тягой или жимом | 0 | 2 | 7 | 9 |
| `press_keyword_local_isolation` | Shoulder/Bench/Arnold Press с `local_isolation` | 0 | 0 | 0 | 0 |
| `pulse_good_morning_explosive` | Pulse/Good Morning с `explosive_plyometric` | 0 | 0 | 3 | 3 |
| `fly_without_horizontal_push` | Dumbbell Fly/Cable Crossover/Pec Deck без `horizontal_push` | 0 | 0 | 1 | 1 |
| `plank_tap_stir_pot_rotation` | Plank Hand Tap / Stir-The-Pot с `rotation_spiral` или без `core_anti_movement` | 0 | 0 | 0 | 0 |
| `has_desc_mismatch` | `has_desc` не совпадает с фактической пустотой `Desc` | 0 | 0 | 0 | 0 |
| `silver_source_not_gemini` | В silver_labeled `label_source` не `gemini_batch`/`opencode_deepseek`/`opencode_deepseek_critic` | 0 | 0 | 0 | 0 |

### 3.2 Детали

#### `stretching_without_mobility` — `Type=Stretching`, но `mobility_stretch=0`

**gold_dev: 1**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `2737` | Shoulder T | Stretching | Body Only | local_isolation | noise: Type=Stretching, Equipment=Body Only в датасете; по Desc это разведения в наклоне на задние дельты |


**gold_test: 2**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `220` | Toe Touchers | Stretching | Body Only | core_flexion_ext | noise: Type=Stretching, по факту скручивания на пресс |
| `221` | Lower Back Curl | Stretching | Body Only | core_flexion_ext | noise: Type=Stretching, BodyPart=Abdominals в датасете; по факту разгибание спины (back extension) |


**silver_labeled: 15**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `203` | Stomach Vacuum | Stretching | Body Only | core_anti_movement | noise: Type=Stretching, по факту статическое удержание вакуума |
| `219` | Scissor Kick | Stretching | Body Only | core_flexion_ext | noise: Type=Stretching, по факту динамические ножницы на пресс |
| `222` | Exercise ball torso rotation | Stretching | Body Only | rotation_spiral | noise: Type=Stretching, по факту ротационное упражнение на корпус |
| `253` | Half bird dog | Stretching | Body Only | core_anti_movement | noise: Type=Stretching, по факту стабилизация кора (bird dog) |
| `341` | HM Right Side Bird-Dog | Stretching | Body Only | core_anti_movement | noise: Type=Stretching, по факту bird-dog на стабилизацию кора |
| `1384` | Reverse lunge | Stretching | Body Only | knee_dominant, lunge_unilateral | noise: Type=Stretching, по факту обратный выпад |
| `1402` | Alternating lunge jump | Stretching | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | noise: Type=Stretching, по факту взрывные выпады-прыжки |
| `1591` | Superman | Stretching | Body Only | core_anti_movement | noise: Type=Stretching, по факту изометрическое удержание разгибания спины (Superman) |
| `1622` | Crossover Reverse Lunge | Stretching | Body Only | knee_dominant, lunge_unilateral, rotation_spiral | noise: Type=Stretching, по факту обратный выпад с ротацией корпуса |
| `2141` | Rear Leg Raises | Stretching | Body Only | hip_dominant | noise: Type=Stretching в датасете; по Desc это разгибание бедра (donkey kick), а не растяжка |
| `2412` | Sit Squats | Stretching | Body Only | knee_dominant | noise: Type=Stretching, по факту динамические приседания |
| `2413` | Frog Hops | Stretching | Body Only | knee_dominant, explosive_plyometric | noise: Type=Stretching, по факту прыжковые приседания вперёд |
| `2723` | Shoulder Raise | Stretching | Body Only | local_isolation | noise: Type=Stretching, по факту подъём плеч к ушам (шраг-подобное движение) |
| `2732` | Bent Over Shoulder Y | Stretching | Body Only | local_isolation | noise: Type=Stretching, по факту Y-подъём на задние дельты |
| `2741` | HM Shoulder Tap | Stretching | Body Only | core_anti_movement | noise: Type=Stretching, по факту планка с касаниями плеч (стабилизация), а не растяжка |


#### `stretching_multi_label` — `Type=Stretching`, больше одной метки, Desc не про пресс

**gold_test: 1**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `672` | Windmills | Stretching | Body Only | rotation_spiral, mobility_stretch | conf=medium; динамическая мобилизация с махами прямой ногой в ротацию |


**silver_labeled: 4**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `1384` | Reverse lunge | Stretching | Body Only | knee_dominant, lunge_unilateral | noise: Type=Stretching, по факту обратный выпад |
| `1402` | Alternating lunge jump | Stretching | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | noise: Type=Stretching, по факту взрывные выпады-прыжки |
| `1622` | Crossover Reverse Lunge | Stretching | Body Only | knee_dominant, lunge_unilateral, rotation_spiral | noise: Type=Stretching, по факту обратный выпад с ротацией корпуса |
| `2413` | Frog Hops | Stretching | Body Only | knee_dominant, explosive_plyometric | noise: Type=Stretching, по факту прыжковые приседания вперёд |


#### `plyometrics_without_explosive` — `Type=Plyometrics`, но `explosive_plyometric=0`

**gold_dev: 1**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `976` | Isometric Chest Squeezes | Plyometrics | Body Only | horizontal_push | noise: Type=Plyometrics, Is_Compound=1 в исходном датасете, по факту изометрия грудных |


**gold_test: 1**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `231` | Wall mountain climber | Plyometrics | Body Only | core_anti_movement | conf=medium; упор в стену (наклонная планка) с подъёмом коленей |


**silver_labeled: 6**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `195` | Mountain climber | Plyometrics | Body Only | core_flexion_ext, core_anti_movement | conf=medium; динамическая планка с попеременным подтягиванием колена |
| `623` | Medicine ball partner twist | Plyometrics | Medicine Ball | rotation_spiral | noise: Type=Plyometrics, по факту ротационная передача мяча без прыжка |
| `679` | Carioca quick step | Plyometrics | Body Only | carry_locomotion |  |
| `1164` | Bar Push-Up Smith Machine | Plyometrics | Other | horizontal_push | noise: Type=Plyometrics, по факту отжимание с высокими руками без прыжка |
| `2174` | Gorilla squat | Plyometrics | Body Only | knee_dominant, lunge_unilateral | conf=medium; Type=Plyometrics, но по Desc выпады и присед без прыжка |
| `2185` | Squat Isometric Hold | Plyometrics | Body Only | knee_dominant | noise: Type=Plyometrics, Desc=Hack Squat в датасете; по факту изометрическое удержание приседа |


#### `compound_only_isolation` — `Is_Compound=1`, но единственная метка — `local_isolation`

**gold_dev: 4**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `1434` | Bent-over dumbbell rear delt fly | Strength | Dumbbell | local_isolation | noise: BodyPart=Lats, Compound в датасете; по факту изоляция задних дельт |
| `2466` | Incline Front Barbell Raise - Gethin Variation | Strength | Barbell | local_isolation |  |
| `2574` | Incline Rear-Delt Fly - Gethin Variation | Strength | Dumbbell | local_isolation |  |
| `2622` | King Maker Dumbbell Shrug | Strength | Dumbbell | local_isolation |  |


**gold_test: 9**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `1135` | Machine rear delt fly | Strength | Dumbbell | local_isolation | noise: BodyPart=Chest, Equipment=Dumbbell, Compound в датасете; по факту обратные разведения в тренажёре на задние дельты |
| `1752` | Standing dumbbell upright row | Strength | Dumbbell | local_isolation | conf=medium; вертикальная протяжка гантелей к подбородку на дельты и трапеции |
| `2449` | Barbell upright row | Strength | Barbell | local_isolation |  |
| `2469` | AM Upright Row | Strength | Barbell | local_isolation |  |
| `2539` | Dumbbell external shoulder rotation | Strength | Dumbbell | local_isolation |  |
| `2547` | Reverse Flyes With External Rotation | Strength | Dumbbell | local_isolation |  |
| `2550` | Dumbbell Scaption | Strength | Dumbbell | local_isolation |  |
| `2562` | FYR Dumbbell Tempo L-Raise | Strength | Dumbbell | local_isolation |  |
| `2632` | 30 Shoulders Standing Dumbbell Upright Row | Strength | Dumbbell | local_isolation |  |


**silver_labeled: 83**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `932` | Front Raise And Pullover | Strength | Barbell | local_isolation | conf=medium; прямые руки, фронт-рейз/пуловер на грудь, без жимового паттерна |
| `935` | Wide-Grip Decline Barbell Pullover | Strength | Barbell | local_isolation | conf=medium; прямые руки, пуловер; при акценте на широчайшие возможен vertical_pull |
| `1121` | Paul Carter Dumbbell Shrug | Strength | Dumbbell | local_isolation | noise: BodyPart=Chest в датасете; по факту шраги (трапеции) — изоляция |
| `1218` | Single-arm triceps kick-back | Strength | Dumbbell | local_isolation | noise: BodyPart=Glutes, Is_Compound=1; по факту изоляция трицепса |
| `1428` | PJR pull-over- | Strength | Dumbbell | local_isolation | conf=medium; трицепс-акцентированный пуловер, ближе к изоляции трицепса |
| `1446` | FYR2 Bent-Over Reverse Fly | Strength | Dumbbell | local_isolation | noise: BodyPart=Lats и Is_Compound=1; по факту изоляция задней дельты |
| `1670` | Middle Back Shrug | Strength | Dumbbell | local_isolation | noise: Is_Compound=1 в датасете; по факту шраг/скапулярная изоляция лёжа на скамье |
| `1745` | Barbell shrug | Strength | Barbell | local_isolation |  |
| `1746` | Barbell behind-the-back shrug | Strength | Barbell | local_isolation |  |
| `1747` | Clean Shrug | Olympic Weightlifting | Barbell | local_isolation | conf: medium; олимпийский шраг — динамичный подъём плеч, по правилу Shrug → local_isolation |
| `1748` | Snatch Shrug | Olympic Weightlifting | Barbell | local_isolation | conf: medium; олимпийский шраг с широким хватом, движение — подъём плеч |
| `1751` | Standing dumbbell shrug | Strength | Dumbbell | local_isolation |  |
| `1754` | Standing Dumbbell Shrug - Gethin Variation | Strength | Dumbbell | local_isolation |  |
| `2451` | Lying rear delt fly | Strength | Barbell | local_isolation | noise: Is_Compound=1; по факту rear delt fly — изоляция |
| `2454` | Barbell front raise | Strength | Barbell | local_isolation |  |
| `2455` | Overhead bar front raise | Strength | Barbell | local_isolation |  |
| `2456` | Incline barbell shoulder protraction | Strength | Barbell | local_isolation | conf=medium; лопаточная протракция/серратус, не жим |
| `2458` | Rack Delivery | Olympic Weightlifting | Barbell | local_isolation | conf=low; технический дрилл rack delivery, не силовой паттерн |
| `2459` | Smith Incline Shoulder Raise | Strength | Barbell | local_isolation | conf=medium; shoulder raise на наклоне |
| `2463` | Seated EZ-bar shrug | Strength | Barbell | local_isolation |  |
| `2467` | Barbell Front Raise - Gethin Variation | Strength | Barbell | local_isolation |  |
| `2468` | Single-arm barbell lateral raise | Strength | Barbell | local_isolation |  |
| `2475` | 30 Shoulders Barbell Shrug | Strength | Barbell | local_isolation |  |
| `2476` | 30 Shoulders Incline Face-Up Straight-Bar Front Raise | Strength | Barbell | local_isolation |  |
| `2501` | Kettlebell upright row | Strength | Kettlebells | local_isolation | conf=medium; вертикальная протяжка к подбородку на трапы и дельты |
| `2518` | Dumbbell front raise to lateral raise | Strength | Dumbbell | local_isolation |  |
| `2523` | Single-arm lateral raise | Strength | Dumbbell | local_isolation |  |
| `2524` | Power Partials | Strength | Dumbbell | local_isolation | conf=medium; Desc обрывается на исходном положении, по названию — партиал-подъёмы гантелей в стороны |
| `2525` | Incline dumbbell reverse fly | Strength | Dumbbell | local_isolation |  |
| `2526` | Overhead dumbbell front raise | Strength | Dumbbell | local_isolation | conf=medium; амплитуда до над головой, но паттерн — изолированный front raise |
| `2529` | Single-arm incline rear delt raise | Strength | Dumbbell | local_isolation |  |
| `2530` | Alternating dumbbell front raise | Strength | Dumbbell | local_isolation |  |
| `2531` | Alternating Deltoid Raise | Strength | Dumbbell | local_isolation | conf=medium; связка front raise + lateral raise на дельты |
| `2532` | Single-dumbbell front raise | Strength | Dumbbell | local_isolation |  |
| `2535` | Dumbbell front raise | Strength | Dumbbell | local_isolation |  |
| `2537` | Incline dumbbell front raise | Strength | Dumbbell | local_isolation |  |
| `2538` | Side Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2540` | Single-arm incline lateral raise | Strength | Dumbbell | local_isolation |  |
| `2541` | Seated rear delt fly | Strength | Dumbbell | local_isolation |  |
| `2542` | Dumbbell Raise | Strength | Dumbbell | local_isolation | conf=medium; по Desc — подъёмы гантелей в стороны (lateral raise) |
| `2543` | Seated Side Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2544` | Dumbbell Lying Rear Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2545` | Head-on-bench dumbbell rear delt raise | Strength | Dumbbell | local_isolation |  |
| `2548` | Single-arm side lying rear fly | Strength | Dumbbell | local_isolation |  |
| `2549` | Single-arm dumbbell upright row | Strength | Dumbbell | local_isolation | conf=medium; тяга вверх к подбородку — акцент на дельты/трапеции, близка к изоляции |
| `2552` | Dumbbell Incline Shoulder Raise | Strength | Dumbbell | local_isolation | conf=medium; Desc описывает только исходное положение, по названию — подъём дельт |
| `2559` | Paul Carter Rear-Delt Fly | Strength | Dumbbell | local_isolation |  |
| `2564` | FYR Dumbbell front raise to lateral raise | Strength | Dumbbell | local_isolation |  |
| `2572` | Incline Front Dumbbell Raise - Gethin Variation | Strength | Dumbbell | local_isolation |  |
| `2573` | Dumbbell lateral raise | Strength | Dumbbell | local_isolation |  |
| `2575` | Incline Bench Rear Dumbbell Fly - Gethin Variation | Strength | Dumbbell | local_isolation |  |
| `2577` | Rotator cuff warm-up | Strength | Dumbbell | local_isolation |  |
| `2578` | Seated Lateral Raise - Gethin Variation | Strength | Dumbbell | local_isolation |  |
| `2580` | Incline Rear Delt Raises - Gethin Variation | Strength | Dumbbell | local_isolation |  |
| `2581` | Incline Dumbbell Y Raise | Strength | Dumbbell | local_isolation |  |
| `2582` | HM Bent-Over Rear-Delt Fly | Strength | Dumbbell | local_isolation |  |
| `2585` | 6 Way Shoulder Raise | Strength | Dumbbell | local_isolation |  |
| `2586` | Seated dumbbell lateral raise | Strength | Dumbbell | local_isolation |  |
| `2588` | AM Dumbbell Side Raise | Strength | Dumbbell | local_isolation |  |
| `2589` | AM Front Raise | Strength | Dumbbell | local_isolation |  |
| `2590` | UP Dumbbell Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2592` | AA Incline Bench Dumbbell Reverse Fly | Strength | Dumbbell | local_isolation |  |
| `2595` | Standing Dumbbell Scap Raise | Strength | Dumbbell | local_isolation |  |
| `2605` | Holman Left Front Raise with Right Hold | Strength | Dumbbell | local_isolation |  |
| `2606` | Holman Right Front Raise with Left Hold | Strength | Dumbbell | local_isolation |  |
| `2607` | Holman Alternating Front Raise to Side Raise | Strength | Dumbbell | local_isolation |  |
| `2619` | King Maker Dumbbell Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2623` | 30 Shoulders Alternating Dumbbell Front Raise | Strength | Dumbbell | local_isolation |  |
| `2624` | 30 Shoulders Bent-Over Dumbbell Reverse Fly | Strength | Dumbbell | local_isolation |  |
| `2625` | 30 Shoulders Dumbbell Front Raise | Strength | Dumbbell | local_isolation |  |
| `2626` | 30 Shoulders Dumbbell Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2627` | 30 Shoulders Dumbbell Shrug | Strength | Dumbbell | local_isolation |  |
| `2628` | 30 Shoulders Incline Face-Down Dumbbell Reverse Fly | Strength | Dumbbell | local_isolation |  |
| `2629` | 30 Shoulders Seated Dumbbell Front Raise | Strength | Dumbbell | local_isolation |  |
| `2630` | 30 Shoulders Seated Dumbbell Side Raise | Strength | Dumbbell | local_isolation |  |
| `2633` | MetaBurn 3-Way Shoulder Raise | Strength | Dumbbell | local_isolation |  |
| `2636` | RG Forward-Leaning Dumbbell Upright Row | Strength | Dumbbell | local_isolation |  |
| `2637` | RG Alternating Seated Dumbbell Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2640` | FYR2 Dumbbell Cross-Body Front Raise | Strength | Dumbbell | local_isolation |  |
| `2641` | FYR2 Dumbbell Front Raise | Strength | Dumbbell | local_isolation |  |
| `2642` | FYR2 Dumbbell Lateral Raise | Strength | Dumbbell | local_isolation |  |
| `2643` | FYR2 Lateral Raise Hold | Strength | Dumbbell | local_isolation |  |
| `2816` | Chain Handle Extension | Powerlifting | Other | local_isolation |  |


#### `isolation_many_patterns` — `Is_Compound=0`, но выбрано ≥3 паттернов

**gold_dev: 16**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `59` | Dumbbell V-sit cross jab- | Strength | Dumbbell | horizontal_push, core_anti_movement, rotation_spiral | conf=medium; удержание V-sit с кросс-ударами |
| `294` | Gorilla burpee | Strength | Body Only | knee_dominant, lunge_unilateral, horizontal_push, explosive_plyometric | noise: BodyPart=Abdominals, Isolation в датасете; по факту выпад, присед и бёрпи |
| `489` | Holman Straight Plank Pike to Renegade Row | Strength | Body Only | horizontal_pull, core_flexion_ext, core_anti_movement |  |
| `1005` | Holman Hand-Elevated Push-Up with Hand Row | Strength | Body Only | horizontal_push, horizontal_pull, core_anti_movement |  |
| `1016` | Holman Jump to Push-Up | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric |  |
| `1991` | Tire flip | Strongman | Other | hip_dominant, horizontal_push, explosive_plyometric | conf=medium; подъём из положения тяги с взрывным опрокидыванием шины |
| `2048` | Holman Weighted Burpee to 180 Jump | Strength | Other | knee_dominant, rotation_spiral, explosive_plyometric | conf=medium; в Desc нет отжимания |
| `2054` | ACFT Sprint-drag-carry | Strength | Other | core_anti_movement, carry_locomotion, explosive_plyometric |  |
| `2187` | Walking lunge with hip extension | Strength | Body Only | knee_dominant, hip_dominant, lunge_unilateral |  |
| `2221` | HM Tuck-Up Burpee | Strength | Body Only | knee_dominant, core_flexion_ext, explosive_plyometric | conf=medium; в Desc нет отжимания |
| `2275` | Holman Hands-Elevated Lunge Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2350` | Holman Left Squat Thrust | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2355` | Holman 180 Jump Hop Forward Hop Back | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2398` | FYR2 Reverse Burpee | Strength | Body Only | knee_dominant, core_flexion_ext, explosive_plyometric |  |
| `2400` | FYR2 Reverse Burpee Tuck Jump | Strength | Body Only | knee_dominant, core_flexion_ext, explosive_plyometric |  |
| `2461` | Axle Clean And Press | Strongman | Barbell | hip_dominant, vertical_push, explosive_plyometric |  |


**gold_test: 18**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `117` | Holman Boat with Weighted Cross Punch | Strength | Other | horizontal_push, core_anti_movement, rotation_spiral | conf=medium; удержание лодочки с ротационными кросс-ударами |
| `128` | Holman Plate Burpee | Strength | Other | knee_dominant, horizontal_push, explosive_plyometric | noise: BodyPart=Abdominals, Isolation в датасете; по факту бёрпи |
| `328` | Prison Push-Up | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric | noise: BodyPart=Abdominals, Isolation в датасете; по факту бёрпи с отжиманием и прыжком |
| `536` | Holman Left Hip Drop Push-Up | Strength | Body Only | horizontal_push, core_anti_movement, rotation_spiral |  |
| `1038` | FYR2 Push-Up-Breakdancer-Shoulder-Tap Complex | Strength | Body Only | horizontal_push, core_anti_movement, rotation_spiral |  |
| `1610` | HM Downward Dog To Left Leg Extension To Warrior Pose | Strength | Body Only | knee_dominant, lunge_unilateral, mobility_stretch | conf=medium; динамическая йога-связка с выходом в позу воина |
| `2045` | Holman Squat Jump to Overhead Press | Strength | Other | knee_dominant, vertical_push, explosive_plyometric |  |
| `2156` | Side Lunge Touching Heel | Strength | Body Only | knee_dominant, lunge_unilateral, rotation_spiral | conf=medium; ротация корпуса при касании пятки |
| `2272` | Holman 180 Jump | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2278` | Holman Hands-Elevated Squat Thrust to Split Jack | Strength | Body Only | knee_dominant, core_anti_movement, explosive_plyometric |  |
| `2296` | Holman Lunge Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2302` | Holman Plyometric Jump to 180 Jump | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2306` | Holman Flying Squat Thrust to Shoulder Tap | Strength | Body Only | knee_dominant, core_anti_movement, explosive_plyometric |  |
| `2326` | Holman Wide-to-Narrow Donkey Kick | Strength | Body Only | knee_dominant, core_anti_movement, explosive_plyometric |  |
| `2352` | Holman Alternating Single-Leg Hop to Squat to 180 Jump | Strength | Body Only | knee_dominant, lunge_unilateral, rotation_spiral, explosive_plyometric |  |
| `2362` | Holman Burpee with Belly Touch | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric |  |
| `2384` | MetaBurn Alternating Diagonal Sprawl | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2399` | FYR2 Reverse Burpee to Regular Burpee | Strength | Body Only | knee_dominant, core_flexion_ext, explosive_plyometric |  |


**silver_labeled: 116**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `14` | Single-arm landmine pull and press | Strength | Barbell | vertical_push, rotation_spiral, explosive_plyometric | conf=medium; взрывной ротационный pull + жим |
| `36` | FYR2 Kettlebell Get-Up Reach | Strength | Kettlebells | lunge_unilateral, vertical_push, core_anti_movement |  |
| `38` | FYR2 Squat-Clean-Alternating-Press Complex | Strength | Kettlebells | knee_dominant, hip_dominant, vertical_push, explosive_plyometric | conf=medium; комплекс: присед + clean + жим |
| `39` | Dumbbell V-Sit Cross Jab | Strength | Dumbbell | horizontal_push, core_anti_movement, rotation_spiral | conf=medium; удержание V-sit с кросс-ударами |
| `50` | Dumbbell Fix Full Man Maker | Strength | Dumbbell | knee_dominant, horizontal_push, vertical_push, horizontal_pull | conf=medium; многофазный комбо: push-up + row + squat + overhead press |
| `69` | Holman Weighted Burpee to Pike | Strength | Dumbbell | knee_dominant, horizontal_push, core_flexion_ext |  |
| `71` | Holman Weighted Burpee to Side Delt Raise | Strength | Dumbbell | knee_dominant, horizontal_push, local_isolation |  |
| `76` | MetaBurn Alternating Plank Row With Push-Up | Strength | Dumbbell | horizontal_push, horizontal_pull, core_anti_movement |  |
| `83` | FYR2 Dumbbell Man-Maker | Strength | Dumbbell | knee_dominant, horizontal_push, vertical_push, horizontal_pull | conf=medium; многофазный комбо: push-up + row + squat + overhead press |
| `119` | Holman Weighted Traveling Punch | Strength | Other | horizontal_push, rotation_spiral, carry_locomotion | conf: medium; удар с ротацией в перемещении по залу |
| `242` | Jump Lunge | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `250` | Side lunge cross-body heel-touch | Strength | Body Only | knee_dominant, lunge_unilateral, rotation_spiral | conf=medium; выпад в сторону с лёгкой ротацией при наклоне |
| `257` | Sprawl | Strength | Body Only | knee_dominant, core_anti_movement, explosive_plyometric | conf=medium; взрывной темп без прыжка/фазы полёта |
| `273` | Alternating single-leg sprawl | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `359` | HM Single-Leg Inchworm | Strength | Body Only | hip_dominant, lunge_unilateral, core_anti_movement | conf=medium; односторонний наклон + планка-ходьба на одной ноге |
| `414` | Half Turkish get-up | Strength | Body Only | lunge_unilateral, vertical_push, core_anti_movement | conf=medium; половина TGU — удержание/жим над головой + выпад |
| `457` | Holman Straight Plank Squat Thrust | Strength | Body Only | knee_dominant, core_anti_movement, explosive_plyometric |  |
| `471` | Holman Feet-Elevated Inchworm Pike to Straight Plank Push-Up | Strength | Body Only | horizontal_push, core_flexion_ext, core_anti_movement |  |
| `475` | Holman Feet-Elevated Plank Pike Pull to Push-Up | Strength | Body Only | horizontal_push, core_flexion_ext, core_anti_movement |  |
| `490` | Holman Alternating Hip Drop to Push-Up | Strength | Body Only | horizontal_push, core_flexion_ext, core_anti_movement | conf=medium; боковые наклоны/hip drop + отжимание в планке |
| `495` | Holman Burpee to Forward Lunge | Strength | Body Only | knee_dominant, lunge_unilateral, horizontal_push | noise: BodyPart=Abdominals в датасете; по факту бёрпи с отжиманием и выпадом |
| `519` | Holman Hands-Elevated Burpee | Strength | Body Only | knee_dominant, horizontal_push, core_anti_movement | noise: BodyPart=Abdominals в датасете; бёрпи с отжиманием от возвышения без прыжка |
| `529` | Holman Left Hand Right Foot Crab Reach | Strength | Body Only | hip_dominant, core_anti_movement, mobility_stretch | conf: medium; crab reach — динамическая мобилизация, ягодичный мост и антиротация |
| `530` | Holman Alternating Crab Flip to Froggy Push-Up to Kicks | Strength | Body Only | horizontal_push, core_anti_movement, explosive_plyometric | conf: low; пустое Desc, по названию crab flip → froggy push-up → kicks |
| `534` | Holman Right Hip Drop Push-Up | Strength | Body Only | horizontal_push, core_anti_movement, rotation_spiral | conf: low; пустое Desc, hip-drop push-up = отжимание с тазовой ротацией |
| `535` | Holman Right Side Diagonal Burpee | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric | conf: low; noise: BodyPart=Abdominals в датасете, по факту диагональный бёрпи |
| `549` | Holman Right Hand Left Foot Crab Reach | Strength | Body Only | hip_dominant, core_anti_movement, mobility_stretch | conf: medium; crab reach — динамическая мобилизация, ягодичный мост и антиротация |
| `551` | Holman Alternating Crab Flip to Froggy Push-Up | Strength | Body Only | horizontal_push, core_anti_movement, explosive_plyometric |  |
| `552` | Holman High-Impact Crab Kick | Strength | Body Only | hip_dominant, core_anti_movement, explosive_plyometric |  |
| `558` | Holman Crab Kick with Hop | Strength | Body Only | hip_dominant, core_anti_movement, explosive_plyometric |  |
| `559` | Holman Crab Reach to Crab Kick | Strength | Body Only | hip_dominant, core_anti_movement, mobility_stretch | conf: medium; crab reach (мобилизация) + crab kick (сила) |
| `602` | FYR2 Fire Feet with Burpee Tuck Jump Drill | Strength | Body Only | knee_dominant, core_flexion_ext, explosive_plyometric |  |
| `760` | Lunge hold dumbbell curl | Strength | Dumbbell | knee_dominant, lunge_unilateral, local_isolation | conf=medium; изометрический выпад + сгибания на бицепс |
| `762` | Alternating dumbbell snatch | Strength | Dumbbell | hip_dominant, vertical_push, explosive_plyometric |  |
| `774` | HM Alternating Reverse Lunge With Biceps Curl | Strength | Dumbbell | knee_dominant, lunge_unilateral, local_isolation | conf=medium; обратный выпад в связке со сгибаниями на бицепс |
| `784` | Holman Alternating Front Lunge Biceps Curl | Strength | Dumbbell | knee_dominant, lunge_unilateral, local_isolation | conf=medium; фронтальный выпад в связке со сгибаниями на бицепс |
| `1032` | MetaBurn Push-Up To Frogger | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric |  |
| `1251` | Groiner | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | conf=medium; выпады с прыжковой сменой ног и динамической растяжкой бёдер |
| `1272` | Holman Traveling High Knees to Squat Thrust | Strength | Body Only | knee_dominant, core_anti_movement, carry_locomotion | conf=medium; перемещение на высоких коленях + squat thrust (планка без отжимания) |
| `1392` | HM Low Lunge With External Twist | Strength | Body Only | knee_dominant, lunge_unilateral, rotation_spiral | conf=medium; выпад с ротацией корпуса |
| `1402` | Alternating lunge jump | Stretching | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | noise: Type=Stretching, по факту взрывные выпады-прыжки |
| `1460` | Holman Renegade Punch-Under | Strength | Other | horizontal_pull, core_anti_movement, rotation_spiral |  |
| `1461` | Holman Renegade Row to Split Jump | Strength | Other | knee_dominant, lunge_unilateral, horizontal_pull, explosive_plyometric |  |
| `1462` | Holman Dirty Dog to Renegade Row | Strength | Other | horizontal_pull, core_anti_movement, local_isolation | conf=medium; комбо: отведение бедра (dirty dog) и тяга в планке |
| `1463` | Holman Renegade Row to Side Punch to Forward Punch | Strength | Other | horizontal_push, horizontal_pull, core_anti_movement, rotation_spiral |  |
| `1508` | Kipping Muscle Up | Strength | Body Only | horizontal_push, vertical_pull, explosive_plyometric | conf=medium; киппинг-масл-ап с взрывным махом |
| `1622` | Crossover Reverse Lunge | Stretching | Body Only | knee_dominant, lunge_unilateral, rotation_spiral | noise: Type=Stretching, по факту обратный выпад с ротацией корпуса |
| `2027` | Boss Everline Lunge Sled Push | Strength | Other | knee_dominant, lunge_unilateral, carry_locomotion |  |
| `2035` | Holman Weighted Low Squat Punch | Strength | Other | knee_dominant, horizontal_push, rotation_spiral | conf=medium; изометрический низкий присед с ударами и лёгкой ротацией |
| `2036` | Holman Weighted Hook Punch to Squat Thrust | Strength | Other | knee_dominant, horizontal_push, rotation_spiral |  |
| `2038` | Holman Weighted Burpee to Renegade Side Punch | Strength | Other | knee_dominant, horizontal_push, core_anti_movement |  |
| `2039` | Holman Weighted Reverse Lunge to Knee-Up Overhead Press | Strength | Other | knee_dominant, lunge_unilateral, vertical_push |  |
| `2040` | Holman Lunge Jump with Overhead Press | Strength | Other | knee_dominant, lunge_unilateral, explosive_plyometric | critic: Lunge jump dominates; the added overhead press is the secondary second movement, so three dominant lunge-jump patterns are kept. |
| `2046` | Holman 180 Jump to Overhead Press | Strength | Other | knee_dominant, rotation_spiral, explosive_plyometric | critic: The 180 jump dominates; the added overhead press is the secondary second movement, so three dominant patterns are kept. |
| `2047` | Holman Weighted Burpee to Row | Strength | Other | knee_dominant, horizontal_pull, core_anti_movement |  |
| `2049` | Holman Weighted 180 Jump | Strength | Other | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2116` | Burpee | Cardio | Body Only | knee_dominant, horizontal_push, explosive_plyometric | conf=medium; Desc общий, по названию классический бёрпи с отжиманием и прыжком |
| `2164` | Football Up-Down | Cardio | Body Only | horizontal_push, carry_locomotion, explosive_plyometric | conf=medium; бёрпи-подобный up-down с отжиманием и спринтом |
| `2179` | Reverse Lunge Rotation | Strength | Body Only | knee_dominant, lunge_unilateral, rotation_spiral |  |
| `2190` | Walking lunge with twist | Strength | Body Only | knee_dominant, lunge_unilateral, rotation_spiral |  |
| `2192` | Reverse Diagonal Skaters | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | conf=medium; диагональные прыжки-бонды назад |
| `2195` | Push-up sprawl tuck jump | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric |  |
| `2197` | FYR Jumping Lunge | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2200` | FYR Sprinter Burpee | Cardio | Body Only | knee_dominant, horizontal_push, explosive_plyometric | conf=low; пустое Desc, по названию бёрпи со спринтерской динамикой |
| `2201` | Single-leg burpee | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | critic: Single-leg burpee is dominated by the single-leg squat, unilateral stance and jump; the push-up phase is secondary, so three labels are kept instead of four. |
| `2203` | Banded compass jump squat | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2206` | Bear crawl donkey kick | Strength | Body Only | hip_dominant, core_anti_movement, carry_locomotion | conf=medium; bear crawl + donkey kick (разгибание бедра) |
| `2207` | Southpaw sprawl with push-up | Strength | Body Only | horizontal_push, rotation_spiral, explosive_plyometric | conf=medium; спрол с отжиманием и ротацией |
| `2215` | HM Alternating Jump Lunge | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2228` | HM Running Lunge | Cardio | Body Only | knee_dominant, lunge_unilateral, carry_locomotion | conf=medium; беговые выпады с непрерывным перемещением вперёд |
| `2230` | HM Burpee | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric |  |
| `2232` | HM Alternating Lunge Push-Up | Strength | Body Only | knee_dominant, lunge_unilateral, horizontal_push |  |
| `2241` | HM Speed Skater | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2249` | HM Jumping Knee-Up | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2271` | Holman Squat Pull-Through Jump | Strength | Body Only | knee_dominant, hip_dominant, explosive_plyometric | conf=medium; присед + тазовый хинг + прыжок |
| `2276` | Holman Hands-Elevated Jack to Split Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2283` | Holman Burpee to Jump | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric | conf=medium; отжимание в Desc опционально, прыжок вверх присутствует |
| `2286` | Holman Narrow-Wide Squat Jump to 180 Jump | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2287` | Holman 180 Jump to Lunge | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric | critic: The 180 jump dominates; the following lunge is the secondary second movement, so three dominant patterns are kept instead of four. |
| `2290` | Holman Hands-Elevated Alternating Lunge Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2295` | Holman Skate | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2298` | Holman 90-Degree Jump | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2299` | Holman Half Jack to 180 Jump | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2301` | Holman Squat Thrust to Push-Up to Super Woman | Strength | Body Only | knee_dominant, horizontal_push, core_flexion_ext | conf=medium; супермен — разгибание спины после отжимания |
| `2304` | Holman Burpee to 180 Jump | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric | critic: Burpee squat, push-up and jump dominate; the 180 turn is secondary, so three labels are kept instead of four. |
| `2305` | Holman Traveling Low Jack to Belly Touch | Strength | Body Only | knee_dominant, carry_locomotion, explosive_plyometric | conf=low; пустой Desc, traveling low jack с перемещением |
| `2307` | Holman Squat Jump to Alternating Side Lunge Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2308` | Holman Low Squat with Low Diagonal Dumbbell Punch | Strength | Body Only | knee_dominant, horizontal_push, rotation_spiral | noise: Equipment=Body Only, в Desc гантель; удар с ротацией из приседа |
| `2309` | Holman Right Leg Hop to Right Reverse Lunge | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2310` | Holman Left Leg Hop to Left Reverse Lunge | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2312` | Holman Diagonal Squat Thrust to Renegade Forward Punch | Strength | Body Only | knee_dominant, horizontal_push, core_anti_movement |  |
| `2314` | Holman Bear Crawl to Donkey Kick | Strength | Body Only | hip_dominant, core_anti_movement, carry_locomotion |  |
| `2315` | Holman Bear Crawl to Froggy Push-Up | Strength | Body Only | horizontal_push, core_anti_movement, carry_locomotion |  |
| `2317` | Holman Burpee to Tuck Jump | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric | critic: Burpee squat, push-up and jump dominate; the tuck is just part of the jump, so core_flexion_ext is dropped and three labels are kept. |
| `2318` | Holman Burpee to Flying Squat Thrust to Tuck Jump | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric | critic: Burpee squat, push-up and jump dominate; the tuck is just part of the jump, so core_flexion_ext is dropped and three labels are kept. |
| `2320` | Holman Renegade Lunge Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | conf=low; пустой Desc, по названию прыжковые выпады |
| `2321` | Holman Squat Jump to Lunge Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2324` | Holman Donkey Run | Strength | Body Only | knee_dominant, hip_dominant, lunge_unilateral | conf=medium; односторонний hinge с глубоким сгибанием опорного колена |
| `2333` | Holman Flying Squat Thrust to Push-Up | Strength | Body Only | knee_dominant, horizontal_push, explosive_plyometric |  |
| `2343` | Holman Alternating Double Lunge Hop | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2345` | Holman Right Leg Forward Lunge Hop | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2348` | Holman Left Leg Forward Lunge Hop | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2353` | Holman Right Lunge Hop to Chest Press | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | critic: Lunge hop dominates; the added chest press is the secondary second movement, so three dominant patterns are kept instead of four. |
| `2354` | Holman Left Lunge Hop to Overhead Press | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric | critic: Lunge hop dominates; the added overhead press is the secondary second movement, so three dominant patterns are kept instead of four. |
| `2358` | Holman Double Squat Pulse to 180 Jump | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |
| `2360` | Holman Alternating Lunge Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2361` | Holman Lunge Jump to Squat Jump | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2374` | King Maker Explosive High Jump | Strength | Body Only | knee_dominant, core_flexion_ext, explosive_plyometric | conf=medium; в Desc указан tuck jump (подтягивание коленей) без деталей |
| `2380` | Muscle Beach Spin Kick | Strength | Body Only | knee_dominant, lunge_unilateral, rotation_spiral | conf=medium; spin kick с активным разворотом корпуса |
| `2387` | MetaBurn Frogger | Strength | Body Only | knee_dominant, core_anti_movement, explosive_plyometric |  |
| `2391` | MetaBurn Tuck Jump With Knee Slap | Strength | Body Only | knee_dominant, core_flexion_ext, explosive_plyometric |  |
| `2392` | MetaBurn Lateral Bounding Hop | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2397` | FYR2 Plyo Split Squat | Strength | Body Only | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2415` | Smith machine lunge sprint | Strength | Machine | knee_dominant, lunge_unilateral, explosive_plyometric |  |
| `2658` | Log Lift | Strongman | Other | hip_dominant, vertical_push, explosive_plyometric | conf=medium; Desc обрывается на взятии на грудь, жим над головой по названию |
| `2781` | FYR2 Sprawl Over Kettlebell | Strength | Kettlebells | knee_dominant, core_anti_movement, explosive_plyometric | noise: BodyPart=Triceps в датасете; по факту спрол: присед, планка и быстрый переход |


#### `loaded_mobility_only` — Barbell/Dumbbell и только `mobility_stretch`

**silver_labeled: 2**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `2594` | Dumbbell Halo | Strength | Dumbbell | mobility_stretch | conf=medium; гало — мобилизационно-стабилизационный дрилл плеч, альтернатива mobility_stretch; critic: Dumbbell halo is a dynamic shoulder mobility/stability drill circling the weight around the head, so mobility_stretch applies per guide section 13; it is not a single-joint raise/fly isolation. Is_Compound=1 is metadata noise. |
| `2645` | FYR2 Single-Dumbbell Halo | Strength | Dumbbell | mobility_stretch | conf=medium; круговое движение плечом под лёгкой нагрузкой — мобилизация, а не силовой паттерн |


#### `lunge_without_leg_driver` — `lunge_unilateral` без `knee_dominant`/`hip_dominant`

**silver_labeled: 5**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `36` | FYR2 Kettlebell Get-Up Reach | Strength | Kettlebells | lunge_unilateral, vertical_push, core_anti_movement |  |
| `414` | Half Turkish get-up | Strength | Body Only | lunge_unilateral, vertical_push, core_anti_movement | conf=medium; половина TGU — удержание/жим над головой + выпад |
| `1885` | HM Turkish Get-Up | Strength | Kettlebells | lunge_unilateral, vertical_push, core_anti_movement |  |
| `1933` | Dumbbell Fix Turkish Get-Up | Strength | Dumbbell | lunge_unilateral, vertical_push, core_anti_movement |  |
| `2495` | One-Arm Kettlebell Split Jerk | Strength | Kettlebells | lunge_unilateral, vertical_push, explosive_plyometric | conf=medium; split jerk — разножка и подсед; critic: Split jerk: the knee dip is a short auxiliary phase (same rule as push-press), so knee_dominant is removed; the split receiving stance keeps lunge_unilateral. |


#### `isolation_keyword_wrong_pattern` — Reverse Fly/Back Fly/Tricep/Bicep/Curl/Lateral Raise/Shrug с составной тягой или жимом

**gold_test: 2**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `2892` | Holman Step Triceps Dip | Strength | Body Only | horizontal_push | conf=medium; обратные отжимания на трицепс от степа |
| `2893` | Holman Chair Triceps Dip | Strength | Body Only | horizontal_push | conf=medium; обратные отжимания на трицепс от стула |


**silver_labeled: 7**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `795` | FYR2 Dumbbell Curl-Row Complex | Strength | Dumbbell | horizontal_pull, local_isolation | conf=medium; комплекс из сгибания на бицепс и тяги в наклоне |
| `2823` | 30 Arms Weighted Triceps Dip | Strength | Other | horizontal_push | conf=medium; трицепсовые отжимания на брусьях с отягощением |
| `2873` | Triceps dip | Strength | Body Only | horizontal_push | conf=medium; обратные отжимания на трицепс на брусьях |
| `2875` | Push-Ups - Close Triceps Position | Strength | Body Only | horizontal_push |  |
| `2896` | Holman Couch Triceps Dip | Strength | Body Only | horizontal_push |  |
| `2897` | FYR2 Triceps Push-Up | Strength | Body Only | horizontal_push |  |
| `2898` | 30 Arms Triceps Dip | Strength | Body Only | horizontal_push |  |


#### `pulse_good_morning_explosive` — Pulse/Good Morning с `explosive_plyometric`

**silver_labeled: 3**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `500` | Holman Squat Pulse to Plyometric Jump | Strength | Body Only | knee_dominant, explosive_plyometric | noise: BodyPart=Abdominals в датасете; по факту присед с пульсацией и прыжком |
| `1785` | FYR2 Banded Squat Hold-Pulse-Jump Complex | Strength | Bands | knee_dominant, explosive_plyometric |  |
| `2358` | Holman Double Squat Pulse to 180 Jump | Strength | Body Only | knee_dominant, rotation_spiral, explosive_plyometric |  |


#### `fly_without_horizontal_push` — Dumbbell Fly/Cable Crossover/Pec Deck без `horizontal_push`

**silver_labeled: 1**

| row_idx | Title | Type | Equipment | Метки | annotation_notes |
| --- | --- | --- | --- | --- | --- |
| `2575` | Incline Bench Rear Dumbbell Fly - Gethin Variation | Strength | Dumbbell | local_isolation |  |


## 4. Статистика для курсовой

### 4.1 Число меток на упражнение

| Показатель | gold_dev | gold_test | silver_labeled |
| --- | ---: | ---: | ---: |
| Всего строк | 150 | 300 | 2459 |
| Полностью размечено | 150 | 300 | 2459 |
| Среднее | 1.52 | 1.50 | 1.41 |
| Медиана | 1.00 | 1.00 | 1 |
| Минимум | 1 | 1 | 1 |
| Максимум | 4 | 4 | 4 |

### 4.2 Распределение числа меток

| Число меток | gold_dev | gold_test | silver_labeled |
| --- | ---: | ---: | ---: |
| 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 1 | 98 (65.3%) | 181 (60.3%) | 1653 (67.2%) |
| 2 | 28 (18.7%) | 90 (30.0%) | 605 (24.6%) |
| 3 | 22 (14.7%) | 26 (8.7%) | 193 (7.8%) |
| 4+ | 2 (1.3%) | 3 (1.0%) | 8 (0.3%) |

_`4+` — четыре и более меток; `0` показан отдельно как нарушение полноты._

### 4.3 Частота 14 классов

#### gold_dev (N=150)

| Метка | Всего | Доля выборки |
| --- | ---: | ---: |
| `knee_dominant` — Коленно-доминантное | 34 | 22.7% |
| `hip_dominant` — Тазово-доминантное | 20 | 13.3% |
| `lunge_unilateral` — Выпад / односторонняя опора | 14 | 9.3% |
| `horizontal_push` — Горизонтальный жим | 24 | 16.0% |
| `vertical_push` — Вертикальный жим | 10 | 6.7% |
| `horizontal_pull` — Горизонтальная тяга | 8 | 5.3% |
| `vertical_pull` — Вертикальная тяга | 4 | 2.7% |
| `core_flexion_ext` — Сгибание / разгибание корпуса | 17 | 11.3% |
| `core_anti_movement` — Стабилизация кора / изометрия | 16 | 10.7% |
| `rotation_spiral` — Вращение / ротация | 8 | 5.3% |
| `carry_locomotion` — Перенос груза / локомоция | 6 | 4.0% |
| `explosive_plyometric` — Взрывное / плиометрика | 31 | 20.7% |
| `mobility_stretch` — Растяжка / мобильность | 12 | 8.0% |
| `local_isolation` — Локальная изоляция | 24 | 16.0% |


#### gold_test (N=300)

| Метка | Всего | Доля выборки |
| --- | ---: | ---: |
| `knee_dominant` — Коленно-доминантное | 65 | 21.7% |
| `hip_dominant` — Тазово-доминантное | 26 | 8.7% |
| `lunge_unilateral` — Выпад / односторонняя опора | 24 | 8.0% |
| `horizontal_push` — Горизонтальный жим | 46 | 15.3% |
| `vertical_push` — Вертикальный жим | 19 | 6.3% |
| `horizontal_pull` — Горизонтальная тяга | 15 | 5.0% |
| `vertical_pull` — Вертикальная тяга | 10 | 3.3% |
| `core_flexion_ext` — Сгибание / разгибание корпуса | 31 | 10.3% |
| `core_anti_movement` — Стабилизация кора / изометрия | 51 | 17.0% |
| `rotation_spiral` — Вращение / ротация | 20 | 6.7% |
| `carry_locomotion` — Перенос груза / локомоция | 18 | 6.0% |
| `explosive_plyometric` — Взрывное / плиометрика | 54 | 18.0% |
| `mobility_stretch` — Растяжка / мобильность | 19 | 6.3% |
| `local_isolation` — Локальная изоляция | 53 | 17.7% |


#### silver_labeled (N=2459)

| Метка | Всего | Доля выборки |
| --- | ---: | ---: |
| `knee_dominant` — Коленно-доминантное | 503 | 20.5% |
| `hip_dominant` — Тазово-доминантное | 273 | 11.1% |
| `lunge_unilateral` — Выпад / односторонняя опора | 205 | 8.3% |
| `horizontal_push` — Горизонтальный жим | 306 | 12.4% |
| `vertical_push` — Вертикальный жим | 176 | 7.2% |
| `horizontal_pull` — Горизонтальная тяга | 120 | 4.9% |
| `vertical_pull` — Вертикальная тяга | 92 | 3.7% |
| `core_flexion_ext` — Сгибание / разгибание корпуса | 258 | 10.5% |
| `core_anti_movement` — Стабилизация кора / изометрия | 334 | 13.6% |
| `rotation_spiral` — Вращение / ротация | 123 | 5.0% |
| `carry_locomotion` — Перенос груза / локомоция | 82 | 3.3% |
| `explosive_plyometric` — Взрывное / плиометрика | 330 | 13.4% |
| `mobility_stretch` — Растяжка / мобильность | 174 | 7.1% |
| `local_isolation` — Локальная изоляция | 498 | 20.3% |


### 4.4 Топ-10 пар совместно встречающихся меток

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


#### silver_labeled

| # | Пара меток | Совместно | Доля строк |
| ---: | --- | ---: | ---: |
| 1 | `knee_dominant` + `lunge_unilateral` | 184 | 7.5% |
| 2 | `explosive_plyometric` + `knee_dominant` | 170 | 6.9% |
| 3 | `explosive_plyometric` + `hip_dominant` | 75 | 3.1% |
| 4 | `explosive_plyometric` + `lunge_unilateral` | 49 | 2.0% |
| 5 | `explosive_plyometric` + `vertical_push` | 45 | 1.8% |
| 6 | `explosive_plyometric` + `horizontal_push` | 39 | 1.6% |
| 7 | `horizontal_push` + `knee_dominant` | 35 | 1.4% |
| 8 | `core_anti_movement` + `core_flexion_ext` | 33 | 1.3% |
| 9 | `core_anti_movement` + `knee_dominant` | 32 | 1.3% |
| 10 | `core_flexion_ext` + `rotation_spiral` | 32 | 1.3% |


### 4.5 Заполненность `has_desc`

| Выборка | Строк | has_desc=True | has_desc=False | Доля True |
| --- | ---: | ---: | ---: | ---: |
| gold_dev | 150 | 75 | 75 | 50.0% |
| gold_test | 300 | 150 | 150 | 50.0% |
| silver_labeled | 2459 | 1134 | 1325 | 46.1% |

## 5. Артефакты и воспроизводимость

- Отчёт: `research\reports\stage_03_labeling_audit.md`
- Кэш описаний: `research\data\caches\enriched_descriptions.json`
- Итоговый датасет: `research\data\processed\all_exercises_labeled.csv`
- График: `artifacts/figures/all_splits_label_distribution.png`
- Журнал: `research\EXPERIMENT_LOG.md`
- Команда: `python research/scripts/validate_all_labels.py`
- Строгий режим: `python research/scripts/validate_all_labels.py --strict`

## 6. Краткий вывод

- Полнота: **OK** — все 2909 строк размечены, пропусков и нулевых сумм нет.
- Аномалии: **297** находок; они требуют ручной проверки, но не блокируют формальную готовность.
- Статистика: среднее число меток — gold_dev 1.52, gold_test 1.50, silver_labeled 1.41.
- Обогащение: найдено **1463** описаний для 1550 пустых `Desc` (94.4%); итоговое покрытие описаниями — **97.0%**.
