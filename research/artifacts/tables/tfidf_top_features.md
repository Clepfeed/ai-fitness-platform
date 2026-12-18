# Топ-8 положительных признаков TF-IDF + LogReg

Конфигурация: **Enriched (Text+Meta)**. Для каждого класса показаны 8 признаков с наибольшим положительным коэффициентом `OneVsRestClassifier(LogisticRegression(class_weight='balanced'))`.

_word_ — word 1–2-граммы, _char_ — char_wb 3–5-граммы, _meta_ — one-hot метаданные (Type, BodyPart, Equipment, Compound).

## `knee_dominant`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `squat` | 2.8804 |
| 2 | meta: `BodyPart_Quadriceps` | 2.7314 |
| 3 | word: `lunge` | 1.8035 |
| 4 | word: `jump` | 1.7768 |
| 5 | char: `uat` | 1.6768 |
| 6 | char: `quat` | 1.6768 |
| 7 | char: `squat` | 1.6758 |
| 8 | word: `burpee` | 1.5974 |

## `hip_dominant`

| # | Признак | Вес |
|---|---|---|
| 1 | meta: `BodyPart_Lower Back` | 2.0793 |
| 2 | word: `deadlift` | 1.8863 |
| 3 | meta: `BodyPart_Hamstrings` | 1.8760 |
| 4 | word: `the hips` | 1.7411 |
| 5 | word: `hips` | 1.6811 |
| 6 | word: `crab` | 1.6711 |
| 7 | meta: `BodyPart_Glutes` | 1.5921 |
| 8 | meta: `Equipment_Kettlebells` | 1.5845 |

## `lunge_unilateral`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `lunge` | 3.4216 |
| 2 | word: `leg` | 2.5341 |
| 3 | word: `split` | 2.0478 |
| 4 | word: `single leg` | 2.0098 |
| 5 | char: `lunge` | 1.9631 |
| 6 | char: `unge` | 1.9631 |
| 7 | char: `lun` | 1.9457 |
| 8 | char: `lung` | 1.9457 |

## `horizontal_push`

| # | Признак | Вес |
|---|---|---|
| 1 | meta: `BodyPart_Chest` | 4.4371 |
| 2 | word: `push up` | 2.9515 |
| 3 | word: `push` | 1.9899 |
| 4 | word: `chest` | 1.8762 |
| 5 | word: `punch` | 1.8237 |
| 6 | meta: `BodyPart_Triceps` | 1.6138 |
| 7 | word: `burpee` | 1.5412 |
| 8 | char: `ush-u` | 1.4821 |

## `vertical_push`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `press` | 3.5657 |
| 2 | meta: `BodyPart_Shoulders` | 2.2518 |
| 3 | char: `press` | 1.9339 |
| 4 | char: `ress` | 1.8842 |
| 5 | char: `pres` | 1.8770 |
| 6 | word: `shoulder press` | 1.8656 |
| 7 | char: ` pres` | 1.8295 |
| 8 | char: `pre` | 1.8202 |

## `horizontal_pull`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `row` | 5.6190 |
| 2 | char: ` row` | 3.0102 |
| 3 | char: `row` | 2.7799 |
| 4 | meta: `BodyPart_Middle Back` | 2.7755 |
| 5 | char: ` row ` | 2.6535 |
| 6 | word: `row type` | 2.5943 |
| 7 | char: `row ` | 2.5671 |
| 8 | char: ` ro` | 1.9222 |

## `vertical_pull`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `pull` | 3.5422 |
| 2 | meta: `BodyPart_Lats` | 2.6972 |
| 3 | word: `pull up` | 2.1415 |
| 4 | char: `pull-` | 2.0411 |
| 5 | char: `ull-` | 1.7285 |
| 6 | char: `ll-` | 1.6570 |
| 7 | char: ` pull` | 1.6419 |
| 8 | char: `pull` | 1.6277 |

## `core_flexion_ext`

| # | Признак | Вес |
|---|---|---|
| 1 | meta: `BodyPart_Abdominals` | 2.9731 |
| 2 | word: `crunch` | 2.2387 |
| 3 | word: `pike` | 1.6972 |
| 4 | meta: `BodyPart_Lower Back` | 1.6107 |
| 5 | meta: `Type_Plyometrics` | 1.3654 |
| 6 | word: `crunch type` | 1.3081 |
| 7 | word: `toward` | 1.3038 |
| 8 | word: `tuck` | 1.2739 |

## `core_anti_movement`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `plank` | 3.6275 |
| 2 | char: `lank` | 1.9231 |
| 3 | char: `plank` | 1.9231 |
| 4 | meta: `BodyPart_Abdominals` | 1.8331 |
| 5 | char: `plan` | 1.7798 |
| 6 | char: `ank` | 1.7013 |
| 7 | char: ` plan` | 1.6809 |
| 8 | char: `ank ` | 1.5579 |

## `rotation_spiral`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `twist` | 2.4090 |
| 2 | char: ` rot` | 1.8001 |
| 3 | char: ` rota` | 1.8001 |
| 4 | char: `rota` | 1.7477 |
| 5 | char: `rotat` | 1.7477 |
| 6 | char: `otat` | 1.7477 |
| 7 | char: `rot` | 1.6999 |
| 8 | char: `tat` | 1.6785 |

## `carry_locomotion`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `walk` | 2.3422 |
| 2 | meta: `Type_Cardio` | 2.1376 |
| 3 | word: `crawl` | 1.7534 |
| 4 | word: `walk type` | 1.4504 |
| 5 | word: `steps` | 1.3106 |
| 6 | word: `bear` | 1.3105 |
| 7 | word: `carry` | 1.2982 |
| 8 | meta: `Type_Strongman` | 1.2922 |

## `explosive_plyometric`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `jump` | 2.9748 |
| 2 | meta: `Type_Plyometrics` | 2.3628 |
| 3 | char: `jump` | 1.7810 |
| 4 | char: `jum` | 1.7810 |
| 5 | char: ` jump` | 1.7607 |
| 6 | char: ` jum` | 1.7607 |
| 7 | char: `ump` | 1.7270 |
| 8 | char: ` ju` | 1.6498 |

## `mobility_stretch`

| # | Признак | Вес |
|---|---|---|
| 1 | meta: `Type_Stretching` | 2.8025 |
| 2 | word: `stretch` | 2.5474 |
| 3 | word: `stretch type` | 1.3712 |
| 4 | meta: `Equipment_Body Only` | 1.3674 |
| 5 | word: `title hm` | 1.2654 |
| 6 | word: `hm` | 1.2654 |
| 7 | char: `etch ` | 1.2652 |
| 8 | meta: `BodyPart_Lower Back` | 1.2068 |

## `local_isolation`

| # | Признак | Вес |
|---|---|---|
| 1 | word: `raise` | 2.0226 |
| 2 | word: `curl` | 2.0156 |
| 3 | meta: `BodyPart_Biceps` | 2.0022 |
| 4 | meta: `BodyPart_Triceps` | 1.5949 |
| 5 | meta: `BodyPart_Neck` | 1.5594 |
| 6 | meta: `BodyPart_Calves` | 1.3081 |
| 7 | word: `raise type` | 1.2796 |
| 8 | meta: `Type_Strength` | 1.1920 |
