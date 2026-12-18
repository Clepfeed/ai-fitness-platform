# Stage 02 — Free Exercise DB Matching

- Дата запуска: `2026-12-04 14:40:18`
- Источник: `https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/dist/exercises.json`
- Записей в free-exercise-db: **876**
- Бэкенд сравнения строк: `difflib.SequenceMatcher`
- Публичный кэш: `research/data/caches/enriched_descriptions.json`
- Бэкап кэша: `research/data/caches/backups/enriched_descriptions_20261204_143924_682182_stage02_free_db.json`

## Итоги

| Показатель | Значение |
|---|---:|
| Строк в `silver_pool` | 2459 |
| Пустых `Desc` в `silver_pool` | 1325 |
| Уже отмечено `checked=true` в кэше | 0 |
| Кандидатов на локальный матчинг | 1325 |
| **Закрыто через free-exercise-db (всего)** | **390** |
| Из них сматчено в этом запуске | 390 |
| Осталось на субагентов | 935 |
| Батчей по 40 упражнений | 24 |
| Записей в кэше до / после | 225 / 615 |
| Gold-записей сохранено без изменений | 225 |

## Методика

1. `Title` нормализуется: lower-case, удаление пунктуации, снятие программных префиксов (`FYR2`, `Holman`, `HM`, `30 Arms`, `30 Chest`, `30 Legs`, `30 Shoulders`, `MetaBurn`, `Taylor`, `UNS`, `TBS`, `Dumbbell Fix`, `Muscle Beach`, `CM` и наблюдаемых вариантов `FYR`, `UN`, `UP`, `KV`, `30 Back` и т.п.).
2. Сходство считается по нормализованной строке через `difflib.SequenceMatcher`.
3. Матч принимается при `score >= 0.90`; либо при `score >= 0.84`, если совместимы `Equipment` и `BodyPart` (с учётом primary/secondary мышц free-exercise-db).
4. Дополнительные защиты от ложных совпадений: названия должны состоять из общих содержательных токенов (в одну или другую сторону), не содержать антонимичных модификаторов (`incline`/`decline`, `front`/`rear`, `barbell`/`dumbbell`, `seated`/`standing` и т.п.) и не терять паттерн-образующие слова (`jump`, `split`, `plyo`, `isometric` и т.п.).
5. `instructions` склеиваются в 2–4 предложения (до ~500 символов); служебные фразы вида `Repeat for ...` отбрасываются, если остаётся достаточно информативных предложений.

## Примеры сматченных пар

| # | row_idx | Title | free_exercise_db.name | score | Equipment | BodyPart |
|---:|---:|---|---|---:|---|---|
| 1 | 203 | Stomach Vacuum | Stomach Vacuum | 1.000 | Body Only | Abdominals |
| 2 | 808 | Reverse Plate Curls | Reverse Plate Curls | 1.000 | Other | Biceps |
| 3 | 844 | Machine Bicep Curl | Machine Bicep Curl | 1.000 | Machine | Biceps |
| 4 | 900 | 30 Legs Seated Calf Raise | Seated Calf Raise | 1.000 | Machine | Calves |
| 5 | 1154 | Drop Push | Drop Push | 1.000 | Other | Chest |
| 6 | 1199 | Seated Two-Arm Palms-Up Low-Pulley Wrist Curl | Seated Two-Arm Palms-Up Low-Pulley Wrist Curl | 1.000 | Cable | Forearms |
| 7 | 1237 | One Knee To Chest | One Knee To Chest | 1.000 | Body Only | Glutes |
| 8 | 2430 | UP Band Pull-Apart | Band Pull Apart | 1.000 | Bands | Shoulders |
| 9 | 2793 | Tate Press | Tate Press | 1.000 | Dumbbell | Triceps |
| 10 | 2810 | FYR2 Single-Dumbbell Triceps Extension | Standing One-Arm Dumbbell Triceps Extension | 0.842 | Dumbbell | Triceps |

В этом запуске: точных совпадений (`score >= 0.999`) — **349**, нечётких (`0.84 <= score < 0.999`) — **41**.

## Примеры отклонённых кандидатов

Показывают, как сработали защиты от ложных совпадений.

| row_idx | Title | Кандидат | score | Причина |
|---:|---|---|---:|---|
| 1720 | 30 Back Straight-Arm Rope Pull-Down | Straight-Arm Pulldown | 0.875 | несовместимый BodyPart |
| 2479 | 30 Shoulders Standing Barbell Press | Standing Dumbbell Press | 0.889 | разный набор токенов, конфликт модификаторов, несовместимый Equipment |
| 364 | HM Slow Mountain Climber | Mountain Climbers | 0.842 | несовместимый Equipment, несовместимый BodyPart |
| 1220 | FYR2 Dumbbell Hip Thrust | Barbell Hip Thrust | 0.865 | разный набор токенов, конфликт модификаторов, несовместимый Equipment |
| 947 | 30 Chest Barbell Bench Press | Dumbbell Bench Press | 0.872 | разный набор токенов, конфликт модификаторов, несовместимый Equipment |

## Батчи для субагентов

Каталог: `research/data/caches/opencode_enrich/`

| Файл | Упражнений |
|---|---:|
| `in_001.json` | 40 |
| `in_002.json` | 40 |
| `in_003.json` | 40 |
| `in_004.json` | 40 |
| `in_005.json` | 40 |
| `in_006.json` | 40 |
| `in_007.json` | 40 |
| `in_008.json` | 40 |
| `in_009.json` | 40 |
| `in_010.json` | 40 |
| `in_011.json` | 40 |
| `in_012.json` | 40 |
| `in_013.json` | 40 |
| `in_014.json` | 40 |
| `in_015.json` | 40 |
| `in_016.json` | 40 |
| `in_017.json` | 40 |
| `in_018.json` | 40 |
| `in_019.json` | 40 |
| `in_020.json` | 40 |
| `in_021.json` | 40 |
| `in_022.json` | 40 |
| `in_023.json` | 40 |
| `in_024.json` | 15 |

Итого: **935** строк в **24** батчах.

## Примечания

- Записи `gold_dev` / `gold_test` в `enriched_descriptions.json` не перезаписывались: скрипт добавляет только новые ключи `silver_pool`.
- Совпавшие строки получают `found=true`, `checked=true`, `conflict=""`, `split="silver_pool"`, `source="free_exercise_db"`.
- Несматченные строки остаются в батчах; их обрабатывают субагенты на следующих шагах.
