# Stage 02 — Enrichment Report

- Дата: `2026-12-04 16:51:57`
- Кэш: `research/data/caches/enriched_descriptions.json`
- Бэкап перед последним слиянием: `research/data/caches/backups/enriched_descriptions_20261204_165157_908428_before_merge.json`

## Воронка обогащения `silver_pool`

| Показатель | Значение |
|---|---:|
| Строк с пустым `Desc` в `silver_pool` | 1325 |
| Найдено в `free_exercise_db` | 390 |
| Найдено через LLM (`llm_composed`) | 827 |
| Найдено через веб-поиск (`ddgs_web`) | 25 |
| **Всего найдено описаний** | **1242** |
| `not_found` (проверено, описание не найдено) | 83 |
| Осталось в `need_search` | 0 |
| Осталось необработанными | 0 |
| Выявлено `metadata_conflict` | 30 |
| Итоговый охват обогащения | 93.7% |
| Записей в кэше | 1550 |

## Последнее слияние

- Слито записей: **935**
- Пропущено защищённых (`gold_*`, `free_exercise_db`): 0
- Пропущено понижений `found=true -> false`: 0
- В очереди `need_search`: **0**

## Примеры описаний по источникам

| # | source | row_idx | Title | desc_enriched (фрагмент) |
|---:|---|---:|---|---|
| 1 | `ddgs_web` | 716 | Dave Draper Forehead Curl | The Dave Draper forehead curl is a standing barbell curl variation performed with a light load and a shoulder-width underhand grip. Rather than curling the bar to the chest, the lifter lets the elbows travel forward a... |
| 2 | `ddgs_web` | 2041 | Holman Weighted Burpee to Belly Touch to Standing T | Starting from standing with a dumbbell in each hand, the lifter performs a burpee: squat, set the dumbbells down, kick the feet back, and lower the torso until the belly touches the floor. After pressing back up, the... |
| 3 | `free_exercise_db` | 2140 | Looking At Ceiling | Kneel on the floor, holding your heels with both hands. Lift your buttocks up and forward while bringing your head back to look up at the ceiling, to give an arch in your back. |
| 4 | `free_exercise_db` | 2511 | FYR2 Double-Kettlebell Thruster | Clean two kettlebells to your shoulders. Clean the kettlebells to your shoulders by extending through the legs and hips as you pull the kettlebells towards your shoulders. Rotate your wrists as you do so. This will be... |
| 5 | `free_exercise_db` | 2657 | Sled Overhead Backward Walk | Attach dual handles to a sled connected by a rope or chain. Load the sled to a light weight. Face the sled, backing up until there is some tension in the line. Hold your hands directly above your head with your elbows... |
| 6 | `llm_composed` | 1441 | Holman Weighted Double-Arm Cross Punch | Stand in an athletic stance holding a dumbbell in each hand at chest height. Drive alternating cross punches across the body, rotating the torso and pivoting the rear foot so each punch travels diagonally. Keep the el... |
| 7 | `llm_composed` | 1567 | Holman Deadlift to Squat Thrust | Hold a dumbbell in each hand and finish a deadlift by hinging at the hips and standing tall. Set the weights down, place the hands under the shoulders and jump both feet back to a plank, jump them forward again and st... |
| 8 | `llm_composed` | 2872 | 30 Arms Machine Triceps Dip | Sit or stand in a dip machine with the handles at hip level and the feet supported on the platform. Press the handles downward by extending the elbows against the machine's resistance, keeping the torso upright and th... |
| 9 | `not_found` | 383 | McGill Pull-Up | — |
| 10 | `not_found` | 1848 | Front-To-Back Barbell Squat | — |

## Примечания

- Записи `gold_dev`, `gold_test` и `free_exercise_db` не перезаписываются.
- `not_found` означает, что упражнение было проверено, но надёжного англоязычного описания именно этого движения не нашлось.
- `metadata_conflict` — только явные противоречия названия и `Type`/`BodyPart`/`Equipment`, а не любые различия в метаданных.
