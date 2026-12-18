# Stage 01 — Data Split Report

- Датасет: `backend\data\Dataset_features.csv`
- Всего строк: **2909**
- `RANDOM_SEED = 42`
- Gold: **450** (dev 150 + test 300), Silver: **2459**
- Баланс `has_desc`: 50/50 в Gold, 50/50 в dev и test.

## Размеры выборок

| Выборка | Строк | Доля |
|---|---:|---:|
| gold_dev | 150 | 5.2% |
| gold_test | 300 | 10.3% |
| silver_pool | 2459 | 84.5% |
| **Итого** | **2909** | **100%** |

## Распределение `has_desc`

| has_desc | Исходный | gold_dev | gold_test | silver_pool |
|---|---:|---:|---:|---:|
| False | 1550 | 75 | 150 | 1325 |
| True | 1359 | 75 | 150 | 1134 |

## Распределение `Type`

| Type | Исходный | gold_dev | gold_test | silver_pool |
|---|---:|---:|---:|---:|
| Strength | 2536 | 117 | 265 | 2154 |
| Stretching | 147 | 9 | 14 | 124 |
| Plyometrics | 97 | 7 | 9 | 81 |
| Powerlifting | 37 | 4 | 4 | 29 |
| Cardio | 35 | 4 | 4 | 27 |
| Olympic Weightlifting | 35 | 5 | 2 | 28 |
| Strongman | 22 | 4 | 2 | 16 |

## Распределение `BodyPart`

| BodyPart | Исходный | gold_dev | gold_test | silver_pool |
|---|---:|---:|---:|---:|
| Abdominals | 660 | 30 | 65 | 565 |
| Quadriceps | 645 | 33 | 74 | 538 |
| Shoulders | 338 | 18 | 32 | 288 |
| Chest | 260 | 15 | 31 | 214 |
| Biceps | 168 | 7 | 14 | 147 |
| Triceps | 151 | 9 | 18 | 124 |
| Lats | 124 | 5 | 13 | 106 |
| Hamstrings | 121 | 9 | 7 | 105 |
| Middle Back | 116 | 8 | 14 | 94 |
| Lower Back | 97 | 7 | 8 | 82 |
| Glutes | 81 | 5 | 7 | 69 |
| Calves | 47 | 1 | 5 | 41 |
| Forearms | 31 | 1 | 3 | 27 |
| Traps | 24 | 1 | 2 | 21 |
| Abductors | 21 | 0 | 4 | 17 |
| Adductors | 17 | 1 | 2 | 14 |
| Neck | 8 | 0 | 1 | 7 |

Покрытие `BodyPart`: gold_dev — 15/17, gold_test — 17/17, gold (объединение) — 17/17, silver_pool — 17/17.

## Распределение `Is_Compound`

| Is_Compound | Исходный | gold_dev | gold_test | silver_pool |
|---|---:|---:|---:|---:|
| 0 | 2123 | 103 | 223 | 1797 |
| 1 | 786 | 47 | 77 | 662 |

## Распределение `Level`

| Level | Исходный | gold_dev | gold_test | silver_pool |
|---|---:|---:|---:|---:|
| Intermediate | 2437 | 124 | 256 | 2057 |
| Beginner | 459 | 26 | 43 | 390 |
| Expert | 13 | 0 | 1 | 12 |

## Проверка инвариантов

- [x] Нет пересечений по `row_idx` между gold_dev, gold_test, silver_pool.
- [x] Сумма строк равна исходной: 2909.
- [x] Все `row_idx` 0..2908 присутствуют без пропусков.
- [x] `has_desc` 50/50: gold — 225/450, dev — 75/150, test — 150/300.
- [x] Нет пересечений по `Title` между выборками.

## Примечания

- Редкие страты (`Neck`, `Expert`, `Strongman`) обрабатываются без `train_test_split(stratify=...)`: используется ручное пропорциональное распределение с минимальной квотой 1 и перераспределением излишка.
- Для `gold_dev` и `gold_test` колонки 14 меток и `annotation_notes` оставлены пустыми строками для ручной разметки.
- Файлы сохранены в `utf-8-sig` для корректного открытия в Excel.

Сохранены также `gold_dev.xlsx` и `gold_test.xlsx`.
