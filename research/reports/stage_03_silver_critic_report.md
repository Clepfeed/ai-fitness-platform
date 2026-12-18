# Stage 03 — Silver Critic Report

- Дата: `2026-12-04 20:08:24`
- Размечено строк: **2459 / 2459**
- Файл: `research/data/splits/silver_labeled.csv`

## Воронка разметки

| Показатель | Значение |
|---|---:|
| Строк в `silver_pool` | 2459 |
| Прошло первичную разметку | 2459 |
| Аудит нашёл подозрительных строк | 152 |
| Критик обработал строк | 152 |
| Критик подтвердил (`approved=true`) | 132 |
| Критик реально исправил | 20 |
| Критик не прислал ответ | 0 |

## Причины срабатывания аудита

| Причина | Строк |
|---|---:|
| `compound_only_isolation` | 84 |
| `four_labels` | 26 |
| `stretching_not_mobility` | 15 |
| `press_keyword_local_isolation` | 13 |
| `isolation_keyword_compound` | 12 |
| `lunge_without_leg_driver` | 4 |
| `pulse_good_morning_explosive` | 3 |

## Частоты 14 меток

| Метка | Положительных | Доля от 2459 |
|---|---:|---:|
| `knee_dominant` | 503 | 20.5% |
| `hip_dominant` | 273 | 11.1% |
| `lunge_unilateral` | 205 | 8.3% |
| `horizontal_push` | 306 | 12.4% |
| `vertical_push` | 176 | 7.2% |
| `horizontal_pull` | 120 | 4.9% |
| `vertical_pull` | 92 | 3.7% |
| `core_flexion_ext` | 258 | 10.5% |
| `core_anti_movement` | 334 | 13.6% |
| `rotation_spiral` | 123 | 5.0% |
| `carry_locomotion` | 82 | 3.3% |
| `explosive_plyometric` | 330 | 13.4% |
| `mobility_stretch` | 174 | 7.1% |
| `local_isolation` | 498 | 20.3% |

## Источник разметки

| `label_source` | Строк |
|---|---:|
| `opencode_deepseek` | 2439 |
| `opencode_deepseek_critic` | 20 |

## Примечания

- `opencode_deepseek` — первичная разметка Generator.
- `opencode_deepseek_critic` — строка исправлена Critic после аудита.
- `annotation_notes` содержит `noise:`/`conf:` пометки Generator и `critic:` пояснения.
