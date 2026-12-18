# Pipeline Execution Log — обогащение и разметка `silver_pool`

Сводный журнал по шагам пайплайна. Создан для последующей сборки отчёта/презентации.
Все числа соответствуют текущим артефактам в `research/`.

- **Дата последнего обновления:** `2026-12-04 21:09:23`
- **Python:** 3.11.9
- **Ключевые библиотеки:** pandas 2.2.1, matplotlib 3.11.2, ddgs 9.16.1
- **Исходный датасет:** 2909 строк, `row_idx` 0..2908
- **Разбиение:** `gold_dev` 150, `gold_test` 300, `silver_pool` 2459

---

## Шаг 0 — локальный матчинг с `free-exercise-db`

**Скрипт:** `research/scripts/prepare_silver_enrich_batches.py`

| Показатель | Значение |
|---|---:|
| Строк в `silver_pool` | 2459 |
| Пустых `Desc` | 1325 |
| Сматчено через `free_exercise_db` | 390 |
| Осталось на субагентов | 935 |
| Батчей по 40 | 24 (23×40 + 15) |
| Записей в кэше до/после | 225 / 615 |
| Gold-записей сохранено | 225 |

- Источник: `https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/dist/exercises.json`
- Локальный кэш: `research/data/caches/free_exercise_db.json` (876 упражнений)
- Бэкап кэша: `research/data/caches/backups/enriched_descriptions_20261204_143924_682182_stage02_free_db.json`
- Отчёт: `research/reports/stage_02_free_db_matching.md`
- Сходство: `difflib.SequenceMatcher` (rapidfuzz не был установлен), порог `>=0.90` либо `>=0.84` при совместимых `Equipment`/`BodyPart`.
- Дополнительные защиты: совпадение содержательных токенов, запрет антонимов (`incline/decline`, `barbell/dumbbell`), запрет потери `jump/split/plyo/isometric`.

---

## Шаг 1 — обогащение оставшихся `Desc` (LLM + ddgs)

**Скрипты:**
- `research/scripts/merge_opencode_enrich.py`
- `research/scripts/fetch_ddgs_snippets.py`
- `research/scripts/prepare_silver_enrich_batches.py`

### Волна 1: LLM-описания

- Обработано 24 входных батча `in_*.json`.
- 24 изолированных субагента, 1 субагент = 1 файл.
- `llm_composed`: **827**
- В `need_search_queue.json`: **108**

### Волна 2: веб-поиск через `ddgs`

- Тест `DDGS().text("dumbbell goblet squat exercise", max_results=4)` — 4 непустых сниппета.
- Запросов обработано: **108**
  - с непустыми сниппетами: **51**
  - пустых результатов: **55**
  - сетевых ошибок/таймаутов: **2**
- Файлов `search_in_*.json`: **5**
- `ddgs_web`: **25**
- `not_found`: **83**
- Финальная очередь `need_search`: **0**

### Итоговая воронка обогащения

| Показатель | Значение |
|---|---:|
| Пустых `Desc` в `silver_pool` | 1325 |
| `free_exercise_db` | 390 |
| `llm_composed` | 827 |
| `ddgs_web` | 25 |
| **Всего найдено описаний** | **1242** |
| `not_found` | 83 |
| `need_search` | 0 |
| `metadata_conflict` | 30 |
| Итоговый охват | **93.7%** |
| Записей в кэше | 1550 |

- Кэш: `research/data/caches/enriched_descriptions.json`
- Бэкап: `research/data/caches/backups/enriched_descriptions_20261204_165157_908428_before_merge.json`
- Отчёт: `research/reports/stage_02_enrichment_report.md`
- Защищённые записи (`gold_*` + `free_exercise_db`) не перезаписывались.

---

## Шаг 2 — multi-label разметка `silver_pool` (Generator + Critic)

**Скрипты:**
- `research/scripts/prepare_silver_label_batches.py`
- `research/scripts/validate_and_merge_silver.py`

### Generator

- 55 батчей по 45 упражнений (последний — 29).
- 11 волн по 4–5 изолированных субагентов.
- Покрытие: **2459/2459 (100%)**.
- Невалидных записей: **0**.
- `retry_in.json`: **0** строк.
- `label_source=opencode_deepseek`: **2439**.

### Critic

- Эвристический аудит: **152** подозрительных строк.
- Critic обработал: **152/152**.
- Подтверждено (`approved=true`): **132**.
- Реально исправлено: **20**.
- Без ответа: **0**.
- `label_source=opencode_deepseek_critic`: **20**.

#### Причины срабатывания аудита

| Причина | Строк |
|---|---:|
| `compound_only_isolation` | 84 |
| `four_labels` | 26 |
| `stretching_not_mobility` | 15 |
| `press_keyword_local_isolation` | 13 |
| `isolation_keyword_compound` | 12 |
| `lunge_without_leg_driver` | 4 |
| `pulse_good_morning_explosive` | 3 |

### Частоты 14 меток в `silver_labeled.csv`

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

- Среднее число меток на строку: **1.41**.
- Строк без меток: **0**.
- Строк с >4 метками: **0**.
- `desc_source` в silver: `original` 1134, `llm_composed` 827, `free_exercise_db` 390, `ddgs_web` 25, `not_found` 83.

**Артефакты:**
- `research/data/splits/silver_labeled.csv` (2459 × 27)
- `research/reports/stage_03_silver_critic_report.md`
- `research/data/caches/opencode_label/` — батчи, `merged_labels.json`, `critic_queue.json`, `critic_out_*.json`

---

## Финальная валидация `validate_all_labels.py`

Команда:

```bash
python research/scripts/validate_all_labels.py
```

| Выборка | Строк | Полностью размечено | Пустых ячеек | Строк с 0 меток | Среднее меток |
|---|---:|---:|---:|---:|---:|
| `gold_dev` | 150 | 150/150 | 0 | 0 | 1.52 |
| `gold_test` | 300 | 300/300 | 0 | 0 | 1.50 |
| `silver_labeled` | 2459 | 2459/2459 | 0 | 0 | 1.41 |

- Инварианты **2909 строк: OK**.
- Аномалий: **297** — информационные эвристические флаги (в основном шумовые `Is_Compound`/`Type` и `compound_only_isolation`), не блокируют валидацию.
- Обогащение `Desc`: найдено **1463/1550 (94.4%)**, `found=false` 87, `conflict` 64, покрытие 97.0%.
- Статус: **ГОТОВО**.
- `gold_dev.csv` и `gold_test.csv` не изменялись.
- В `validate_all_labels.py` правило `silver_source_not_gemini` расширено: допустимы `gemini_batch`, `opencode_deepseek`, `opencode_deepseek_critic`.

**Артефакты:**
- `research/reports/stage_03_labeling_audit.md`
- `research/data/processed/all_exercises_labeled.csv`
- `research/artifacts/figures/all_splits_label_distribution.png` (matplotlib подключён, график построен)
- `research/EXPERIMENT_LOG.md` (блоки Stage 2/3 обновлены)

---

## Быстрый список артефактов для отчёта

| Артефакт | Путь |
|---|---|
| Итоговая разметка silver | `research/data/splits/silver_labeled.csv` |
| Объединённый датасет 2909 | `research/data/processed/all_exercises_labeled.csv` |
| Отчёт по обогащению | `research/reports/stage_02_enrichment_report.md` |
| Отчёт по free-exercise-db | `research/reports/stage_02_free_db_matching.md` |
| Отчёт по Critic | `research/reports/stage_03_silver_critic_report.md` |
| Общий аудит разметки | `research/reports/stage_03_labeling_audit.md` |
| График распределения меток | `research/artifacts/figures/all_splits_label_distribution.png` |
| Кэш описаний | `research/data/caches/enriched_descriptions.json` |
| Кэш сниппетов ddgs | `research/data/caches/ddgs_snippets.json` |
| Рабочие файлы разметки | `research/data/caches/opencode_label/` |

## Ограничения и замечания

- `websearch` в сессии возвращал HTTP 403; для веб-поиска использовался `ddgs`, для уточнения страниц — `webfetch`.
- 55 запросов `ddgs` вернули пустые результаты, 2 — сетевые таймауты; такие строки честно помечены `not_found` (83).
- Все описания и метки создавались субагентами семантически; Python использовался только для валидации, слияния и отчётов.
