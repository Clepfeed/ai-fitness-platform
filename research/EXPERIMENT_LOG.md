# EXPERIMENT LOG — исследовательская часть курсовой

Бортовой журнал экспериментов. Заполняется по мере прохождения этапов.
Все запуски выполняются с `RANDOM_SEED = 42`.

Сводный журнал выполнения шагов (обогащение + разметка + валидация): `PIPELINE_LOG.md`.

---

## Блок 0. Среда и исходные данные

### Среда

| Параметр | Значение |
|---|---|
| Python | 3.11.9 |
| ОС | Windows-10-10.0.19045-SP0 |
| CPU | Intel(R) Core(TM) i7-9700 CPU @ 3.00GHz / 8 логических ядер |
| RAM | 31.9 ГБ |
| GPU | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB |
| RANDOM_SEED | 42 |
| pandas / numpy | 2.2.1 / 1.26.4 |
| scikit-learn | 1.5.2 |
| LightGBM | 4.7.0 |
| sentence-transformers / torch | 6.3.0 / 2.15.0 |
| transformers | 5.26.0 |
| onnx / onnxruntime | 1.16.2 / 1.31.1 |

**Live-аудит 07.12.2026:** Windows 10 build 19045; Intel Core i7-9700 (8 физических / 8 логических ядер); 31.9 ГиБ RAM; NVIDIA GTX 1660 SUPER, 6144 MiB, driver 560.94; локальный PyTorch 2.15.0 — CPU-only (`torch.cuda.is_available() == False`). Backend venv: Python 3.11, FastAPI 0.165.0, SQLAlchemy 2.1.9, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1; PostgreSQL 17.10. Research/system Python: pandas 2.2.1, numpy 1.26.4, scikit-learn 1.5.2, LightGBM 4.7.0, torch 2.15.0, transformers 5.26.0, onnxruntime 1.31.1.

### Исходный датасет

| Показатель | Значение |
|---|---|
| Файл | `backend/data/Dataset_features.csv` |
| Строк | 2909 |
| Столбцов | 41 |
| `Desc` заполнен (`has_desc=True`) | 1359 (46.7%) |
| `Desc` пуст (`has_desc=False`) | 1550 (53.3%) |
| Уникальных `Title` | 2909 |
| Идентификатор | `row_idx` (0..2908) |

Распределение `Type`:

| Type | Кол-во |
|---|---|
| Strength | 2536 |
| Stretching | 147 |
| Plyometrics | 97 |
| Powerlifting | 37 |
| Cardio | 35 |
| Olympic Weightlifting | 35 |
| Strongman | 22 |

Распределение `BodyPart`:

| BodyPart | Кол-во |
|---|---|
| Abdominals | 660 |
| Quadriceps | 645 |
| Shoulders | 338 |
| Chest | 260 |
| Biceps | 168 |
| Triceps | 151 |
| Lats | 124 |
| Hamstrings | 121 |
| Middle Back | 116 |
| Lower Back | 97 |
| Glutes | 81 |
| Calves | 47 |
| Forearms | 31 |
| Traps | 24 |
| Abductors | 21 |
| Adductors | 17 |
| Neck | 8 |

`Is_Compound`: 0 — 2123, 1 — 786. `Level`: Beginner — 459, Intermediate — 2437, Expert — 13.

---

## Блок 1. Этап 1 — разбиение датасета

Цель: Gold Dev (150), Gold Test (300), Silver Pool (~2459), баланс `has_desc` 50/50,
стратификация по `Type`, покрытие `BodyPart` и `Is_Compound`.

<!-- STAGE1:START -->
### Фактическое разбиение

| Выборка | Строк | has_desc=True | has_desc=False |
|---|---:|---:|---:|
| gold_dev | 150 | 75 | 75 |
| gold_test | 300 | 150 | 150 |
| silver_pool | 2459 | 1134 | 1325 |
| **Итого** | **2909** | **1359** | **1550** |

Покрытие `BodyPart`: gold_dev — 15/17, gold_test — 17/17, gold — 17/17, silver_pool — 17/17.

Распределение `Type` по выборкам:

| Type | Исходный | gold_dev | gold_test | silver_pool |
|---|---:|---:|---:|---:|
| Strength | 2536 | 117 | 265 | 2154 |
| Stretching | 147 | 9 | 14 | 124 |
| Plyometrics | 97 | 7 | 9 | 81 |
| Powerlifting | 37 | 4 | 4 | 29 |
| Cardio | 35 | 4 | 4 | 27 |
| Olympic Weightlifting | 35 | 5 | 2 | 28 |
| Strongman | 22 | 4 | 2 | 16 |

Распределение `BodyPart` по выборкам:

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

Распределение `Is_Compound` по выборкам:

| Is_Compound | Исходный | gold_dev | gold_test | silver_pool |
|---|---:|---:|---:|---:|
| 0 | 2123 | 103 | 223 | 1797 |
| 1 | 786 | 47 | 77 | 662 |

Инварианты (пересечения, сумма, пропуски `row_idx`) проверены: OK.
<!-- STAGE1:END -->

---

<!-- STAGE1_LABELING:START -->

### Текущий прогресс разметки (авто)

| Выборка | Размечено | Всего | Готовность | Ср. меток | 0 меток |
| --- | ---: | ---: | ---: | ---: | ---: |
| gold_dev | 150 | 150 | 100.0% | 1.52 | 0 |
| gold_test | 300 | 300 | 100.0% | 1.50 | 0 |
| silver_labeled | 2459 | 2459 | 100.0% | 1.41 | 0 |

- Всего размечено: **2909 / 2909** (100.0%).
- Статус: **ГОТОВО**.
- Подробный аудит: [`reports/stage_03_labeling_audit.md`](reports/stage_03_labeling_audit.md).

<!-- STAGE1_LABELING:END -->

---

## Блок 2. Этап 2 — обогащение пустых `Desc`

| Показатель | Значение |
|---|---:|
| Строк с пустым `Desc` в `silver_pool` | 1325 |
| Найдено в open-source БД (`free_exercise_db`) | 390 |
| Найдено через LLM (`llm_composed`) | 827 |
| Найдено через веб-поиск (`ddgs_web`) | 25 |
| **Всего найдено описаний** | **1242** |
| `not_found` | 83 |
| Осталось в `need_search` | 0 |
| Выявлено `metadata_conflict` | 30 |
| Итоговый охват обогащения, % | 96.6% |

---

<!-- STAGE2_ENRICH:START -->

### Обогащение пустых Desc (авто)

| Выборка | Всего | Оригинальный Desc | Пустых Desc | Проверено | found=true | found=false | conflict | Не проверено | Покрытие описаниями |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gold_dev | 150 | 75 | 75 | 75 | 74 | 1 | 16 | 0 | 99.3% |
| gold_test | 300 | 150 | 150 | 150 | 147 | 3 | 18 | 0 | 99.0% |
| silver_labeled | 2459 | 1134 | 1325 | 1325 | 1242 | 83 | 30 | 0 | 96.6% |

- Всего пустых `Desc`: **1550**; найдено Gemini: **1463**; `found=false`: **87**; `conflict`: **64**; проверено: **1550**; не проверено: **0**.
- Покрытие пустых: **94.4%**; итоговое покрытие описаниями: **97.0%**.
- Open-source БД `free-exercise-db` использовалась: локальный матчинг закрыл **390** пустых `Desc` в `silver_pool` (876 записей в источнике, порог `difflib >= 0.90`, либо `>= 0.84` при совместимых `Equipment`/`BodyPart`). Остальные описания — `llm_composed` 827 и `ddgs_web` 25; `not_found` 83.
- Четыре разных процента воронки — это разные знаменатели:
  - **93.7%** = 1242 / 1325 — покрытие пустых `Desc` только внутри `silver_pool` (390 free-db + 827 LLM + 25 ddgs);
  - **96.6%** = (1134 исходных + 1242 найденных) / 2459 — итоговое покрытие описаниями `silver_pool`;
  - **94.4%** = 1463 / 1550 — покрытие пустых `Desc` по всем 2909 строкам (gold + silver);
  - **97.0%** = 2822 / 2909 — итоговое покрытие описаниями всего датасета.
- Кэш описаний прочитан успешно.
- Кэш: `research\data\caches\enriched_descriptions.json`
- Итоговый датасет: `research\data\processed\all_exercises_labeled.csv`
- Аудит: [`reports/stage_03_labeling_audit.md`](reports/stage_03_labeling_audit.md).

<!-- STAGE2_ENRICH:END -->

---

## Блок 3. Этап 3 — Teacher-LLM разметка

| Показатель | Значение |
|---|---|
| Качество Teacher на `gold_dev` (Macro-F1) | не измерялось напрямую: Teacher — pseudo-label, его качество оценивается по downstream-моделям (см. Блок 4) |
| Объём `silver_train` | 2459 |
| Провенанс Gold | 77 `gold_dev` — ручная разметка + экспертный аудит; 73 `gold_dev` и 300 `gold_test` — пакетная Gemini-разметка по гайду + аудит |
| Провенанс Silver | 2459 — `opencode` DeepSeek Generator–Critic |
| Ручных правок после аудита | **10** задокументированных правок в 77 ручных строках `gold_dev` (13.0%); **20** исправлений Critic в `silver_pool` (0.81% от 2459; 13.2% от 152 проверенных) |
| Доля исправленных меток, % | `gold_dev` (ручная часть): 10 / 77 = **13.0%**; `silver_pool` (Critic): 20 / 2459 = **0.81%** |
| Аудит Gold | 52 эвристических флага на 450 строках; 101 строка с `annotation_notes` (32 `gold_dev`, 69 `gold_test`) |
| Аудит Silver | 152 подозрительных строки → Critic обработал 152/152, подтвердил 132, исправил 20, без ответа 0 |

---

<!-- STAGE3_LABELING:START -->

### Фактический объём и статистика разметки (авто)

| Выборка | Строк | Полностью размечено | Доля от 2909 | Ср. меток | has_desc=True | Заметок |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gold_dev | 150 | 150 | 5.2% | 1.52 | 50.0% | 32 |
| gold_test | 300 | 300 | 10.3% | 1.50 | 50.0% | 69 |
| silver_labeled | 2459 | 2459 | 84.5% | 1.41 | 46.1% | 614 |

- `silver_train` / `silver_labeled`: **2459** строк.
- Топ-5 меток silver_labeled: `knee_dominant` (503), `local_isolation` (498), `core_anti_movement` (334), `explosive_plyometric` (330), `horizontal_push` (306).
- Статус разметки: **ГОТОВО**.
- Отчёт: [`reports/stage_03_labeling_audit.md`](reports/stage_03_labeling_audit.md).
- График: [`artifacts/figures/all_splits_label_distribution.png`](artifacts/figures/all_splits_label_distribution.png).

<!-- STAGE3_LABELING:END -->

---

## Блок 4. Этап 4 — модели и абляции

<!-- STAGE4:START -->
### Протокол

- `train` = `silver_labeled` (2459 строк), `dev` = `gold_dev` (150), `test` = `gold_test` (300).
- Пороги `t_k` подобраны только на `gold_dev` (сетка 0.15…0.85, шаг 0.02) по F1 каждого класса.
- `gold_test` не использовался для обучения/подбора порогов/гиперпараметров/early stopping.
- Правило «минимум одна метка»: при пустом векторе берётся `argmax`.
- Лучшая модель уровня выбиралась по dev Macro-F1; LLM — слепой прогон без меток.

### Сводная таблица всех прогонов (gold_test)

| Уровень | Модель | dev Macro-F1 | test Macro-F1 | Micro-F1 | Weighted-F1 | Example-F1 | Jaccard | Subset Acc | Hamming | mAP | LRAP | Latency batch, мс | Latency single, мс | Артефакт, МБ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TF-IDF + LogReg \| Enriched (Text-only) | 0.9232 | 0.8727 | 0.8746 | 0.8755 | 0.8811 | 0.8421 | 0.7100 | 0.0274 | 0.9461 | 0.9478 | 0.6378 | 4.4620 | 2.2378 |
| 1 | TF-IDF + LogReg \| Raw (Text-only) | 0.9109 | 0.8429 | 0.8584 | 0.8552 | 0.8610 | 0.8318 | 0.7367 | 0.0298 | 0.9056 | 0.9310 | 0.2925 | 4.2057 | 2.0093 |
| 1 | TF-IDF + LightGBM \| Enriched (Text+Meta) | 0.9041 | 0.8585 | 0.8637 | 0.8605 | 0.8656 | 0.8281 | 0.7067 | 0.0283 | 0.9338 | 0.9391 | 0.8272 | 23.2655 | 7.3662 |
| 1 | TF-IDF + LogReg \| Raw (Text+Meta) | 0.8776 | 0.8196 | 0.8322 | 0.8275 | 0.8517 | 0.8103 | 0.6867 | 0.0357 | 0.9211 | 0.9389 | 0.3900 | 6.5624 | 2.0071 |
| 1 | TF-IDF + LogReg \| Enriched (Text+Meta) | 0.8683 | 0.8206 | 0.8268 | 0.8225 | 0.8312 | 0.7867 | 0.6433 | 0.0369 | 0.9260 | 0.9259 | 0.7090 | 6.7768 | 2.2396 |
| 1 | TF-IDF + ClassifierChain \| Enriched (Text+Meta) | 0.8657 | 0.8025 | 0.8156 | 0.8126 | 0.8192 | 0.7768 | 0.6400 | 0.0393 | 0.9209 | 0.9136 | 1.0913 | 17.3752 | 2.2399 |
| 2A | Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 0.9061 | 0.8429 | 0.8591 | 0.8554 | 0.8783 | 0.8397 | 0.7200 | 0.0293 | 0.9295 | 0.9419 | 27.7557 | 38.6946 | 1.4310 |
| 2A | Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text+Meta) | 0.8965 | 0.8033 | 0.8133 | 0.8125 | 0.8258 | 0.7744 | 0.6033 | 0.0402 | 0.8942 | 0.9291 | 27.9762 | 41.6992 | 0.0410 |
| 2A | Frozen bge-small-en-v1.5 + MLP \| Enriched (Text-only) | 0.8913 | 0.8282 | 0.8393 | 0.8342 | 0.8574 | 0.8151 | 0.6867 | 0.0331 | 0.9215 | 0.9335 | 22.6742 | 33.0536 | 1.4287 |
| 2A | Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text-only) | 0.8632 | 0.7997 | 0.8082 | 0.8053 | 0.8205 | 0.7617 | 0.5600 | 0.0424 | 0.8730 | 0.9181 | 23.6961 | 34.4031 | 0.0410 |
| 2B | BERT-small \| Enriched (Text-only) | 0.6917 | 0.6230 | 0.6471 | 0.6370 | 0.6505 | 0.5764 | 0.3533 | 0.0774 | 0.7024 | 0.7917 | 15.1564 | 31.5872 | 109.7758 |
| 2B | BERT-small \| Enriched (Text+Meta) → ONNX | 0.6843 | 0.6501 | 0.6589 | 0.6603 | 0.6679 | 0.5901 | 0.3633 | 0.0764 | 0.7207 | 0.8041 | 17.9745 | 48.0110 | 115.1740 |
| 2B-colab | Colab T4: DistilBERT \| Enriched (Text-only) | 0.8557 | 0.8117 | 0.8120 | 0.8116 | 0.8254 | 0.7801 | 0.6300 | 0.0402 | 0.8751 | 0.9102 | — | — | — |
| 2B-colab | Colab T4: DistilBERT \| Enriched (Text+Meta) | 0.8523 | 0.8041 | 0.8150 | 0.8086 | 0.8313 | 0.7833 | 0.6200 | 0.0388 | 0.8814 | 0.9121 | — | — | — |
| 2B-colab | Colab T4: distilroberta-base \| Enriched (Text-only) | 0.8511 | 0.7465 | 0.7830 | 0.7707 | 0.7938 | 0.7478 | 0.6000 | 0.0450 | 0.8234 | 0.8846 | — | — | — |
| 2B-colab | Colab T4: distilroberta-base \| Enriched (Text+Meta) | 0.8222 | 0.7789 | 0.7933 | 0.7862 | 0.8116 | 0.7563 | 0.5733 | 0.0440 | 0.8660 | 0.9041 | — | — | — |
| 2B-colab | Colab T4: BERT-small \| Enriched (Text-only) | 0.7511 | 0.6712 | 0.6913 | 0.6845 | 0.7013 | 0.6483 | 0.4800 | 0.0636 | 0.7680 | 0.8288 | — | — | — |
| 2B-colab | Colab T4: BERT-small \| Enriched (Text+Meta) | 0.7396 | 0.7007 | 0.7094 | 0.7065 | 0.7323 | 0.6708 | 0.4833 | 0.0605 | 0.7818 | 0.8482 | — | — | — |
| 3 | DeepSeek Zero-shot (LLM) | — | 0.9042 | 0.9122 | 0.9079 | 0.9217 | 0.8956 | 0.8100 | 0.0183 | — | — | — | — | — |
| 3 | DeepSeek Few-shot (LLM) | — | 0.8960 | 0.9139 | 0.9099 | 0.9220 | 0.8986 | 0.8200 | 0.0179 | — | — | — | — | — |

### Ablation Study (TF-IDF + OVR LogReg)

| configuration | desc_mode | input_mode | dev_macro_f1 | macro_f1 | micro_f1 | weighted_f1 | example_f1 | jaccard_samples | subset_accuracy | hamming_loss | macro_map | lrap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw (Text-only) | raw | Text-only | 0.9109 | 0.8429 | 0.8584 | 0.8552 | 0.8610 | 0.8318 | 0.7367 | 0.0298 | 0.9056 | 0.9310 |
| Raw (Text+Meta) | raw | Text+Meta | 0.8776 | 0.8196 | 0.8322 | 0.8275 | 0.8517 | 0.8103 | 0.6867 | 0.0357 | 0.9211 | 0.9389 |
| Enriched (Text-only) | enriched | Text-only | 0.9232 | 0.8727 | 0.8746 | 0.8755 | 0.8811 | 0.8421 | 0.7100 | 0.0274 | 0.9461 | 0.9478 |
| Enriched (Text+Meta) | enriched | Text+Meta | 0.8683 | 0.8206 | 0.8268 | 0.8225 | 0.8312 | 0.7867 | 0.6433 | 0.0369 | 0.9260 | 0.9259 |

#### Парные контрасты (среднее)

| metric | Raw | Enriched | Delta Enriched-Raw | Text-only | Text+Meta | Delta Meta-Text |
|---|---|---|---|---|---|---|
| macro_f1 | 0.8313 | 0.8466 | 0.0154 | 0.8578 | 0.8201 | -0.0377 |
| micro_f1 | 0.8453 | 0.8507 | 0.0054 | 0.8665 | 0.8295 | -0.0370 |
| weighted_f1 | 0.8413 | 0.8490 | 0.0076 | 0.8653 | 0.8250 | -0.0404 |
| example_f1 | 0.8564 | 0.8561 | -0.0003 | 0.8711 | 0.8414 | -0.0296 |
| jaccard_samples | 0.8211 | 0.8144 | -0.0067 | 0.8369 | 0.7985 | -0.0384 |
| subset_accuracy | 0.7117 | 0.6767 | -0.0350 | 0.7233 | 0.6650 | -0.0583 |
| hamming_loss | 0.0327 | 0.0321 | -0.0006 | 0.0286 | 0.0363 | 0.0077 |
| macro_map | 0.9134 | 0.9360 | 0.0227 | 0.9258 | 0.9236 | -0.0023 |
| lrap | 0.9350 | 0.9369 | 0.0019 | 0.9394 | 0.9324 | -0.0070 |

#### Уровень 2Б: Text-only vs Text+Meta

| configuration | macro_f1 | micro_f1 | example_f1 | subset_accuracy | hamming_loss |
|---|---|---|---|---|---|
| BERT-small Text-only | 0.6230 | 0.6471 | 0.6505 | 0.3533 | 0.0774 |
| BERT-small Text+Meta (ONNX) | 0.6501 | 0.6589 | 0.6679 | 0.3633 | 0.0764 |

### Уровень 2Б — BERT-small: обучение

- Модель: `google/bert_uncased_L-4_H-512_A-8`, CPU-only, `max_length=96`, batch=64, lr=3e-05, Description Dropout=35%.
- `pos_weight = (N_neg/N_pos).clamp(max=15)` по `silver_labeled`; лучший чекпоинт — по dev Macro-F1 (early stopping, patience=1).

| mode | epoch | train_loss | dev_macro_f1 | dev_micro_f1 | seconds |
|---|---|---|---|---|---|
| Text-only | 1 | 1.1619 | 0.3678 | 0.3581 | 196.9699 |
| Text-only | 2 | 1.0560 | 0.5822 | 0.5937 | 168.9706 |
| Text-only | 3 | 0.9498 | 0.6721 | 0.6680 | 141.8638 |
| Text-only | 4 | 0.8918 | 0.6917 | 0.6900 | 141.3971 |
| Text+Meta | 1 | 1.1639 | 0.4229 | 0.4013 | 141.8767 |
| Text+Meta | 2 | 1.0339 | 0.6013 | 0.5954 | 144.0561 |
| Text+Meta | 3 | 0.9121 | 0.6645 | 0.6558 | 143.5206 |
| Text+Meta | 4 | 0.8586 | 0.6843 | 0.6749 | 138.3621 |

### Уровень 2Б — Colab GPU (T4)

| model | dev_macro_f1 | macro_f1 | micro_f1 | example_f1 | subset_accuracy | hamming_loss |
|---|---|---|---|---|---|---|
| Colab T4: DistilBERT \| Enriched (Text-only) | 0.8557 | 0.8117 | 0.8120 | 0.8254 | 0.6300 | 0.0402 |
| Colab T4: DistilBERT \| Enriched (Text+Meta) | 0.8523 | 0.8041 | 0.8150 | 0.8313 | 0.6200 | 0.0388 |
| Colab T4: distilroberta-base \| Enriched (Text-only) | 0.8511 | 0.7465 | 0.7830 | 0.7938 | 0.6000 | 0.0450 |
| Colab T4: distilroberta-base \| Enriched (Text+Meta) | 0.8222 | 0.7789 | 0.7933 | 0.8116 | 0.5733 | 0.0440 |
| Colab T4: BERT-small \| Enriched (Text-only) | 0.7511 | 0.6712 | 0.6913 | 0.7013 | 0.4800 | 0.0636 |
| Colab T4: BERT-small \| Enriched (Text+Meta) | 0.7396 | 0.7007 | 0.7094 | 0.7323 | 0.4833 | 0.0605 |

- Лучший Colab-запуск: **Colab T4: DistilBERT | Enriched (Text-only)** — dev Macro-F1 0.8557, test Macro-F1 0.8117. Это честный GPU-эксперимент без ONNX-артефакта: исходный экспорт упал на fused-операторе `_activation_cuda_...::gelu_forward`, доэкспорт в Colab отменён. Папка `movement_classifier_onnx/` закреплена за `BERT-small ONNX` (proof-of-concept, 0.6501).

### ONNX: экспорт и проверка

| Параметр | Значение |
|---|---|
| ONNX opset | 17 |
| Размер model.onnx, МБ | 115.2 |
| Max \|Δp\| PyTorch vs ONNX | 5.088e-07 |
| Mean \|Δp\| | 6.533e-08 |
| Порог проверки | 1e-04 |
| Проверка пройдена | да |
| CPU provider | CPUExecutionProvider |
| ONNX batch latency, мс/упражнение | 17.97 |
| ONNX single latency, мс/упражнение | 48.01 |
| Потоков CPU | 8 |

Max |Δp| PyTorch vs ONNX = **5.088e-07** (порог 1e-4, проверка пройдена); ONNX CPU latency: batch 17.97 мс/упражнение, single 48.01 мс/упражнение (исторический средний замер).

> Выделенный batch=1 бенчмарк после 20 warmup даёт p50/p95/p99 ниже; значение 48.01 мс — средний замер общего прогона и включает накладные расходы.

### Bootstrap 95% CI и квантили latency (gold_test)

`RANDOM_SEED = 42`, `n_resamples = 1000`, парный percentile bootstrap по 300 строкам `gold_test`; latency — batch=1, CPU, 20 warmup + 300 замеров. Полная таблица: `research/artifacts/tables/stage_04_ci_latency.md`.

| Модель | Macro-F1 [95% CI] | Micro-F1 [95% CI] | p50, мс | p95, мс | p99, мс |
|---|---|---|---:|---:|---:|
| TF-IDF + LogReg \| Enriched (Text-only) | 0.8727 [0.8432; 0.8961] | 0.8746 [0.8525; 0.8982] | 4.014 | 4.761 | 5.078 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 0.8429 [0.7991; 0.8734] | 0.8591 [0.8293; 0.8861] | 34.508 | 44.350 | 46.787 |
| Colab T4: DistilBERT \| Enriched (Text-only) | 0.8117 [0.7752; 0.8407] | 0.8120 [0.7819; 0.8405] | — | — | — |
| BERT-small \| Enriched (Text+Meta) | 0.6501 [0.6052; 0.6867] | 0.6589 [0.6247; 0.6929] | 9.371 | 21.756 | 32.623 |

> `DistilBERT` без ONNX: latency на T4 несопоставима с CPU-бенчмарком.

### Уровень 3 — DeepSeek (слепой gold_test)

Валидность ответов:

| mode | rows | missing | empty | unknown_labels | >4 labels | avg labels |
|---|---|---|---|---|---|---|
| Zero-shot | 300 | 0 | 0 | 0 | 0 | 1.4200 |
| Few-shot | 300 | 0 | 0 | 0 | 0 | 1.4000 |

- **Zero-shot:** Macro-F1 0.9042, Micro-F1 0.9122, Example-F1 0.9217, Subset Acc 0.8100.
- **Few-shot:** Macro-F1 0.8960, Micro-F1 0.9139, Example-F1 0.9220, Subset Acc 0.8200.
- Few-shot не улучшил Macro-F1: калибровка сместила модель к частым классам и повысила Micro-F1/Subset Accuracy ценой Recall редких паттернов.

### Срезы (лучшие модели)

| model | slice | n | macro_f1 | micro_f1 | weighted_f1 | example_f1 | jaccard_samples | subset_accuracy | hamming_loss | macro_map | lrap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1: TF-IDF + LogReg \| Enriched (Text-only) | has_desc=True | 150 | 0.8910 | 0.9010 | 0.9070 | 0.9199 | 0.8909 | 0.7933 | 0.0190 | 0.9696 | 0.9778 |
| L1: TF-IDF + LogReg \| Enriched (Text-only) | has_desc=False | 150 | 0.8611 | 0.8538 | 0.8517 | 0.8422 | 0.7932 | 0.6267 | 0.0357 | 0.9318 | 0.9178 |
| L1: TF-IDF + LogReg \| Enriched (Text-only) | Is_Compound=1 | 77 | 0.6900 | 0.9084 | 0.9194 | 0.9232 | 0.8892 | 0.7532 | 0.0223 | 0.7673 | 0.9665 |
| L1: TF-IDF + LogReg \| Enriched (Text-only) | Is_Compound=0 | 223 | 0.8685 | 0.8611 | 0.8606 | 0.8665 | 0.8258 | 0.6951 | 0.0291 | 0.9442 | 0.9414 |
| L2A: Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | has_desc=True | 150 | 0.8814 | 0.9086 | 0.9058 | 0.9273 | 0.8994 | 0.8133 | 0.0167 | 0.9547 | 0.9720 |
| L2A: Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | has_desc=False | 150 | 0.7912 | 0.8204 | 0.8169 | 0.8294 | 0.7800 | 0.6267 | 0.0419 | 0.9113 | 0.9117 |
| L2A: Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | Is_Compound=1 | 77 | 0.6218 | 0.8943 | 0.8913 | 0.9106 | 0.8755 | 0.7532 | 0.0241 | 0.7673 | 0.9574 |
| L2A: Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | Is_Compound=0 | 223 | 0.8390 | 0.8453 | 0.8404 | 0.8672 | 0.8274 | 0.7085 | 0.0311 | 0.9294 | 0.9365 |
| L2B: BERT-small ONNX (Text+Meta) | has_desc=True | 150 | 0.6616 | 0.6819 | 0.6904 | 0.7077 | 0.6302 | 0.4267 | 0.0662 | 0.7402 | 0.8288 |
| L2B: BERT-small ONNX (Text+Meta) | has_desc=False | 150 | 0.5772 | 0.6389 | 0.6399 | 0.6282 | 0.5500 | 0.3000 | 0.0867 | 0.7162 | 0.7793 |
| L2B: BERT-small ONNX (Text+Meta) | Is_Compound=1 | 77 | 0.4342 | 0.6512 | 0.6260 | 0.6341 | 0.5416 | 0.2857 | 0.0835 | 0.5667 | 0.8132 |
| L2B: BERT-small ONNX (Text+Meta) | Is_Compound=0 | 223 | 0.6642 | 0.6618 | 0.6670 | 0.6796 | 0.6069 | 0.3901 | 0.0740 | 0.7315 | 0.8009 |
| L3: DeepSeek Zero-shot | has_desc=True | 150 | 0.9218 | 0.9399 | 0.9385 | 0.9496 | 0.9322 | 0.8800 | 0.0110 | — | — |
| L3: DeepSeek Zero-shot | has_desc=False | 150 | 0.8955 | 0.8907 | 0.8849 | 0.8939 | 0.8589 | 0.7400 | 0.0257 | — | — |
| L3: DeepSeek Zero-shot | Is_Compound=1 | 77 | 0.6916 | 0.9375 | 0.9406 | 0.9437 | 0.9221 | 0.8442 | 0.0148 | — | — |
| L3: DeepSeek Zero-shot | Is_Compound=0 | 223 | 0.9141 | 0.9018 | 0.8963 | 0.9142 | 0.8864 | 0.7982 | 0.0195 | — | — |
| L3: DeepSeek Few-shot | has_desc=True | 150 | 0.9290 | 0.9372 | 0.9358 | 0.9449 | 0.9311 | 0.8867 | 0.0114 | — | — |
| L3: DeepSeek Few-shot | has_desc=False | 150 | 0.8638 | 0.8957 | 0.8887 | 0.8990 | 0.8661 | 0.7533 | 0.0243 | — | — |
| L3: DeepSeek Few-shot | Is_Compound=1 | 77 | 0.6983 | 0.9237 | 0.9248 | 0.9247 | 0.9069 | 0.8442 | 0.0176 | — | — |
| L3: DeepSeek Few-shot | Is_Compound=0 | 223 | 0.9085 | 0.9100 | 0.9042 | 0.9210 | 0.8957 | 0.8117 | 0.0179 | — | — |

### Per-class F1 лучшей ONNX-модели (Уровень 2Б)

| label | precision | recall | f1 | support | predicted | ap | threshold |
|---|---|---|---|---|---|---|---|
| knee_dominant | 0.7821 | 0.9385 | 0.8531 | 65 | 78 | 0.8493 | 0.6800 |
| hip_dominant | 0.5405 | 0.7692 | 0.6349 | 26 | 37 | 0.7508 | 0.5900 |
| lunge_unilateral | 0.8571 | 0.5000 | 0.6316 | 24 | 14 | 0.6577 | 0.7700 |
| horizontal_push | 0.6071 | 0.7391 | 0.6667 | 46 | 56 | 0.7747 | 0.5500 |
| vertical_push | 0.4706 | 0.4211 | 0.4444 | 19 | 17 | 0.6007 | 0.8100 |
| horizontal_pull | 0.7895 | 1.0000 | 0.8824 | 15 | 19 | 0.9712 | 0.5300 |
| vertical_pull | 1.0000 | 0.8000 | 0.8889 | 10 | 8 | 0.8906 | 0.7600 |
| core_flexion_ext | 0.5106 | 0.7742 | 0.6154 | 31 | 47 | 0.7244 | 0.8100 |
| core_anti_movement | 0.7838 | 0.5686 | 0.6591 | 51 | 37 | 0.7296 | 0.7900 |
| rotation_spiral | 0.3125 | 0.5000 | 0.3846 | 20 | 32 | 0.3836 | 0.6900 |
| carry_locomotion | 0.7778 | 0.3889 | 0.5185 | 18 | 9 | 0.4755 | 0.5900 |
| explosive_plyometric | 0.4853 | 0.6111 | 0.5410 | 54 | 68 | 0.6967 | 0.6700 |
| mobility_stretch | 0.6087 | 0.7368 | 0.6667 | 19 | 23 | 0.8125 | 0.5700 |
| local_isolation | 0.7778 | 0.6604 | 0.7143 | 53 | 45 | 0.7723 | 0.6300 |
| macro avg | 0.6645 | 0.6720 | 0.6501 | 451 | 490 | 0.7207 | — |

### Кейсы ошибок (лучшая ONNX-модель, Уровень 2Б)

| row_idx | Title | has_desc | True Labels | Pred Labels | Возможная причина |
|---|---|---|---|---|---|
| 128 | Holman Plate Burpee | False | knee_dominant, horizontal_push, explosive_plyometric | core_flexion_ext, core_anti_movement, rotation_spiral | нет исходного Desc: решение только по Title и метаданным; сложный multi-label случай (3+ паттерна); пропущена взрывная/баллистическая фаза |
| 536 | Holman Left Hip Drop Push-Up | False | horizontal_push, core_anti_movement, rotation_spiral | core_flexion_ext | нет исходного Desc: решение только по Title и метаданным; сложный multi-label случай (3+ паттерна); статическая стабилизация кора принята за динамическое движение |
| 1778 | Forward Band Walk | False | carry_locomotion, local_isolation | knee_dominant | нет исходного Desc: решение только по Title и метаданным; редкий класс carry_locomotion: мало положительных примеров; carry_locomotion: вероятность 0.58 чуть ниже порога 0.59 |
| 392 | UNS Foam Roll Thigh | False | mobility_stretch | core_flexion_ext, core_anti_movement, rotation_spiral | нет исходного Desc: решение только по Title и метаданным; растяжка/мобильность спутана с силовым паттерном; mobility_stretch: вероятность 0.45 чуть ниже порога 0.57 |
| 328 | Prison Push-Up | False | knee_dominant, horizontal_push, explosive_plyometric | core_flexion_ext | нет исходного Desc: решение только по Title и метаданным; сложный multi-label случай (3+ паттерна); пропущена взрывная/баллистическая фаза |
| 605 | FYR2 Leopard Crawl | False | core_anti_movement, carry_locomotion | core_flexion_ext, core_anti_movement, rotation_spiral | нет исходного Desc: решение только по Title и метаданным; редкий класс carry_locomotion: мало положительных примеров; core_flexion_ext: вероятность 0.81 чуть выше порога 0.81 |
| 1873 | Kettlebell thruster progression | True | knee_dominant, vertical_push, local_isolation | knee_dominant, hip_dominant, explosive_plyometric | сложный multi-label случай (3+ паттерна); ложная плиометрика: модель переоценила взрывной темп; explosive_plyometric: вероятность 0.71 чуть выше порога 0.67 |
| 2441 | Clean and press | True | hip_dominant, vertical_push, explosive_plyometric | horizontal_push, vertical_push | сложный multi-label случай (3+ паттерна); пропущена взрывная/баллистическая фаза; hip_dominant: вероятность 0.52 чуть ниже порога 0.59 |
| 2617 | Single-arm dumbbell racked carry | True | core_anti_movement, carry_locomotion | hip_dominant | редкий класс carry_locomotion: мало положительных примеров; hip_dominant: вероятность 0.62 чуть выше порога 0.59 |
| 567 | Hang from bar | True | vertical_pull | core_flexion_ext | редкий класс vertical_pull: слабое покрытие в train; core_flexion_ext: вероятность 0.83 чуть выше порога 0.81 |
| 1282 | Medicine ball duck walk | True | knee_dominant, carry_locomotion | knee_dominant, hip_dominant | редкий класс carry_locomotion: мало положительных примеров; carry_locomotion: вероятность 0.57 чуть ниже порога 0.59; hip_dominant: вероятность 0.64 чуть выше порога 0.59 |
| 2156 | Side Lunge Touching Heel | True | knee_dominant, lunge_unilateral, rotation_spiral | knee_dominant, lunge_unilateral, explosive_plyometric | сложный multi-label случай (3+ паттерна); пропущена ротационная компонента (поворот описан неявно); ложная плиометрика: модель переоценила взрывной темп |

### Итоги

- Лучший Уровень 1: **TF-IDF + LogReg | Enriched (Text-only)** — test Macro-F1 0.8727.
- Лучший Уровень 2А: **Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)** — test Macro-F1 0.8429.
- Лучший Уровень 2Б: **BERT-small | Enriched (Text+Meta) → ONNX** — test Macro-F1 0.6501, ONNX CPU single p50/p95/p99 — см. таблицу CI/latency.
- Лучший нейросетевой вариант на Colab T4: **Colab T4: DistilBERT | Enriched (Text-only)** — test Macro-F1 0.8117; оставлен GPU-экспериментом без ONNX-артефакта, без доэкспорта.
- Лучший Уровень 3: **DeepSeek Zero-shot** — Macro-F1 0.9042 (few-shot 0.8960).
- **Официальный победитель для Этапа 5 (продакшена): TF-IDF + LogReg | Enriched (Text-only)** — test Macro-F1 0.8727, single latency 4.46 мс (composite 0.831).
- Полный отчёт: [`reports/stage_04_final_comparison.md`](reports/stage_04_final_comparison.md).
- ONNX (BERT-small, proof-of-concept): [`artifacts/models/movement_classifier_onnx/`](artifacts/models/movement_classifier_onnx/).
- Colab GPU-эксперименты (DistilBERT / DistilRoBERTa / BERT-small): [`reports/stage_04_colab_neural_results.md`](reports/stage_04_colab_neural_results.md).
- Bootstrap CI и latency: [`artifacts/tables/stage_04_ci_latency.md`](artifacts/tables/stage_04_ci_latency.md).
- Мета победителя (`t_k`, `label_names`, формат текста): [`artifacts/models/baseline_tfidf_meta.json`](artifacts/models/baseline_tfidf_meta.json).
<!-- STAGE4:END -->

---

## Блок 5. Этап 5 — интеграция

Дата: 07.12.2026. Окружение: Python 3.11.9, FastAPI 0.165.0, PostgreSQL,
scikit-learn 1.9.1 (backend), артефакт обучен на scikit-learn 1.5.2.

### 5.1. Итоговая таблица

| Показатель | Значение |
|---|---|
| Модель | **TF-IDF + LogReg \| Enriched (Text-only)**, `tfidf_logreg_v1` |
| Артефакты backend | `backend/ml_models/baseline_tfidf.joblib`, `baseline_tfidf.native.joblib`, `baseline_tfidf_meta.json` |
| Миграция Alembic | `5be46a8d2e60 → 7c1f0a2b9d4e` (`exercise_movement_patterns`, `exercises.desc_source`) |
| Заполнение БД | 2909 / 2909 упражнений, 4421 паттерн, 0 без паттернов |
| Среднее паттернов на упражнение | 1.52 (1–5) |
| `desc_source` | original 1359, gemini_search 1463, not_found 87 |
| Интеграция в БД | ✅ FK `ON DELETE CASCADE`, unique `(exercise_id, pattern)`, индексы по `exercise_id` и `pattern` |
| Эндпоинты FastAPI | ✅ `GET /api/exercises`, `GET /api/exercises/{id}`, `GET /api/workouts/form-data`, `POST /api/workouts/generate`, admin create/update/patterns/reclassify |
| Отображение в Next.js | ✅ чипы `preferred_patterns`, бейджи паттернов + `%`, блок техники, админские теги/фильтр/редактор |
| Совпадение планов `TemplateEngine` до/после | ❗ планы различаются: preferred-hits 3 → 5, pull 1 → 2 |

### 5.2. Схема БД и заливка

Новая таблица:

```text
exercise_movement_patterns
  id PK
  exercise_id FK -> exercises.id ON DELETE CASCADE (index)
  pattern VARCHAR(50) (index)
  confidence DOUBLE PRECISION
  is_verified BOOLEAN NOT NULL DEFAULT false
  model_version VARCHAR(100)
  UNIQUE (exercise_id, pattern)
```

В `exercises` добавлена nullable-колонка `desc_source VARCHAR(50)`.

Связывание CSV и БД выполнялось **строго по `Exercise.title == row["Title"]`**
(не по `row_idx == exercises.id`: в БД `id = row_idx + 1`). Скрипт
`backend/scripts/populate_patterns.py` проверяет:

- 2909 уникальных `Title` в CSV;
- 2909 уникальных `Title` в БД;
- точное совпадение множеств без потерь (`assert`).

Для 1463 упражнений пустой `desc` заменён на `desc_effective` из
`all_exercises_labeled.csv`, `desc_source` сохранён (`gemini_search`,
`not_found`, `original`). Классификация выполнена батчами по 256:
**1.69 c на все 2909 упражнений** (≈0.58 мс/упражнение в батче).

Проверка SQL:

```text
exercises_total              2909
with_patterns                2909
patterns_total               4421
without_patterns             0
desc_source                  not_found=87, gemini_search=1463, original=1359
FK delete rule               confdeltype = 'c' (CASCADE)
```

Распределение паттернов: `knee_dominant` 596, `local_isolation` 543,
`explosive_plyometric` 503, `core_anti_movement` 405, `horizontal_push` 404,
`hip_dominant` 342, `core_flexion_ext` 280, `lunge_unilateral` 252,
`vertical_push` 251, `mobility_stretch` 231, `carry_locomotion` 189,
`rotation_spiral` 167, `horizontal_pull` 150, `vertical_pull` 108.

### 5.3. Инференс и совместимость артефакта

`MovementPatternClassifier` загружается один раз в `FastAPI lifespan`.
Формат входа — точная копия `eval_utils.build_texts(desc_mode='enriched',
include_meta=False)`:

```text
"Title. desc_effective"   если desc_effective непустой
"Title"                   иначе
```

Метаданные (`Type`, `BodyPart`, `Equipment`) в текст **не** добавляются.
Пороги `t_k` берутся из `baseline_tfidf_meta.json`; если все вероятности ниже
порогов, срабатывает `argmax` (правило «минимум одна метка»).

Артефакт обучен на scikit-learn 1.5.2, backend использует 1.9.1. Для
стабильного запуска исходный joblib сконвертирован в self-contained
`baseline_tfidf.native.joblib` (замена `prepare`-функции + удаление
`_RemainderColsList`). Контроль: вероятности native-артефакта совпадают с
исходными **до 0.0** на контрольной выборке; на 2909 строках расхождений нет.

### 5.4. Latency в FastAPI (CPU, TestClient, 100/10/20 замеров)

| Операция | p50 | p95 | Комментарий |
|---|---:|---:|---|
| Загрузка модели в lifespan | 315.8 мс | — | один раз при старте |
| `classifier.classify()` single | 7.74 мс | 9.58 мс | research reference 4.46 мс; overhead DataFrame/sklearn 1.9.1 |
| `POST /api/admin/exercises` (create + classify + save) | 24.1 мс | 74.4 мс | включая БД и сериализацию |
| `POST /api/workouts/generate` | 147.9 мс | 543.9 мс | DataBridge + SafetyFilter + TemplateEngine + сохранение истории |
| `GET /api/exercises?pattern=knee_dominant` | 12.1 мс | 14.1 мс | join/any + selectinload паттернов |

### 5.5. Реальное сравнение планов `TemplateEngine` до/после

Профиль: `Intermediate`, 60 минут, `Chest + Middle Back`.
`preferred_patterns = ["horizontal_pull", "vertical_pull", "core_anti_movement"]`.

| Метрика | До (без preferred) | После (с балансом и preferred) |
|---|---:|---:|
| Упражнений в плане | 5 | 5 |
| Назначений паттернов | 11 | 10 |
| Уникальных паттернов | 7 | 6 |
| Push (primary) | 3 | 3 |
| Pull (primary) | 1 | **2** |
| Preferred-hits | 3 | **5** |
| Повторных назначений паттернов | 4 | 4 |
| Primary-последовательность | push, pull, push, mobility, push | push, pull, push, pull, push |

**До (без паттернов):**

1. Clapping Push-Up — `horizontal_push` 97%, `explosive_plyometric` 87%
2. Mixed Grip Chin — `vertical_pull` 95%
3. MetaBurn Pike Push-Up — `vertical_push` 78%, `core_anti_movement` 72%, `horizontal_push` 48%
4. Rhomboids SMR — `mobility_stretch` 96%
5. MetaBurn Push-Up To Frogger — `horizontal_push` 94%, `knee_dominant` 91%, `explosive_plyometric` 87%, `core_anti_movement` 70%

Заминка: UNS Foam Roll Pecs, Spinal Stretch (`mobility_stretch`).

**После (баланс + preferred_patterns):**

1. Clapping Push-Up — `horizontal_push` 97%, `explosive_plyometric` 87%
2. Mixed Grip Chin — `vertical_pull` 95%
3. Holman Hand-Elevated Push-Up with Hand Row — `horizontal_push` 67%, `core_anti_movement` 64%, `horizontal_pull` 57%
4. TBS Pull-Up — `vertical_pull` 96%
5. MetaBurn Pike Push-Up — `vertical_push` 78%, `core_anti_movement` 72%, `horizontal_push` 48%

Заминка: UNS Foam Roll Pecs, Rhomboids SMR (`mobility_stretch`).

Интерпретация: план стал ближе к push/pull-балансу (pull 1 → 2) и явно
учёл пользовательские предпочтения (preferred-hits 3 → 5); порядок больше не
содержит подряд идущих одинаковых primary-паттернов. Утверждать
физиологический эффект по этим данным нельзя — измерена только структурная
сбалансированность плана.

### 5.6. Тесты и сборка

```text
backend: pytest tests -q
13 passed, 7 warnings in 5.37s

frontend: npx tsc --noEmit
(no output, success)

frontend: npm run build
✓ Compiled successfully in 8.2s
✓ Generating static pages (7/7)
```

Новый интеграционный тест:
`backend/tests/test_movement_integration.py`:
справочник 14 паттернов в `/form-data`; автоклассификация при создании и
latency; фильтр `GET /api/exercises?pattern=knee_dominant`; сравнение плана
без паттернов и с `preferred_patterns`; ручное подтверждение паттернов и
reclassify; админский фильтр по паттерну.

### 5.8. Большой профильный прогон (600 анкет × 3 варианта)

Скрипт: `research/scripts/eval_stage5_integration.py`, `RANDOM_SEED=42`.
Воспроизведение:
`backend\venv\Scripts\python.exe research/scripts/eval_stage5_integration.py --profiles 600`.
Полный отчёт: [`reports/stage_05_integration_report.md`](reports/stage_05_integration_report.md).

Дизайн: **600 анкет**, стратифицированных по 15 ячейкам
(3 уровня × 5 длительностей, по 40 анкет), 14 комбинаций мышц, 4 профиля
инвентаря, 5 профилей травм, 4 цели (`strength`, `hypertrophy`,
`conditioning`, `mobility`). Всего **1800 генераций** (600 × 3 варианта:
`legacy`, `pattern_balance`, `pattern_preferred`), успешных 1800,
`safety_violations = 0`. Время прогона — 185 c.

| Вариант | Уникальные паттерны | Дубликаты паттернов | Соседние primary-дубли | Push/pull Δ | Knee/hip Δ | Preferred hits | Cool-down mobility | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy | 3.65 | 0.331 | 1.017 | 1.380 | 0.450 | 4.17 | 1.680 | 64.7 / 144.5 мс |
| Pattern balance | **5.12** | **0.202** | **0.042** | **0.738** | **0.227** | 3.74 | 1.960 | 109.2 / 231.1 мс |
| Pattern + preferred | 4.89 | 0.374 | 0.213 | 1.330 | 0.350 | **7.40** | **2.005** | 148.2 / 320.4 мс |

Парные сравнения (bootstrap 95% CI, 1000 ресемплов):

| Переход | Метрика | Δ | 95% CI | Вывод |
|---|---|---:|---|---|
| legacy → balance | duplicate_pattern_rate | **−0.130** | [−0.143; −0.117] | лучше |
| legacy → balance | adjacent_primary_duplicates | **−0.975** | [−1.100; −0.855] | лучше |
| legacy → balance | push_pull_abs_diff | **−0.642** | [−0.748; −0.530] | лучше |
| legacy → balance | knee_hip_abs_diff | **−0.223** | [−0.288; −0.165] | лучше |
| legacy → balance | family_coverage | **+0.121** | [0.110; 0.133] | лучше |
| legacy → balance | generation_ms | +44.5 мс | [41.8; 47.3] | хуже (цена) |
| balance → preferred | preferred_hits | **+3.663** | [3.408; 3.930] | лучше |
| balance → preferred | preferred_coverage | **+0.170** | [0.153; 0.189] | лучше |
| balance → preferred | duplicate_pattern_rate | +0.172 | [0.161; 0.185] | хуже |
| balance → preferred | push_pull_abs_diff | +0.592 | [0.500; 0.692] | хуже |
| balance → preferred | generation_ms | +39.0 мс | [35.9; 42.9] | хуже (цена) |

Относительные эффекты `legacy → pattern_balance`: дубликаты паттернов
**−39.2%**, соседние primary-дубли **−95.9%**, push/pull-дисбаланс **−46.5%**,
knee/hip-дисбаланс **−49.6%**, число уникальных паттернов **+40.5%**,
pattern-family coverage **+35.1%**. Переход к `pattern_preferred` повышает
preferred-hits **+98.1%** и preferred-coverage **+27.3%**, но ожидаемо
увеличивает повторяемость и дисбаланс: пользовательские предпочтения
сознательно перевешивают нейтральный баланс. Это корректно трактовать как
trade-off «удовлетворённость предпочтений ↔ разнообразие/баланс», а не как
однозначное ухудшение.

Срезы:
- по уровням: pattern_balance снижает duplicate rate с 0.304–0.345 до
  0.160–0.224 и push/pull Δ с 1.14–1.59 до 0.59–0.84;
- по длительностям: на 30 мин планы короткие (дубликатов нет), эффект
  максимален на 60–120 мин;
- по целям: preferred-hits растут во всех целях, максимум — `conditioning`
  (5.07 → 9.93) и `mobility` (4.09 → 7.60).

Сохранённые артефакты:

- `artifacts/tables/stage_05_questionnaires.csv` — 600 уникальных анкет;
- `artifacts/tables/stage_05_integration_profiles.csv` — 1800 строк
  «анкета × вариант» со всеми метриками;
- `artifacts/tables/stage_05_integration_summary.csv`;
- `artifacts/tables/stage_05_integration_comparison.csv` — парные Δ и CI;
- `artifacts/tables/stage_05_integration_by_level.csv`;
- `artifacts/tables/stage_05_integration_by_duration.csv`;
- `artifacts/tables/stage_05_integration_by_goal.csv`;
- `artifacts/predictions/stage_05_generated_plans.jsonl` — полные планы всех
  1800 генераций;
- `artifacts/predictions/stage_05_showcase_plans.json` — 4 показательных
  примера;
- `reports/stage_05_integration_report.md` — готовый отчёт для курсовой.

### 5.7. Выводы Этапа 5

- Победившая модель интегрирована в боевой backend без потери качества
  инференса: текстовый формат совпадает с обучением, пороги и fallback
  сохранены.
- Все 2909 упражнений размечены, БД консистентна, повторный запуск скрипта
  идемпотентен (удаляются только неподтверждённые модельные паттерны).
- `TemplateEngine` использует паттерны для порядка, push/pull и knee/hip
  баланса, а также для cool-down (`mobility_stretch`), сохраняя `SafetyFilter`.
- Большой профильный прогон (600 анкет, 1800 планов) подтвердил эффект:
  pattern-aware режим снижает дубликаты паттернов на 39.2%, соседние
  primary-дубли — на 95.9%, push/pull-дисбаланс — на 46.5%, knee/hip — на
  49.6%, при 0 нарушений SafetyFilter.
- `preferred_patterns` повышают preferred-hits на 98.1%, но ожидаемо
  увеличивают повторяемость и дисбаланс; это осознанный trade-off
  «предпочтения пользователя ↔ нейтральный баланс».
- Узкое место latency — не модель (7.7 мс), а генерация плана (DataBridge +
  рекомендер + сохранение истории, p50 148 мс). Для интерактивного сценария
  этого достаточно; при необходимости DataBridge кэшируется (TTL 60 c).
