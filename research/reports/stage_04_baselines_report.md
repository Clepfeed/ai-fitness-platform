# Этап 4 — Baseline-модели: TF-IDF и Frozen Embeddings

Дата запуска: 2026-12-06 16:00  
Скрипт: `research/scripts/train_baselines.py`  
Модуль оценки: `research/scripts/eval_utils.py`  
Краткая версия с итоговыми таблицами: [`stage_04_baselines_summary.md`](stage_04_baselines_summary.md)  
`RANDOM_SEED = 42`.

## 0. Среда

| Параметр | Значение |
|---|---|
| Python | 3.11.9 |
| ОС | Windows-10-10.0.19045-SP0 |
| CPU | Intel(R) Core(TM) i7-9700 CPU @ 3.00GHz / 8 логических ядер |
| RAM | 31.9 ГБ |
| GPU | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB |
| RANDOM_SEED | 42 |
| numpy / pandas | 1.26.4 / 2.2.1 |
| scikit-learn / scipy | 1.5.2 / 1.17.1 |
| LightGBM | 4.7.0 |
| sentence-transformers | 6.3.0 |
| torch | 2.15.0 |
| transformers | 5.26.0 |

> GPU в эксперименте не использовался: все замеры latency выполнены на CPU.

## 1. Данные

| Выборка | Строк | has_desc=True |
|---|---|---|
| train (`silver_labeled`) | 2459 | 1134 |
| dev (`gold_dev`) | 150 | 75 |
| test (`gold_test`) | 300 | 150 |

Разбиение строго фиксировано колонкой `split`. `gold_test` не использовался ни для обучения, ни для подбора порогов/гиперпараметров.

## 2. Протокол оценки

- Для каждого из 14 классов на `gold_dev` подбирался индивидуальный порог `t_k` из сетки `0.15…0.85` с шагом `0.02` по максимизации F1.
- После порогования применяется правило **минимум одна метка**: если все вероятности ниже своих порогов, выбирается `argmax` класса.
- Метрики считаются на `gold_test`: Macro-F1, Micro-F1, Weighted-F1, Example-F1 (`samples`), Jaccard (`samples`), Subset Accuracy, Hamming Loss, macro mAP (`average_precision_score`) и LRAP.
- Лучшая модель каждого уровня выбирается по **dev Macro-F1**; test — только финальный отчёт.
- Latency: среднее по 300 строкам `gold_test` для батча и для одиночных запросов, CPU. Размер артефакта — размер сохранённого `joblib`-файла.
- Для Уровня 2А артефакт `embeddings_head.joblib` содержит только обучаемую голову; frozen encoder BGE хранится отдельно в HF-кэше и в размер артефакта не входит.

## 3. Сводная таблица всех прогонов

| Модель | dev Macro-F1 | test Macro-F1 | Micro-F1 | Weighted-F1 | Example-F1 | Jaccard | Subset Acc | Hamming | mAP | LRAP | Latency batch, мс | Latency single, мс | Артефакт, МБ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg \| Enriched (Text-only) | 0.9232 | 0.8727 | 0.8746 | 0.8755 | 0.8811 | 0.8421 | 0.7100 | 0.0274 | 0.9461 | 0.9478 | 0.6378 | 4.4620 | 2.2378 |
| TF-IDF + LogReg \| Raw (Text-only) | 0.9109 | 0.8429 | 0.8584 | 0.8552 | 0.8610 | 0.8318 | 0.7367 | 0.0298 | 0.9056 | 0.9310 | 0.2925 | 4.2057 | 2.0093 |
| TF-IDF + LightGBM \| Enriched (Text+Meta) | 0.9041 | 0.8585 | 0.8637 | 0.8605 | 0.8656 | 0.8281 | 0.7067 | 0.0283 | 0.9338 | 0.9391 | 0.8272 | 23.2655 | 7.3662 |
| TF-IDF + LogReg \| Raw (Text+Meta) | 0.8776 | 0.8196 | 0.8322 | 0.8275 | 0.8517 | 0.8103 | 0.6867 | 0.0357 | 0.9211 | 0.9389 | 0.3900 | 6.5624 | 2.0071 |
| TF-IDF + LogReg \| Enriched (Text+Meta) | 0.8683 | 0.8206 | 0.8268 | 0.8225 | 0.8312 | 0.7867 | 0.6433 | 0.0369 | 0.9260 | 0.9259 | 0.7090 | 6.7768 | 2.2396 |
| TF-IDF + ClassifierChain \| Enriched (Text+Meta) | 0.8657 | 0.8025 | 0.8156 | 0.8126 | 0.8192 | 0.7768 | 0.6400 | 0.0393 | 0.9209 | 0.9136 | 1.0913 | 17.3752 | 2.2399 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 0.9061 | 0.8429 | 0.8591 | 0.8554 | 0.8783 | 0.8397 | 0.7200 | 0.0293 | 0.9295 | 0.9419 | 27.7557 | 38.6946 | 1.4310 |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text+Meta) | 0.8965 | 0.8033 | 0.8133 | 0.8125 | 0.8258 | 0.7744 | 0.6033 | 0.0402 | 0.8942 | 0.9291 | 27.9762 | 41.6992 | 0.0410 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text-only) | 0.8913 | 0.8282 | 0.8393 | 0.8342 | 0.8574 | 0.8151 | 0.6867 | 0.0331 | 0.9215 | 0.9335 | 22.6742 | 33.0536 | 1.4287 |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text-only) | 0.8632 | 0.7997 | 0.8082 | 0.8053 | 0.8205 | 0.7617 | 0.5600 | 0.0424 | 0.8730 | 0.9181 | 23.6961 | 34.4031 | 0.0410 |

## 4. Уровень 1 — TF-IDF

### 4.1. Все TF-IDF-конфигурации

| Модель | dev Macro-F1 | test Macro-F1 | Micro-F1 | Weighted-F1 | Example-F1 | Jaccard | Subset Acc | Hamming | mAP | LRAP | Latency batch, мс | Latency single, мс | Артефакт, МБ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg \| Enriched (Text-only) | 0.9232 | 0.8727 | 0.8746 | 0.8755 | 0.8811 | 0.8421 | 0.7100 | 0.0274 | 0.9461 | 0.9478 | 0.6378 | 4.4620 | 2.2378 |
| TF-IDF + LogReg \| Raw (Text-only) | 0.9109 | 0.8429 | 0.8584 | 0.8552 | 0.8610 | 0.8318 | 0.7367 | 0.0298 | 0.9056 | 0.9310 | 0.2925 | 4.2057 | 2.0093 |
| TF-IDF + LightGBM \| Enriched (Text+Meta) | 0.9041 | 0.8585 | 0.8637 | 0.8605 | 0.8656 | 0.8281 | 0.7067 | 0.0283 | 0.9338 | 0.9391 | 0.8272 | 23.2655 | 7.3662 |
| TF-IDF + LogReg \| Raw (Text+Meta) | 0.8776 | 0.8196 | 0.8322 | 0.8275 | 0.8517 | 0.8103 | 0.6867 | 0.0357 | 0.9211 | 0.9389 | 0.3900 | 6.5624 | 2.0071 |
| TF-IDF + LogReg \| Enriched (Text+Meta) | 0.8683 | 0.8206 | 0.8268 | 0.8225 | 0.8312 | 0.7867 | 0.6433 | 0.0369 | 0.9260 | 0.9259 | 0.7090 | 6.7768 | 2.2396 |
| TF-IDF + ClassifierChain \| Enriched (Text+Meta) | 0.8657 | 0.8025 | 0.8156 | 0.8126 | 0.8192 | 0.7768 | 0.6400 | 0.0393 | 0.9209 | 0.9136 | 1.0913 | 17.3752 | 2.2399 |

Лучшая модель Уровня 1: **TF-IDF + LogReg | Enriched (Text-only)** (dev Macro-F1 = 0.9232, test Macro-F1 = 0.8727).

### 4.2. Ablation Study

Четыре конфигурации `TF-IDF + OneVsRest(LogReg)`; остальные классификаторы в абляции не участвуют, чтобы сравнение было чистым.

| configuration | desc_mode | input_mode | dev_macro_f1 | macro_f1 | micro_f1 | weighted_f1 | example_f1 | jaccard_samples | subset_accuracy | hamming_loss | macro_map | lrap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw (Text-only) | raw | Text-only | 0.9109 | 0.8429 | 0.8584 | 0.8552 | 0.8610 | 0.8318 | 0.7367 | 0.0298 | 0.9056 | 0.9310 |
| Raw (Text+Meta) | raw | Text+Meta | 0.8776 | 0.8196 | 0.8322 | 0.8275 | 0.8517 | 0.8103 | 0.6867 | 0.0357 | 0.9211 | 0.9389 |
| Enriched (Text-only) | enriched | Text-only | 0.9232 | 0.8727 | 0.8746 | 0.8755 | 0.8811 | 0.8421 | 0.7100 | 0.0274 | 0.9461 | 0.9478 |
| Enriched (Text+Meta) | enriched | Text+Meta | 0.8683 | 0.8206 | 0.8268 | 0.8225 | 0.8312 | 0.7867 | 0.6433 | 0.0369 | 0.9260 | 0.9259 |

#### Парные контрасты (среднее по двум конфигурациям)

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

**Интерпретация Ablation.** Обогащение описаний в среднем немного повышает Macro-F1 (+0.015) и mAP (+0.023), но эффект неоднороден: для Text-only оно даёт +0.030 Macro-F1 (0.8429 → 0.8727), а для Text+Meta остаётся на уровне шума. Добавление метаданных к TF-IDF в среднем снижает Macro-F1 на 0.038 и Example-F1 на 0.030: one-hot метаданные и их текстовые дубли увеличивают размерность и ведут к переобучению. Поэтому лучшая TF-IDF-конфигурация — Enriched (Text-only); в frozen-embeddings + MLP метаданные, наоборот, помогают, так как попадают в тот же текстовый вход encoder'а.

## 5. Уровень 2А — Frozen Sentence Embeddings

Encoder: `BAAI/bge-small-en-v1.5` (dim = 384, rows = 2909). Эмбеддинги закэшированы в `research\data\caches\embeddings_cache.npz`.

| Модель | dev Macro-F1 | test Macro-F1 | Micro-F1 | Weighted-F1 | Example-F1 | Jaccard | Subset Acc | Hamming | mAP | LRAP | Latency batch, мс | Latency single, мс | Артефакт, МБ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 0.9061 | 0.8429 | 0.8591 | 0.8554 | 0.8783 | 0.8397 | 0.7200 | 0.0293 | 0.9295 | 0.9419 | 27.7557 | 38.6946 | 1.4310 |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text+Meta) | 0.8965 | 0.8033 | 0.8133 | 0.8125 | 0.8258 | 0.7744 | 0.6033 | 0.0402 | 0.8942 | 0.9291 | 27.9762 | 41.6992 | 0.0410 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text-only) | 0.8913 | 0.8282 | 0.8393 | 0.8342 | 0.8574 | 0.8151 | 0.6867 | 0.0331 | 0.9215 | 0.9335 | 22.6742 | 33.0536 | 1.4287 |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text-only) | 0.8632 | 0.7997 | 0.8082 | 0.8053 | 0.8205 | 0.7617 | 0.5600 | 0.0424 | 0.8730 | 0.9181 | 23.6961 | 34.4031 | 0.0410 |

Лучшая модель Уровня 2А: **Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)** (dev Macro-F1 = 0.9061, test Macro-F1 = 0.8429).

## 6. Срезы на gold_test (лучшие модели)

Срез `has_desc` строится по исходному флагу (не по `desc_effective`), поэтому он показывает качество на изначально пустых описаниях.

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

## 7. Per-class метрики лучших моделей

### 7.1. Лучший Уровень 1

| label | precision | recall | f1 | support | predicted | ap | threshold |
|---|---|---|---|---|---|---|---|
| knee_dominant | 0.9524 | 0.9231 | 0.9375 | 65 | 63 | 0.9892 | 0.6100 |
| hip_dominant | 0.8065 | 0.9615 | 0.8772 | 26 | 31 | 0.9507 | 0.5300 |
| lunge_unilateral | 1.0000 | 0.9167 | 0.9565 | 24 | 22 | 0.9852 | 0.5900 |
| horizontal_push | 0.9318 | 0.8913 | 0.9111 | 46 | 44 | 0.9797 | 0.4000 |
| vertical_push | 0.8571 | 0.9474 | 0.9000 | 19 | 21 | 0.9691 | 0.4200 |
| horizontal_pull | 0.9375 | 1.0000 | 0.9677 | 15 | 16 | 1.0000 | 0.5300 |
| vertical_pull | 1.0000 | 0.9000 | 0.9474 | 10 | 9 | 0.9769 | 0.5700 |
| core_flexion_ext | 0.9259 | 0.8065 | 0.8621 | 31 | 27 | 0.9081 | 0.7900 |
| core_anti_movement | 0.8444 | 0.7451 | 0.7917 | 51 | 45 | 0.9129 | 0.6100 |
| rotation_spiral | 0.7000 | 0.7000 | 0.7000 | 20 | 20 | 0.8169 | 0.5700 |
| carry_locomotion | 0.6207 | 1.0000 | 0.7660 | 18 | 29 | 0.8851 | 0.2500 |
| explosive_plyometric | 0.8413 | 0.9815 | 0.9060 | 54 | 63 | 0.9708 | 0.3700 |
| mobility_stretch | 0.7500 | 0.9474 | 0.8372 | 19 | 24 | 0.9858 | 0.4500 |
| local_isolation | 0.8654 | 0.8491 | 0.8571 | 53 | 52 | 0.9144 | 0.7200 |

### 7.2. Лучший Уровень 2А

| label | precision | recall | f1 | support | predicted | ap | threshold |
|---|---|---|---|---|---|---|---|
| knee_dominant | 0.9077 | 0.9077 | 0.9077 | 65 | 65 | 0.9699 | 0.7200 |
| hip_dominant | 0.8846 | 0.8846 | 0.8846 | 26 | 26 | 0.9643 | 0.8400 |
| lunge_unilateral | 0.9130 | 0.8750 | 0.8936 | 24 | 23 | 0.9527 | 0.1600 |
| horizontal_push | 0.9167 | 0.9565 | 0.9362 | 46 | 48 | 0.9693 | 0.4000 |
| vertical_push | 0.8667 | 0.6842 | 0.7647 | 19 | 15 | 0.9196 | 0.8000 |
| horizontal_pull | 0.9333 | 0.9333 | 0.9333 | 15 | 15 | 0.9768 | 0.1600 |
| vertical_pull | 0.9000 | 0.9000 | 0.9000 | 10 | 10 | 0.9532 | 0.5700 |
| core_flexion_ext | 0.7027 | 0.8387 | 0.7647 | 31 | 37 | 0.8864 | 0.4700 |
| core_anti_movement | 0.8400 | 0.8235 | 0.8317 | 51 | 50 | 0.8940 | 0.1500 |
| rotation_spiral | 0.9000 | 0.4500 | 0.6000 | 20 | 10 | 0.7170 | 0.2800 |
| carry_locomotion | 1.0000 | 0.6111 | 0.7586 | 18 | 11 | 0.9417 | 0.7100 |
| explosive_plyometric | 0.9535 | 0.7593 | 0.8454 | 54 | 43 | 0.9456 | 0.2100 |
| mobility_stretch | 1.0000 | 0.7895 | 0.8824 | 19 | 15 | 0.9718 | 0.4500 |
| local_isolation | 0.8889 | 0.9057 | 0.8972 | 53 | 54 | 0.9507 | 0.4400 |

## 8. Пороги $t_k$ лучших моделей

### 8.1. Лучший Уровень 1

| label | threshold | dev_f1 |
|---|---|---|
| knee_dominant | 0.6100 | 0.9538 |
| hip_dominant | 0.5300 | 0.8000 |
| lunge_unilateral | 0.5900 | 1.0000 |
| horizontal_push | 0.4000 | 0.8889 |
| vertical_push | 0.4200 | 0.9524 |
| horizontal_pull | 0.5300 | 1.0000 |
| vertical_pull | 0.5700 | 1.0000 |
| core_flexion_ext | 0.7900 | 0.8667 |
| core_anti_movement | 0.6100 | 0.8966 |
| rotation_spiral | 0.5700 | 0.8571 |
| carry_locomotion | 0.2500 | 0.8571 |
| explosive_plyometric | 0.3700 | 0.9310 |
| mobility_stretch | 0.4500 | 0.9600 |
| local_isolation | 0.7200 | 0.9583 |

### 8.2. Лучший Уровень 2А

| label | threshold | dev_f1 |
|---|---|---|
| knee_dominant | 0.7200 | 0.9206 |
| hip_dominant | 0.8400 | 0.8235 |
| lunge_unilateral | 0.1600 | 1.0000 |
| horizontal_push | 0.4000 | 0.8750 |
| vertical_push | 0.8000 | 1.0000 |
| horizontal_pull | 0.1600 | 0.9412 |
| vertical_pull | 0.5700 | 1.0000 |
| core_flexion_ext | 0.4700 | 0.8824 |
| core_anti_movement | 0.1500 | 0.8333 |
| rotation_spiral | 0.2800 | 0.6154 |
| carry_locomotion | 0.7100 | 1.0000 |
| explosive_plyometric | 0.2100 | 0.7843 |
| mobility_stretch | 0.4500 | 1.0000 |
| local_isolation | 0.4400 | 0.9583 |

## 9. Интерпретация TF-IDF

Топ-8 положительных word/char/meta-признаков по каждому классу: [`artifacts/tables/tfidf_top_features.md`](../artifacts/tables/tfidf_top_features.md).

## 10. Кейсы ошибок (лучший Уровень 1)

| row_idx | Title | true | pred | n_errors | comment |
|---|---|---|---|---|---|
| 1256 | HM Hi-Low | hip_dominant | carry_locomotion, mobility_stretch | 3 | лишние: carry_locomotion, mobility_stretch; пропущены: hip_dominant |
| 2399 | FYR2 Reverse Burpee to Regular Burpee | knee_dominant, core_flexion_ext, explosive_plyometric | knee_dominant, horizontal_push, core_anti_movement, explosive_plyometric | 3 | лишние: horizontal_push, core_anti_movement; пропущены: core_flexion_ext |
| 31 | Holman Kettlebell Up to Elbow Down | core_anti_movement | explosive_plyometric | 2 | лишние: explosive_plyometric; пропущены: core_anti_movement |
| 61 | Dumbbell Get-Up Sit-Up | core_flexion_ext, core_anti_movement | core_flexion_ext, rotation_spiral | 2 | лишние: rotation_spiral; пропущены: core_anti_movement |
| 142 | Holman Seated Killer Abs Overhead Press | vertical_push, core_anti_movement | vertical_push, core_flexion_ext | 2 | лишние: core_flexion_ext; пропущены: core_anti_movement |
| 221 | Lower Back Curl | core_flexion_ext | mobility_stretch | 2 | лишние: mobility_stretch; пропущены: core_flexion_ext |
| 358 | HM Dead Bug | core_anti_movement | core_flexion_ext | 2 | лишние: core_flexion_ext; пропущены: core_anti_movement |
| 567 | Hang from bar | vertical_pull | mobility_stretch | 2 | лишние: mobility_stretch; пропущены: vertical_pull |
| 681 | Lateral cone hop | knee_dominant, explosive_plyometric | carry_locomotion, explosive_plyometric | 2 | лишние: carry_locomotion; пропущены: knee_dominant |
| 1038 | FYR2 Push-Up-Breakdancer-Shoulder-Tap Complex | horizontal_push, core_anti_movement, rotation_spiral | core_anti_movement | 2 | пропущены: horizontal_push, rotation_spiral |
| 1282 | Medicine ball duck walk | knee_dominant, carry_locomotion | carry_locomotion, explosive_plyometric | 2 | лишние: explosive_plyometric; пропущены: knee_dominant |
| 1415 | Barbell pull-over to press | horizontal_push, vertical_pull | vertical_pull, local_isolation | 2 | лишние: local_isolation; пропущены: horizontal_push |

## 11. Артефакты

- `Лучший Уровень 1 (joblib)`: `research\artifacts\models\baseline_tfidf.joblib`
- `Лучший Уровень 1 (meta)`: `research\artifacts\models\baseline_tfidf.meta.json`
- `Лучший Уровень 2А (joblib)`: `research\artifacts\models\embeddings_head.joblib`
- `Лучший Уровень 2А (meta)`: `research\artifacts\models\embeddings_head.meta.json`
- `Кэш эмбеддингов`: `research\data\caches\embeddings_cache.npz`
- `Сводная таблица`: `research\artifacts\tables\stage_04_summary.csv`
- `Ablation Study`: `research\artifacts\tables\stage_04_ablation.csv`
- `Срезы`: `research\artifacts\tables\stage_04_slices.csv`
- `Топ-признаки TF-IDF`: `research\artifacts\tables\tfidf_top_features.md`
- `Кейсы ошибок`: `research\artifacts\tables\stage_04_error_cases.csv`

> При загрузке `baseline_tfidf.joblib` добавьте `research/scripts` в `sys.path`, чтобы был доступен модуль `eval_utils` (в нём определён `text_frame`).

## 12. Выводы

- Лучший TF-IDF baseline: **TF-IDF + LogReg | Enriched (Text-only)**, test Macro-F1 0.8727, Example-F1 0.8811.
- Лучший frozen-embeddings baseline: **Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)**, test Macro-F1 0.8429, Example-F1 0.8783.
- Ablation показывает вклад обогащения описаний и метаданных; подробные дельты — в разделе 4.2.
- Все результаты воспроизводимы: единый `eval_utils.py`, фиксированный `RANDOM_SEED=42`, пороги только на `gold_dev`.
