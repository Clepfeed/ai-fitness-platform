# Этап 4 — краткий отчёт: Уровень 1, Уровень 2А и Ablation Study

Дата: 2026-12-06  
Полный отчёт: [`stage_04_baselines_report.md`](stage_04_baselines_report.md)  
Скрипты: `research/scripts/eval_utils.py`, `research/scripts/train_baselines.py`  
`RANDOM_SEED = 42`.

## 0. Среда и зависимости

| Параметр | Значение |
|---|---|
| Python | 3.11.9 |
| ОС | Windows-10-10.0.19045-SP0 |
| CPU | Intel(R) Core(TM) i7-9700 CPU @ 3.00GHz / 8 логических ядер |
| RAM | 31.9 ГБ |
| GPU | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB (в экспериментах не использовалась) |
| numpy / pandas | 1.26.4 / 2.2.1 |
| scikit-learn / scipy | 1.5.2 / 1.17.1 |
| LightGBM | 4.7.0 |
| sentence-transformers / torch | 6.3.0 / 2.15.0+cpu |
| transformers | 5.26.0 |

`scikit-learn` изначально отсутствовал в окружении (`ModuleNotFoundError: No module named 'sklearn'`).
Он был установлен как `1.5.2` вместе с `joblib` и `threadpoolctl`; существующие
`numpy`, `pandas`, `scipy` не откатывались и не ломались. `scikit-learn` нужен для
`TfidfVectorizer`, `ColumnTransformer`, `OneHotEncoder`, `LogisticRegression`,
`OneVsRestClassifier`, `ClassifierChain`, `MLPClassifier` и всех метрик.

## 1. Данные и протокол

| Выборка | Строк | has_desc=True |
|---|---:|---:|
| train (`silver_labeled`) | 2459 | 1134 |
| dev (`gold_dev`) | 150 | 75 |
| test (`gold_test`) | 300 | 150 |

- Пороги `t_k` для каждого из 14 классов подбирались **только на `gold_dev`**:
  сетка `0.15…0.85`, шаг `0.02`, максимизация F1.
- `gold_test` не использовался для обучения, подбора порогов или гиперпараметров.
- После порогования применяется правило **«минимум одна метка»**: если все
  вероятности ниже порогов, выбирается `argmax` класса.
- Лучшая модель уровня выбиралась по **dev Macro-F1**.

## 2. Итоговые метрики на `gold_test`

| Модель | dev Macro-F1 | test Macro-F1 | Micro-F1 | Weighted-F1 | Example-F1 | Jaccard | Subset Acc | Hamming | mAP | LRAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogReg · Enriched (Text-only) | **0.9232** | **0.8727** | **0.8746** | **0.8755** | **0.8811** | **0.8421** | **0.7100** | **0.0274** | **0.9461** | **0.9478** |
| TF-IDF + LogReg · Raw (Text-only) | 0.9109 | 0.8429 | 0.8584 | 0.8552 | 0.8610 | 0.8318 | 0.7367 | 0.0298 | 0.9056 | 0.9310 |
| TF-IDF + LightGBM · Enriched (Text+Meta) | 0.9041 | 0.8585 | 0.8637 | 0.8605 | 0.8656 | 0.8281 | 0.7067 | 0.0283 | 0.9338 | 0.9391 |
| TF-IDF + LogReg · Raw (Text+Meta) | 0.8776 | 0.8196 | 0.8322 | 0.8275 | 0.8517 | 0.8103 | 0.6867 | 0.0357 | 0.9211 | 0.9389 |
| TF-IDF + LogReg · Enriched (Text+Meta) | 0.8683 | 0.8206 | 0.8268 | 0.8225 | 0.8312 | 0.7867 | 0.6433 | 0.0369 | 0.9260 | 0.9259 |
| TF-IDF + ClassifierChain · Enriched (Text+Meta) | 0.8657 | 0.8025 | 0.8156 | 0.8126 | 0.8192 | 0.7768 | 0.6400 | 0.0393 | 0.9209 | 0.9136 |
| Frozen BGE + MLP · Enriched (Text+Meta) | 0.9061 | 0.8429 | 0.8591 | 0.8554 | 0.8783 | 0.8397 | 0.7200 | 0.0293 | 0.9295 | 0.9419 |
| Frozen BGE + LogReg · Enriched (Text+Meta) | 0.8965 | 0.8033 | 0.8133 | 0.8125 | 0.8258 | 0.7744 | 0.6033 | 0.0402 | 0.8942 | 0.9291 |
| Frozen BGE + MLP · Enriched (Text-only) | 0.8913 | 0.8282 | 0.8393 | 0.8342 | 0.8574 | 0.8151 | 0.6867 | 0.0331 | 0.9215 | 0.9335 |
| Frozen BGE + LogReg · Enriched (Text-only) | 0.8632 | 0.7997 | 0.8082 | 0.8053 | 0.8205 | 0.7617 | 0.5600 | 0.0424 | 0.8730 | 0.9181 |

### Latency и размер артефакта

| Модель | batch, мс/упр. | single, мс/упр. | Артефакт, МБ |
|---|---:|---:|---:|
| TF-IDF + LogReg · Enriched (Text-only) | 0.64 | 4.46 | 2.24 |
| TF-IDF + LogReg · Raw (Text-only) | 0.29 | 4.21 | 2.01 |
| TF-IDF + LightGBM · Enriched (Text+Meta) | 0.83 | 23.27 | 7.37 |
| TF-IDF + LogReg · Raw (Text+Meta) | 0.39 | 6.56 | 2.01 |
| TF-IDF + LogReg · Enriched (Text+Meta) | 0.71 | 6.78 | 2.24 |
| TF-IDF + ClassifierChain · Enriched (Text+Meta) | 1.09 | 17.38 | 2.24 |
| Frozen BGE + MLP · Enriched (Text+Meta) | 27.76 | 38.69 | 1.43 |
| Frozen BGE + LogReg · Enriched (Text+Meta) | 27.98 | 41.70 | 0.04 |
| Frozen BGE + MLP · Enriched (Text-only) | 22.67 | 33.05 | 1.43 |
| Frozen BGE + LogReg · Enriched (Text-only) | 23.70 | 34.40 | 0.04 |

> Для Уровня 2А размер указан для обучаемой головы `embeddings_head.joblib`;
> frozen encoder BGE (~135 МБ) хранится отдельно в `research/data/caches/hf_cache/`.
> Все замеры latency выполнены на CPU.

## 3. Ablation Study: `TF-IDF + OneVsRest(LogReg)`

| Конфигурация | dev Macro-F1 | test Macro-F1 | Micro-F1 | Example-F1 | mAP | LRAP |
|---|---:|---:|---:|---:|---:|---:|
| Raw (Text-only) | 0.9109 | 0.8429 | 0.8584 | 0.8610 | 0.9056 | 0.9310 |
| Raw (Text+Meta) | 0.8776 | 0.8196 | 0.8322 | 0.8517 | 0.9211 | 0.9389 |
| Enriched (Text-only) | **0.9232** | **0.8727** | **0.8746** | **0.8811** | **0.9461** | **0.9478** |
| Enriched (Text+Meta) | 0.8683 | 0.8206 | 0.8268 | 0.8312 | 0.9260 | 0.9259 |

### Парные контрасты

| Метрика | Raw | Enriched | Δ Enriched−Raw | Text-only | Text+Meta | Δ Meta−Text |
|---|---:|---:|---:|---:|---:|---:|
| macro_f1 | 0.8313 | 0.8466 | **+0.0154** | 0.8578 | 0.8201 | **−0.0377** |
| micro_f1 | 0.8453 | 0.8507 | +0.0054 | 0.8665 | 0.8295 | −0.0370 |
| weighted_f1 | 0.8413 | 0.8490 | +0.0076 | 0.8653 | 0.8250 | −0.0404 |
| example_f1 | 0.8564 | 0.8561 | −0.0003 | 0.8711 | 0.8414 | −0.0296 |
| jaccard_samples | 0.8211 | 0.8144 | −0.0067 | 0.8369 | 0.7985 | −0.0384 |
| subset_accuracy | 0.7117 | 0.6767 | −0.0350 | 0.7233 | 0.6650 | −0.0583 |
| hamming_loss | 0.0327 | 0.0321 | −0.0006 | 0.0286 | 0.0363 | +0.0077 |
| macro_map | 0.9134 | 0.9360 | **+0.0227** | 0.9258 | 0.9236 | −0.0023 |
| lrap | 0.9350 | 0.9369 | +0.0019 | 0.9394 | 0.9324 | −0.0070 |

**Интерпретация.** Обогащение описаний в среднем немного повышает Macro-F1
(+0.015) и mAP (+0.023), но эффект неоднороден: для `Text-only` оно даёт
+0.030 Macro-F1 (0.8429 → 0.8727), а для `Text+Meta` остаётся на уровне шума.
Добавление метаданных к TF-IDF в среднем снижает Macro-F1 на 0.038 и
Example-F1 на 0.030: one-hot-метаданные и их текстовые дубли увеличивают
размерность и ведут к переобучению. Поэтому лучшая TF-IDF-конфигурация —
**Enriched (Text-only)**; в `frozen-embeddings + MLP` метаданные, наоборот,
помогают, так как попадают в тот же текстовый вход encoder'а.

## 4. Срезы на `gold_test` (лучшие модели)

Срез `has_desc` строится по исходному флагу, а не по `desc_effective`,
поэтому показывает качество на изначально пустых описаниях.

| Модель | Срез | n | Macro-F1 | Micro-F1 | Example-F1 | mAP | LRAP |
|---|---|---:|---:|---:|---:|---:|---:|
| L1: TF-IDF LogReg · Enriched Text-only | `has_desc=True` | 150 | 0.8910 | 0.9010 | 0.9199 | 0.9696 | 0.9778 |
| L1: TF-IDF LogReg · Enriched Text-only | `has_desc=False` | 150 | 0.8611 | 0.8538 | 0.8422 | 0.9318 | 0.9178 |
| L1: TF-IDF LogReg · Enriched Text-only | `Is_Compound=1` | 77 | 0.6900 | 0.9084 | 0.9232 | 0.7673 | 0.9665 |
| L1: TF-IDF LogReg · Enriched Text-only | `Is_Compound=0` | 223 | 0.8685 | 0.8611 | 0.8665 | 0.9442 | 0.9414 |
| L2A: Frozen BGE + MLP · Enriched Text+Meta | `has_desc=True` | 150 | 0.8814 | 0.9086 | 0.9273 | 0.9547 | 0.9720 |
| L2A: Frozen BGE + MLP · Enriched Text+Meta | `has_desc=False` | 150 | 0.7912 | 0.8204 | 0.8294 | 0.9113 | 0.9117 |
| L2A: Frozen BGE + MLP · Enriched Text+Meta | `Is_Compound=1` | 77 | 0.6218 | 0.8943 | 0.9106 | 0.7673 | 0.9574 |
| L2A: Frozen BGE + MLP · Enriched Text+Meta | `Is_Compound=0` | 223 | 0.8390 | 0.8453 | 0.8672 | 0.9294 | 0.9365 |

> Низкий macro-F1 на `Is_Compound=1` объясняется малой подвыборкой (77 строк)
> и отсутствием части редких классов; micro/example-F1 при этом высокие.

## 5. Ключевые выводы

- **Лучший Уровень 1:** `TF-IDF + LogReg · Enriched (Text-only)` —
  Macro-F1 **0.8727**, Example-F1 **0.8811**.
- **Лучший Уровень 2А:** `Frozen BGE + MLP · Enriched (Text+Meta)` —
  Macro-F1 **0.8429**, Example-F1 **0.8783**.
- **Ablation:** обогащение описаний полезно для `Text-only`; добавление
  метаданных к TF-IDF вредит. Лучший TF-IDF — без метаданных.
- **`has_desc=False`:** качество ниже, но обогащение его заметно вытягивает:
  у L1 Macro-F1 0.8611 против 0.8910 на `has_desc=True`; у L2A — 0.7912
  против 0.8814.
- **Правило «минимум 1 метка»:** fallback сработал на 14 строках у L1 и
  15 у L2A; Example-F1 вырос с 0.8588 до 0.8811 (L1) и с 0.8433 до 0.8783 (L2A).
- **Латентность:** TF-IDF ~0.64 мс/упр. в батче и ~4.46 мс поодиночке;
  BGE + MLP ~27.8 / 38.7 мс.
- **Размер артефактов:** лучший TF-IDF — 2.24 МБ; лучший L2A-head — 1.43 МБ
  (encoder BGE ~135 МБ лежит отдельно в HF-кэше).

## 6. Артефакты

- `research/scripts/eval_utils.py`
- `research/scripts/train_baselines.py`
- `research/artifacts/models/baseline_tfidf.joblib`
- `research/artifacts/models/baseline_tfidf.meta.json`
- `research/artifacts/models/embeddings_head.joblib`
- `research/artifacts/models/embeddings_head.meta.json`
- `research/artifacts/tables/tfidf_top_features.md`
- `research/artifacts/tables/stage_04_summary.csv`
- `research/artifacts/tables/stage_04_ablation.csv`
- `research/artifacts/tables/stage_04_ablation_contrasts.csv`
- `research/artifacts/tables/stage_04_slices.csv`
- `research/artifacts/tables/stage_04_per_class_best_l1.csv`
- `research/artifacts/tables/stage_04_per_class_best_l2a.csv`
- `research/artifacts/tables/stage_04_error_cases.csv`
- `research/artifacts/predictions/<run>/test_probs.npy`, `test_pred.npy`,
  `test_true.npy`, `thresholds.json`, `metrics.json`, `report.md`
- `research/data/caches/embeddings_cache.npz`
- `research/reports/stage_04_baselines_report.md` — полный отчёт
- `research/EXPERIMENT_LOG.md` — Блок 0 и Блок 4

> При загрузке `baseline_tfidf.joblib` добавьте `research/scripts` в `sys.path`,
> чтобы был доступен модуль `eval_utils` (в нём определён `text_frame`).
