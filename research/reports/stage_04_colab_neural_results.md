# Stage 4D — нейросетевые варианты на Google Colab (T4)

Источник: `research\artifacts\stage4_neural_outputs`  
Среда: Colab T4, `torch 2.14.1+cu130`, `transformers 5.26.0`, `onnx 1.23.2`, `onnxruntime 1.32.0`, Python 3.13.

## 1. Протокол

- `train` = `silver_labeled` (2459), `dev` = `gold_dev` (150), `test` = `gold_test` (300).
- Пороги `t_k` подобраны только на `gold_dev`; `gold_test` — только финальный замер.
- Description Dropout 0.35, `pos_weight=(N_neg/N_pos).clamp(max=15)`, early stopping по dev Macro-F1.
- 6 запусков: DistilBERT, BERT-small, DistilRoBERTa × Text-only/Text+Meta.

## 2. Результаты 6 запусков

| run | model | dev_macro_f1 | macro_f1 | micro_f1 | weighted_f1 | example_f1 | jaccard_samples | subset_accuracy | hamming_loss | macro_map | lrap | best_epoch | train_seconds | onnx_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bert_small_text_meta | BERT-small \| Enriched (Text+Meta) | 0.7396 | 0.7007 | 0.7094 | 0.7065 | 0.7323 | 0.6708 | 0.4833 | 0.0605 | 0.7818 | 0.8482 | 4 | 24.6023 | error |
| bert_small_text_only | BERT-small \| Enriched (Text-only) | 0.7511 | 0.6712 | 0.6913 | 0.6845 | 0.7013 | 0.6483 | 0.4800 | 0.0636 | 0.7680 | 0.8288 | 4 | 24.4317 | not_exported |
| distilbert_text_meta | DistilBERT \| Enriched (Text+Meta) | 0.8523 | 0.8041 | 0.8150 | 0.8086 | 0.8313 | 0.7833 | 0.6200 | 0.0388 | 0.8814 | 0.9121 | 4 | 85.7582 | error |
| distilbert_text_only | DistilBERT \| Enriched (Text-only) | 0.8557 | 0.8117 | 0.8120 | 0.8116 | 0.8254 | 0.7801 | 0.6300 | 0.0402 | 0.8751 | 0.9102 | 4 | 65.6649 | not_exported |
| distilroberta_text_meta | distilroberta-base \| Enriched (Text+Meta) | 0.8222 | 0.7789 | 0.7933 | 0.7862 | 0.8116 | 0.7563 | 0.5733 | 0.0440 | 0.8660 | 0.9041 | 4 | 66.9333 | error |
| distilroberta_text_only | distilroberta-base \| Enriched (Text-only) | 0.8511 | 0.7465 | 0.7830 | 0.7707 | 0.7938 | 0.7478 | 0.6000 | 0.0450 | 0.8234 | 0.8846 | 4 | 68.2044 | not_exported |

**Лучший запуск по dev Macro-F1:** `DistilBERT | Enriched (Text-only)` (run `distilbert_text_only`, dev 0.8557, test Macro-F1 0.8117, Example-F1 0.8254).

## 3. Per-class лучшего запуска

| label | precision | recall | f1 | support | predicted | ap | threshold |
|---|---|---|---|---|---|---|---|
| knee_dominant | 0.7531 | 0.9385 | 0.8356 | 65 | 81 | 0.9526 | 0.4200 |
| hip_dominant | 0.6970 | 0.8846 | 0.7797 | 26 | 33 | 0.9221 | 0.5400 |
| lunge_unilateral | 0.9500 | 0.7917 | 0.8636 | 24 | 20 | 0.8948 | 0.8200 |
| horizontal_push | 0.9268 | 0.8261 | 0.8736 | 46 | 41 | 0.9520 | 0.7700 |
| vertical_push | 0.8947 | 0.8947 | 0.8947 | 19 | 19 | 0.9456 | 0.7300 |
| horizontal_pull | 0.7895 | 1.0000 | 0.8824 | 15 | 19 | 0.8184 | 0.6000 |
| vertical_pull | 1.0000 | 1.0000 | 1.0000 | 10 | 10 | 1.0000 | 0.5900 |
| core_flexion_ext | 0.9091 | 0.6452 | 0.7547 | 31 | 22 | 0.8456 | 0.8500 |
| core_anti_movement | 0.6885 | 0.8235 | 0.7500 | 51 | 61 | 0.8674 | 0.5700 |
| rotation_spiral | 0.5263 | 0.5000 | 0.5128 | 20 | 19 | 0.5645 | 0.6600 |
| carry_locomotion | 1.0000 | 0.6111 | 0.7586 | 18 | 11 | 0.8795 | 0.7400 |
| explosive_plyometric | 0.9200 | 0.8519 | 0.8846 | 54 | 50 | 0.9137 | 0.5300 |
| mobility_stretch | 0.8235 | 0.7368 | 0.7778 | 19 | 17 | 0.8390 | 0.8500 |
| local_isolation | 0.8667 | 0.7358 | 0.7959 | 53 | 45 | 0.8565 | 0.6300 |
| macro avg | 0.8389 | 0.8029 | 0.8117 | 451 | 448 | 0.8751 | — |

## 4. Срезы лучшего запуска

| slice | n | macro_f1 | micro_f1 | weighted_f1 | example_f1 | jaccard_samples | subset_accuracy | hamming_loss | macro_map | lrap |
|---|---|---|---|---|---|---|---|---|---|---|
| has_desc=True | 150 | 0.8478 | 0.8628 | 0.8689 | 0.8850 | 0.8438 | 0.7067 | 0.0262 | 0.8896 | 0.9488 |
| has_desc=False | 150 | 0.7743 | 0.7711 | 0.7650 | 0.7658 | 0.7164 | 0.5533 | 0.0543 | 0.8650 | 0.8717 |
| Is_Compound=1 | 77 | 0.6776 | 0.8417 | 0.8369 | 0.8500 | 0.8058 | 0.6364 | 0.0380 | 0.7271 | 0.9428 |
| Is_Compound=0 | 223 | 0.8080 | 0.8000 | 0.8002 | 0.8169 | 0.7712 | 0.6278 | 0.0410 | 0.8795 | 0.8990 |

## 5. Анализ ошибок (12 кейсов, лучший Colab-запуск)

| row_idx | Title | has_desc | True Labels | Pred Labels | Возможная причина |
|---|---|---|---|---|---|
| 2168 | Slow Jog | False | carry_locomotion | knee_dominant, explosive_plyometric | нет исходного Desc: решение только по Title и метаданным; ложная плиометрика: модель переоценила взрывной темп; редкий класс carry_locomotion: мало положительных примеров |
| 1038 | FYR2 Push-Up-Breakdancer-Shoulder-Tap Complex | False | horizontal_push, core_anti_movement, rotation_spiral | core_anti_movement | нет исходного Desc: решение только по Title и метаданным; сложный multi-label случай (3+ паттерна); пропущена ротационная компонента (поворот описан неявно) |
| 31 | Holman Kettlebell Up to Elbow Down | False | core_anti_movement | hip_dominant, explosive_plyometric | нет исходного Desc: решение только по Title и метаданным; ложная плиометрика: модель переоценила взрывной темп; core_anti_movement: вероятность 0.44 чуть ниже порога 0.57 |
| 1959 | Holman Weighted Burpee to Triceps Press | False | knee_dominant, explosive_plyometric, local_isolation | knee_dominant, horizontal_push, core_anti_movement, explosive_plyometric | нет исходного Desc: решение только по Title и метаданным; сложный multi-label случай (3+ паттерна); односуставная изоляция спутана с многосуставным push/pull |
| 587 | MetaBurn Scorpion | False | rotation_spiral, mobility_stretch | core_flexion_ext | нет исходного Desc: решение только по Title и метаданным; пропущена ротационная компонента (поворот описан неявно); растяжка/мобильность спутана с силовым паттерном |
| 672 | Windmills | False | rotation_spiral, mobility_stretch | hip_dominant | нет исходного Desc: решение только по Title и метаданным; пропущена ротационная компонента (поворот описан неявно); растяжка/мобильность спутана с силовым паттерном |
| 1873 | Kettlebell thruster progression | True | knee_dominant, vertical_push, local_isolation | knee_dominant, hip_dominant, vertical_push, explosive_plyometric | сложный multi-label случай (3+ паттерна); ложная плиометрика: модель переоценила взрывной темп; hip_dominant: вероятность 0.62 чуть выше порога 0.54 |
| 1752 | Standing dumbbell upright row | True | local_isolation | horizontal_pull | односуставная изоляция спутана с многосуставным push/pull; local_isolation: вероятность 0.51 чуть ниже порога 0.63 |
| 2449 | Barbell upright row | True | local_isolation | horizontal_pull | односуставная изоляция спутана с многосуставным push/pull; local_isolation: вероятность 0.49 чуть ниже порога 0.63 |
| 2469 | AM Upright Row | True | local_isolation | horizontal_pull | односуставная изоляция спутана с многосуставным push/pull; local_isolation: вероятность 0.49 чуть ниже порога 0.63 |
| 2024 | Plate push | True | carry_locomotion | core_anti_movement | редкий класс carry_locomotion: мало положительных примеров; core_anti_movement: вероятность 0.61 чуть выше порога 0.57 |
| 2169 | High knees | True | carry_locomotion | knee_dominant | редкий класс carry_locomotion: мало положительных примеров; knee_dominant: вероятность 0.42 чуть выше порога 0.42 |

**Систематические паттерны:**

- `upright row` (3 кейса) модель относит к `horizontal_pull` вместо `local_isolation` — путаница между тягой и изоляцией задней дельты.
- `carry_locomotion` пропускается на `has_desc=False` и на нестандартных названиях (`Slow Jog`, `High knees`, `Plate push`).
- `rotation_spiral` и `mobility_stretch` теряются, когда поворот/растяжка описаны неявно (`Scorpion`, `Windmills`).

## 6. Сравнение с локальными моделями

| model | where | macro_f1 | micro_f1 | example_f1 | single_ms |
|---|---|---|---|---|---|
| TF-IDF + LogReg \| Enriched (Text-only) | local CPU | 0.8727 | 0.8746 | 0.8811 | 4.4620 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | local CPU | 0.8429 | 0.8591 | 0.8783 | 38.6946 |
| BERT-small \| Enriched (Text+Meta) → ONNX | local CPU ONNX | 0.6501 | 0.6589 | 0.6679 | 48.0110 |
| Colab: DistilBERT \| Enriched (Text-only) | Colab T4 | 0.8117 | 0.8120 | 0.8254 | — |
| DeepSeek Zero-shot | external API | 0.9042 | 0.9122 | 0.9217 | — |

График: `research\artifacts\figures\colab_vs_local_model_comparison.png`.

## 7. ONNX: статус

В Colab-прогоне ONNX-экспорт для Text+Meta упал на CUDA-графе:

```text
UnsupportedOperatorError: ONNX export failed on an operator with unrecognized namespace _activation_cuda_96f42ba::gelu_forward. If you are trying to export a custom operator, make sure you registered it with the right domain and version.
```

Причина: PyTorch на CUDA экспортировал fused-оператор `_activation_cuda_...::gelu_forward`, который ONNX Runtime не понимает. В скрипте исправлено: перед `torch.onnx.export` модель принудительно переносится на CPU. Для получения ONNX нужно повторить Text+Meta запуски с обновлённым скриптом (или с `--save-checkpoints`, чтобы можно было экспортировать позже).

Локальный ONNX-артефакт `movement_classifier_onnx/` остаётся валидным: это BERT-small Text+Meta с test Macro-F1 0.6501, max |Δp| = 5.09e-07.

## 8. Выводы

- Лучший нейросетевой вариант на Colab: **DistilBERT | Enriched (Text-only)** — Macro-F1 0.8117, Micro-F1 0.8120, Example-F1 0.8254.
- Это выше локального BERT-small ONNX (0.6501) и близко к TF-IDF (0.8727), но TF-IDF всё ещё лучше по Macro-F1 и несравнимо быстрее (4.46 мс single, 2.24 МБ).
- DistilBERT Text-only немного лучше Text+Meta на test (0.8117 vs 0.8041); метаданные не дают устойчивого выигрыша.
- ONNX для Colab-моделей пока не получен из-за CUDA GELU; скрипт исправлен, нужен повторный экспорт/прогон Text+Meta.

## 9. Артефакты

- Полный исходный отчёт Colab: `research\artifacts\stage4_neural_outputs\colab_neural_report.md`
- Сводка: `research\artifacts\tables\stage_04d_colab_summary.csv`
- Per-class: `research\artifacts\tables\stage_04d_colab_best_per_class.csv`
- Ошибки: `research\artifacts\tables\stage_04d_colab_error_cases.csv`
- График: `research\artifacts\figures\colab_vs_local_model_comparison.png`
