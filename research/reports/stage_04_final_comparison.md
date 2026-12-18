# Этап 4 — финальное сравнение моделей

Дата сборки: 2026-12-06 22:55  
Скрипт: `research/scripts/generate_stage4_report.py`  
Единый модуль метрик: `research/scripts/eval_utils.py`  
`RANDOM_SEED = 42`.

## 1. Протокол

- `train` = `silver_labeled` (2459), `dev` = `gold_dev` (150), `test` = `gold_test` (300).
- Пороги `t_k` подобраны только на `gold_dev` (сетка 0.15…0.85, шаг 0.02) по F1 каждого класса.
- `gold_test` не использовался для обучения, early stopping, подбора порогов или гиперпараметров.
- LLM-бенчмарк слепой: из `gold_test` выгружены только текст и метаданные, без меток и `annotation_notes`; 6 батчей × 50 строк, каждый — отдельный изолированный субагент.
- Для LLM zero-shot даны только определения 14 меток; few-shot — краткий гайд и 22 калиброванных примера из `gold_dev`.

## 2. Сводная таблица всех моделей (gold_test)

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

> `dev Macro-F1` для LLM не применим: у LLM нет обучения на `silver_labeled` и подбора порогов. `mAP`/`LRAP` для LLM не считаются, так как ответ — дискретный набор меток без вероятностей.

## 3. Лучшие модели по уровням

- **Уровень 1:** TF-IDF + LogReg | Enriched (Text-only) — dev Macro-F1 0.9232, test Macro-F1 0.8727, Example-F1 0.8811.
- **Уровень 2А:** Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta) — dev Macro-F1 0.9061, test Macro-F1 0.8429, Example-F1 0.8783.
- **Уровень 2Б:** BERT-small Text-only — test Macro-F1 0.6230; BERT-small Text+Meta → ONNX — test Macro-F1 0.6501.
- **Уровень 2Б (Colab T4):** Colab T4: DistilBERT | Enriched (Text-only) — dev Macro-F1 0.8557, test Macro-F1 0.8117, Example-F1 0.8254.
- **Уровень 3:** DeepSeek Zero-shot — Macro-F1 0.9042, Few-shot — Macro-F1 0.8960.

## 4. Уровень 2Б — fine-tuning BERT-small

### 4.1. Конфигурация

| Параметр | Значение |
|---|---|
| Базовая модель | `google/bert_uncased_L-4_H-512_A-8` |
| Устройство | CPU-only (GPU не обнаружен) |
| `max_length` | 96 |
| Batch size | 64 |
| Learning rate | 3e-05 |
| Weight decay | 0.01 |
| Эпох максимум / patience | 4 / 1 |
| Loss | `BCEWithLogitsLoss(pos_weight)` |
| `pos_weight = (N_neg/N_pos).clamp(max=15)` | да, по `silver_labeled` |
| Description Dropout | 35% на каждой эпохе |

`pos_weight` по train:

| label | pos_weight |
|---|---|
| knee_dominant | 3.8887 |
| hip_dominant | 8.0073 |
| lunge_unilateral | 10.9951 |
| horizontal_push | 7.0359 |
| vertical_push | 12.9716 |
| horizontal_pull | 15.0000 |
| vertical_pull | 15.0000 |
| core_flexion_ext | 8.5310 |
| core_anti_movement | 6.3623 |
| rotation_spiral | 15.0000 |
| carry_locomotion | 15.0000 |
| explosive_plyometric | 6.4515 |
| mobility_stretch | 13.1322 |
| local_isolation | 3.9378 |

### 4.2. История обучения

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

Лучший чекпоинт Text-only: эпоха 4. Лучший чекпоинт Text+Meta: эпоха 4.

**Ограничение CPU-бюджета.** Обучение остановлено на 4 эпохах (39 шагов на эпоху при batch=64); dev Macro-F1 рос до последней эпохи, то есть BERT-small остаётся недообученным. Поэтому 0.6501 — нижняя граница качества при выбранном бюджете, а не потолок архитектуры. TF-IDF на тех же 2459 строках обучается за секунды и даёт 0.8727.

### 4.3. Вклад метаданных в L2Б

| configuration | macro_f1 | micro_f1 | example_f1 | subset_accuracy | hamming_loss |
|---|---|---|---|---|---|
| Text-only | 0.6230 | 0.6471 | 0.6505 | 0.3533 | 0.0774 |
| Text+Meta (ONNX) | 0.6501 | 0.6589 | 0.6679 | 0.3633 | 0.0764 |
| Delta Meta-Text | 0.0272 | 0.0118 | 0.0175 | 0.0100 | -0.0010 |

### 4.4. ONNX-экспорт и проверка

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

Артефакты: `research\artifacts\models\movement_classifier_onnx` (модель, токенайзер, `thresholds.json`, `label_names.json`).

> В таблице выше `single latency` — исторический средний замер общего прогона (48.01 мс). Выделенный batch=1 бенчмарк после 20 warmup даёт другие квантили (p50/p95/p99 — см. §9.2): он исключает накладные расходы полного прохода по 300 строкам.

Минимальный инференс для FastAPI:

```python
import json
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR)
session = ort.InferenceSession(f"{ONNX_DIR}/model.onnx", providers=["CPUExecutionProvider"])
thresholds = json.load(open(f"{ONNX_DIR}/thresholds.json"))["thresholds"]
enc = tokenizer([text], truncation=True, max_length=96, padding="max_length", return_tensors="np")
logits = session.run(["logits"], {
    "input_ids": enc["input_ids"].astype(np.int64),
    "attention_mask": enc["attention_mask"].astype(np.int64),
})[0]
probs = 1 / (1 + np.exp(-logits))[0]
labels = [name for name, t in thresholds.items() if probs[LABEL_NAMES.index(name)] >= t]
```

## 5. Уровень 3 — слепой бенчмарк DeepSeek

### 5.1. Валидность слепого прогона

| mode | rows | missing | empty | unknown_labels | >4 labels | avg labels |
|---|---|---|---|---|---|---|
| Zero-shot | 300 | 0 | 0 | 0 | 0 | 1.4200 |
| Few-shot | 300 | 0 | 0 | 0 | 0 | 1.4000 |

### 5.2. Результаты

| mode | Macro-F1 | Micro-F1 | Example-F1 | Jaccard | Subset Acc | Hamming |
|---|---|---|---|---|---|---|
| Zero-shot | 0.9042 | 0.9122 | 0.9217 | 0.8956 | 0.8100 | 0.0183 |
| Few-shot | 0.8960 | 0.9139 | 0.9220 | 0.8986 | 0.8200 | 0.0179 |

**Интерпретация.** Zero-shot DeepSeek показывает высокий Macro-F1, но Few-shot не улучшает Macro-F1: калиброванные примеры смещают модель к более частым/«безопасным» меткам и повышают Micro-F1/Subset Accuracy ценой Recall редких классов. Это важно: few-shot — не автоматическое улучшение, а изменение trade-off между частыми и редкими паттернами.

#### Per-class F1: Zero-shot vs Few-shot

| label | zero_precision | zero_recall | zero_f1 | support | few_f1 | delta_f1 |
|---|---|---|---|---|---|---|
| rotation_spiral | 0.9167 | 0.5500 | 0.6875 | 20 | 0.6000 | -0.0875 |
| core_anti_movement | 0.9706 | 0.6471 | 0.7765 | 51 | 0.8409 | 0.0644 |
| core_flexion_ext | 0.8529 | 0.9355 | 0.8923 | 31 | 0.8889 | -0.0034 |
| carry_locomotion | 0.8500 | 0.9444 | 0.8947 | 18 | 0.9714 | 0.0767 |
| vertical_pull | 0.9000 | 0.9000 | 0.9000 | 10 | 0.8182 | -0.0818 |
| mobility_stretch | 0.8571 | 0.9474 | 0.9000 | 19 | 0.9000 | 0.0000 |
| local_isolation | 0.9592 | 0.8868 | 0.9216 | 53 | 0.9200 | -0.0016 |
| vertical_push | 0.9000 | 0.9474 | 0.9231 | 19 | 0.9189 | -0.0042 |
| knee_dominant | 0.9531 | 0.9385 | 0.9457 | 65 | 0.9688 | 0.0230 |
| explosive_plyometric | 0.9804 | 0.9259 | 0.9524 | 54 | 0.9524 | 0.0000 |
| horizontal_push | 0.9773 | 0.9348 | 0.9556 | 46 | 0.9565 | 0.0010 |
| hip_dominant | 0.9615 | 0.9615 | 0.9615 | 26 | 0.9200 | -0.0415 |
| horizontal_pull | 0.9375 | 1.0000 | 0.9677 | 15 | 0.9677 | 0.0000 |
| lunge_unilateral | 0.9600 | 1.0000 | 0.9796 | 24 | 0.9200 | -0.0596 |

## 6. Per-class F1 лучшей ONNX-модели (Уровень 2Б)

Модель: **BERT-small | Enriched (Text+Meta) → ONNX**. Macro-F1 0.6501, Micro-F1 0.6589, Example-F1 0.6679.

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

## 7. Анализ ошибок лучшей ONNX-модели (12 показательных кейсов, gold_test)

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

## 8. Графики

- `research\artifacts\figures\model_comparison_f1.png` — сравнение всех моделей по Macro-F1 и Micro-F1;
- `research\artifacts\figures\ablation_raw_vs_enriched.png` — вклад обогащения описаний и метаданных;
- `research\artifacts\figures\best_model_per_class_f1.png` — F1 по 14 паттернам для ONNX-модели.

## 9. Выбор модели для FastAPI

Прозрачная эвристика (не заменяет бизнес-требования):

`composite = 0.60 × Macro-F1 + 0.30 × 1/(1 + single_latency_ms/10) + 0.10 × autonomy`,

где `autonomy = 1` для локальной модели и `0` для внешнего LLM API.

| Модель | Macro-F1 | single latency, мс | quality | speed | autonomy | composite |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg \| Enriched (Text-only) | 0.8727 | 4.4620 | 0.8727 | 0.6915 | 1.0000 | 0.8310 |
| TF-IDF + LogReg \| Raw (Text-only) | 0.8429 | 4.2057 | 0.8429 | 0.7039 | 1.0000 | 0.8169 |
| TF-IDF + LogReg \| Raw (Text+Meta) | 0.8196 | 6.5624 | 0.8196 | 0.6038 | 1.0000 | 0.7729 |
| TF-IDF + LogReg \| Enriched (Text+Meta) | 0.8206 | 6.7768 | 0.8206 | 0.5961 | 1.0000 | 0.7712 |
| TF-IDF + LightGBM \| Enriched (Text+Meta) | 0.8585 | 23.2655 | 0.8585 | 0.3006 | 1.0000 | 0.7053 |
| TF-IDF + ClassifierChain \| Enriched (Text+Meta) | 0.8025 | 17.3752 | 0.8025 | 0.3653 | 1.0000 | 0.6911 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 0.8429 | 38.6946 | 0.8429 | 0.2054 | 1.0000 | 0.6673 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text-only) | 0.8282 | 33.0536 | 0.8282 | 0.2323 | 1.0000 | 0.6666 |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text-only) | 0.7997 | 34.4031 | 0.7997 | 0.2252 | 1.0000 | 0.6474 |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text+Meta) | 0.8033 | 41.6992 | 0.8033 | 0.1934 | 1.0000 | 0.6400 |
| BERT-small \| Enriched (Text-only) | 0.6230 | 31.5872 | 0.6230 | 0.2405 | 1.0000 | 0.5459 |
| BERT-small \| Enriched (Text+Meta) → ONNX | 0.6501 | 48.0110 | 0.6501 | 0.1724 | 1.0000 | 0.5418 |

**Официальный победитель Этапа 5 (продакшен) по соотношению «качество / скорость / автономность»:** **TF-IDF + LogReg | Enriched (Text-only)** (composite = 0.831; test Macro-F1 0.8727, single latency 4.46 мс).

LLM DeepSeek Zero-shot даёт более высокий сырой Macro-F1, но это внешний API: нет автономности, есть сетевая задержка, стоимость, недетерминированность и риск дрейфа версии. Для production-интеграции в FastAPI локальная модель предпочтительнее; LLM остаётся teacher/upper-bound и инструментом разметки.

### 9.1. Colab GPU neural runs (T4)

| model | dev_macro_f1 | macro_f1 | micro_f1 | example_f1 | subset_accuracy | hamming_loss |
|---|---|---|---|---|---|---|
| Colab T4: DistilBERT \| Enriched (Text-only) | 0.8557 | 0.8117 | 0.8120 | 0.8254 | 0.6300 | 0.0402 |
| Colab T4: DistilBERT \| Enriched (Text+Meta) | 0.8523 | 0.8041 | 0.8150 | 0.8313 | 0.6200 | 0.0388 |
| Colab T4: distilroberta-base \| Enriched (Text-only) | 0.8511 | 0.7465 | 0.7830 | 0.7938 | 0.6000 | 0.0450 |
| Colab T4: distilroberta-base \| Enriched (Text+Meta) | 0.8222 | 0.7789 | 0.7933 | 0.8116 | 0.5733 | 0.0440 |
| Colab T4: BERT-small \| Enriched (Text-only) | 0.7511 | 0.6712 | 0.6913 | 0.7013 | 0.4800 | 0.0636 |
| Colab T4: BERT-small \| Enriched (Text+Meta) | 0.7396 | 0.7007 | 0.7094 | 0.7323 | 0.4833 | 0.0605 |

> Colab-запуски исключены из composite: `DistilBERT` оставлен честным GPU-экспериментом без ONNX-артефакта (исходный сбой на fused-операторе `_activation_cuda_...::gelu_forward`; доэкспорт в Colab отменён). Папка `movement_classifier_onnx/` закреплена за `BERT-small ONNX` (proof-of-concept, 0.6501). Подробный разбор: [`reports/stage_04_colab_neural_results.md`](stage_04_colab_neural_results.md).

### 9.2. Bootstrap 95% CI и квантили latency

`RANDOM_SEED = 42`, `n_resamples = 1000`, парный percentile bootstrap по 300 строкам `gold_test`; latency — batch=1, CPU, 20 warmup + 300 замеров. Полная таблица: `research/artifacts/tables/stage_04_ci_latency.md`.

| Модель | Macro-F1 [95% CI] | Micro-F1 [95% CI] | p50, мс | p95, мс | p99, мс |
|---|---|---|---:|---:|---:|
| TF-IDF + LogReg \| Enriched (Text-only) | 0.8727 [0.8432; 0.8961] | 0.8746 [0.8525; 0.8982] | 4.014 | 4.761 | 5.078 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 0.8429 [0.7991; 0.8734] | 0.8591 [0.8293; 0.8861] | 34.508 | 44.350 | 46.787 |
| Colab T4: DistilBERT \| Enriched (Text-only) | 0.8117 [0.7752; 0.8407] | 0.8120 [0.7819; 0.8405] | — | — | — |
| BERT-small \| Enriched (Text+Meta) | 0.6501 [0.6052; 0.6867] | 0.6589 [0.6247; 0.6929] | 9.371 | 21.756 | 32.623 |

> `DistilBERT` без ONNX: latency на T4 несопоставима с CPU-бенчмарком.

## 10. Ограничения

- `gold_test` — 300 строк; для редких классов (`vertical_pull`, `carry_locomotion`) доверительные интервалы широкие.
- LLM-прогон выполнен через изолированные субагенты OpenCode; latency и стоимость API не замерялись в миллисекундах/долларах и не включены в composite.
- BERT-small обучен в CPU-бюджете 4 эпохи; dev Macro-F1 рос до последней эпохи, поэтому L2Б недообучен и его 0.6501 — нижняя граница, а не потолок.
- Description Dropout снижает зависимость от `Desc`, но не устраняет шум метаданных (`Type`, `Is_Compound`, `BodyPart`).
- Пороги `t_k` подобраны на 150 строках `gold_dev`; на другом домене потребуется перекалибровка.

## 11. Артефакты

- Сводная таблица: `research/artifacts/tables/stage_04_final_summary.csv`.
- Per-class: `research/artifacts/tables/best_model_per_class.csv` и `.md`.
- Ошибки: `research/artifacts/tables/stage_04_error_cases_best_onnx.csv`.
- ONNX: `research/artifacts/models/movement_classifier_onnx/`.
- L2Б метрики: `research/artifacts/models/transformer_results.json`.
- LLM метрики: `research/artifacts/models/llm_benchmark_results.json`.
- Colab GPU neural runs: `research/reports/stage_04_colab_neural_results.md`.
- Bootstrap CI и latency: `research/artifacts/tables/stage_04_ci_latency.md`.
- Мета победителя: `research/artifacts/models/baseline_tfidf_meta.json`.
- Colab сводка: `research/artifacts/tables/stage_04d_colab_summary.csv`.
- Colab сравнение: `research/artifacts/figures/colab_vs_local_model_comparison.png`.
