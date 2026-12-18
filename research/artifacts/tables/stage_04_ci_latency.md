# Bootstrap 95% CI и latency (gold_test)

- `RANDOM_SEED = 42`, `n_resamples = 1000`, уровень доверия 95%.
- Выборка: `gold_test` (N=300); ресемплинг парный по строкам.
- CI: percentile bootstrap; точка — значение на полной выборке.

## Macro-F1 / Micro-F1, 95% CI

| Модель | N | Macro-F1 [95% CI] | Micro-F1 [95% CI] |
|---|---:|---|---|
| DeepSeek Zero-shot (LLM) | 300 | 0.9042 [0.8757; 0.9281] | 0.9122 [0.8907; 0.9330] |
| DeepSeek Few-shot (LLM) | 300 | 0.8960 [0.8633; 0.9214] | 0.9139 [0.8922; 0.9349] |
| TF-IDF + LogReg \| Enriched (Text-only) | 300 | 0.8727 [0.8432; 0.8961] | 0.8746 [0.8525; 0.8982] |
| TF-IDF + LightGBM \| Enriched (Text+Meta) | 300 | 0.8585 [0.8220; 0.8851] | 0.8637 [0.8348; 0.8901] |
| TF-IDF + LogReg \| Raw (Text-only) | 300 | 0.8429 [0.7996; 0.8720] | 0.8584 [0.8275; 0.8866] |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 300 | 0.8429 [0.7991; 0.8734] | 0.8591 [0.8293; 0.8861] |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text-only) | 300 | 0.8282 [0.7880; 0.8606] | 0.8393 [0.8087; 0.8676] |
| TF-IDF + LogReg \| Enriched (Text+Meta) | 300 | 0.8206 [0.7806; 0.8507] | 0.8268 [0.7973; 0.8562] |
| TF-IDF + LogReg \| Raw (Text+Meta) | 300 | 0.8196 [0.7797; 0.8507] | 0.8322 [0.8022; 0.8618] |
| Colab T4: DistilBERT \| Enriched (Text-only) | 300 | 0.8117 [0.7752; 0.8407] | 0.8120 [0.7819; 0.8405] |
| Colab T4: DistilBERT \| Enriched (Text+Meta) | 300 | 0.8041 [0.7658; 0.8339] | 0.8150 [0.7867; 0.8425] |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text+Meta) | 300 | 0.8033 [0.7655; 0.8331] | 0.8133 [0.7852; 0.8407] |
| TF-IDF + ClassifierChain \| Enriched (Text+Meta) | 300 | 0.8025 [0.7600; 0.8372] | 0.8156 [0.7855; 0.8469] |
| Frozen bge-small-en-v1.5 + LogReg \| Enriched (Text-only) | 300 | 0.7997 [0.7652; 0.8276] | 0.8082 [0.7835; 0.8342] |
| Colab T4: distilroberta-base \| Enriched (Text+Meta) | 300 | 0.7789 [0.7388; 0.8106] | 0.7933 [0.7662; 0.8219] |
| Colab T4: distilroberta-base \| Enriched (Text-only) | 300 | 0.7465 [0.7036; 0.7771] | 0.7830 [0.7515; 0.8167] |
| Colab T4: BERT-small \| Enriched (Text+Meta) | 300 | 0.7007 [0.6597; 0.7350] | 0.7094 [0.6763; 0.7422] |
| Colab T4: BERT-small \| Enriched (Text-only) | 300 | 0.6712 [0.6261; 0.7089] | 0.6913 [0.6546; 0.7311] |
| BERT-small \| Enriched (Text+Meta) | 300 | 0.6501 [0.6052; 0.6867] | 0.6589 [0.6247; 0.6929] |
| BERT-small \| Enriched (Text-only) | 300 | 0.6230 [0.5789; 0.6619] | 0.6471 [0.6110; 0.6859] |

## Latency, batch=1 (CPU)

| Модель | N прогонов | warmup | p50, мс | p95, мс | p99, мс | mean, мс |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogReg \| Enriched (Text-only) | 300 | 20 | 4.014 | 4.761 | 5.078 | 4.003 |
| Frozen bge-small-en-v1.5 + MLP \| Enriched (Text+Meta) | 300 | 20 | 34.508 | 44.350 | 46.787 | 34.134 |
| BERT-small | 300 | 20 | 9.371 | 21.756 | 32.623 | 10.721 |

> Latency включает построение текста, токенизацию и прямой проход модели (для ONNX — `CPUExecutionProvider`; для TF-IDF — `predict_proba` пайплайна).
