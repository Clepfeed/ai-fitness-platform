# Stage 4B — fine-tuned transformer (gold_test)

| level | model | dev_macro_f1 | macro_f1 | micro_f1 | weighted_f1 | example_f1 | jaccard_samples | subset_accuracy | hamming_loss | macro_map | lrap | latency_batch_ms | latency_single_ms | artifact_mb | best_epoch | fallback_rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2B | BERT-small \| Enriched (Text-only) | 0.6917 | 0.6230 | 0.6471 | 0.6370 | 0.6505 | 0.5764 | 0.3533 | 0.0774 | 0.7024 | 0.7917 | 15.1564 | 31.5872 | 109.7758 | 4 | 38 |
| 2B | BERT-small \| Enriched (Text+Meta) → ONNX | 0.6843 | 0.6501 | 0.6589 | 0.6603 | 0.6679 | 0.5901 | 0.3633 | 0.0764 | 0.7207 | 0.8041 | 17.9745 | 48.0110 | 115.1740 | 4 | 23 |
