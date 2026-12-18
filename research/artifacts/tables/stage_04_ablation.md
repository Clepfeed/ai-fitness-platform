# Stage 4 — Ablation Study

| configuration | desc_mode | input_mode | dev_macro_f1 | macro_f1 | micro_f1 | weighted_f1 | example_f1 | jaccard_samples | subset_accuracy | hamming_loss | macro_map | lrap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw (Text-only) | raw | Text-only | 0.9109 | 0.8429 | 0.8584 | 0.8552 | 0.8610 | 0.8318 | 0.7367 | 0.0298 | 0.9056 | 0.9310 |
| Raw (Text+Meta) | raw | Text+Meta | 0.8776 | 0.8196 | 0.8322 | 0.8275 | 0.8517 | 0.8103 | 0.6867 | 0.0357 | 0.9211 | 0.9389 |
| Enriched (Text-only) | enriched | Text-only | 0.9232 | 0.8727 | 0.8746 | 0.8755 | 0.8811 | 0.8421 | 0.7100 | 0.0274 | 0.9461 | 0.9478 |
| Enriched (Text+Meta) | enriched | Text+Meta | 0.8683 | 0.8206 | 0.8268 | 0.8225 | 0.8312 | 0.7867 | 0.6433 | 0.0369 | 0.9260 | 0.9259 |

## Парные контрасты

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
