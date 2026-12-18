# Stage 4D — per-class F1 лучшего Colab-запуска

Модель: **DistilBERT | Enriched (Text-only)** (run `distilbert_text_only`).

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
