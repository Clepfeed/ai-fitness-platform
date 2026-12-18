# Thesis Writing Map

This mapping connects the curated research artifacts in this repository to thesis/diploma chapters. Internal thesis bundles, raw caches, personal planning files, and database dumps are intentionally not part of this public repository; the reports and tables below are self-contained.

## What Is Ready

- Taxonomy of 14 movement patterns and annotation guide.
- 2,909 exercises labelled across gold and silver splits.
- Benchmark comparison of 20 model configurations.
- Integration into PostgreSQL, FastAPI, and Next.js with react-admin.
- 600 synthetic profiles × 3 generator variants (1,800 plans).
- Reproducible reports, figures, and summary tables.

## Chapter → Sources

### Chapter 1. Theory and Problem Statement

| Topic | Source |
| --- | --- |
| Goal, tasks, object, subject, research rationale | [`research/THESIS_NOTES.md`](../research/THESIS_NOTES.md) (where available), [`docs/QUICK_START.md`](QUICK_START.md) |
| Rationale for 14 movement patterns | [`research/ANNOTATION_GUIDE.md`](../research/ANNOTATION_GUIDE.md) |
| Model families and metrics overview | [`research/reports/stage_04_final_comparison.md`](../research/reports/stage_04_final_comparison.md), [`research/reports/stage_04_baselines_summary.md`](../research/reports/stage_04_baselines_summary.md) |
| Why multi-label instead of multi-class | [`research/ANNOTATION_GUIDE.md`](../research/ANNOTATION_GUIDE.md), [`research/EXPERIMENT_LOG.md`](../research/EXPERIMENT_LOG.md) |

### Chapter 2. Data and Methodology

| Topic | Source |
| --- | --- |
| Dataset audit and split construction | [`research/reports/stage_01_data_split_report.md`](../research/reports/stage_01_data_split_report.md), [`research/reports/stage_01_gold_annotation_stats.md`](../research/reports/stage_01_gold_annotation_stats.md) |
| Gold/silver split stratification | [`research/reports/stage_01_data_split_report.md`](../research/reports/stage_01_data_split_report.md) |
| Description enrichment | [`research/reports/stage_02_enrichment_report.md`](../research/reports/stage_02_enrichment_report.md), [`research/PIPELINE_LOG.md`](../research/PIPELINE_LOG.md) |
| LLM + critic labeling audit | [`research/reports/stage_03_silver_critic_report.md`](../research/reports/stage_03_silver_critic_report.md), [`research/reports/stage_03_labeling_audit.md`](../research/reports/stage_03_labeling_audit.md) |
| Data pipeline diagram | [`research/artifacts/figures/fig_data_pipeline.png`](../research/artifacts/figures/fig_data_pipeline.png) |
| Label distribution figures | [`research/artifacts/figures/fig_label_distribution_by_split.png`](../research/artifacts/figures/fig_label_distribution_by_split.png), [`all_splits_label_distribution.png`](../research/artifacts/figures/all_splits_label_distribution.png) |

### Chapter 3. Experiments and Results

| Topic | Source |
| --- | --- |
| Full model comparison table | [`research/reports/stage_04_final_comparison.md`](../research/reports/stage_04_final_comparison.md), [`stage_04_final_summary.csv`](../research/artifacts/tables/stage_04_final_summary.csv) |
| Model-family comparison figures | [`fig_2_3_model_family_comparison.png`](../research/artifacts/figures/fig_2_3_model_family_comparison.png), [`model_comparison_f1.png`](../research/artifacts/figures/model_comparison_f1.png) |
| Ablation study | [`ablation_raw_vs_enriched.png`](../research/artifacts/figures/ablation_raw_vs_enriched.png), [`stage_04_ablation.csv`](../research/artifacts/tables/stage_04_ablation.csv) |
| Per-class F1 | [`best_model_per_class_f1.png`](../research/artifacts/figures/best_model_per_class_f1.png), [`stage_04_per_class_best_l1.csv`](../research/artifacts/tables/stage_04_per_class_best_l1.csv) |
| TF-IDF feature weights | [`tfidf_top_features.md`](../research/artifacts/tables/tfidf_top_features.md) |
| Error analysis | [`stage_04_error_cases.csv`](../research/artifacts/tables/stage_04_error_cases.csv), [`research/EXPERIMENT_LOG.md`](../research/EXPERIMENT_LOG.md) |
| Bootstrap confidence intervals and latency | [`stage_04_ci_latency.md`](../research/artifacts/tables/stage_04_ci_latency.md), [`stage_04_ci_latency.csv`](../research/artifacts/tables/stage_04_ci_latency.csv) |
| LLM benchmark | [`research/reports/stage_04c_llm_composite_api.md`](../research/reports/stage_04c_llm_composite_api.md), [`llm_benchmark_results.json`](../research/artifacts/models/llm_benchmark_results.json), [`stage_04c_llm_summary.csv`](../research/artifacts/tables/stage_04c_llm_summary.csv) |
| Colab neural experiments | [`research/reports/stage_04_colab_neural_results.md`](../research/reports/stage_04_colab_neural_results.md) |

### Chapter 4. Architecture and Integration

| Topic | Source |
| --- | --- |
| ER model | [`research/artifacts/figures/fig_er_data_model.png`](../research/artifacts/figures/fig_er_data_model.png) |
| Movement-pattern migration | [`backend/alembic/versions/7c1f0a2b9d4e_add_movement_patterns.py`](../backend/alembic/versions/7c1f0a2b9d4e_add_movement_patterns.py) |
| Classifier and FastAPI lifespan | [`backend/app/services/movement_classifier.py`](../backend/app/services/movement_classifier.py), [`backend/app/main.py`](../backend/app/main.py) |
| Exercise and admin API | [`backend/app/api/endpoints/`](../backend/app/api/endpoints/) |
| Pattern-aware TemplateEngine | [`research/reports/stage_05_integration_report.md`](../research/reports/stage_05_integration_report.md), [`backend/app/services/template_engine.py`](../backend/app/services/template_engine.py) |
| 600-profile simulation | [`research/reports/stage_05_integration_report.md`](../research/reports/stage_05_integration_report.md), [`stage_05_integration_summary.csv`](../research/artifacts/tables/stage_05_integration_summary.csv) |
| UI implementation | [`frontend/src/`](../frontend/src/) and UI screenshot placeholders in [`docs/images/`](images/) |

### Conclusion

| Topic | Source |
| --- | --- |
| Task conclusions | [`research/EXPERIMENT_LOG.md`](../research/EXPERIMENT_LOG.md), [`research/reports/stage_04_final_comparison.md`](../research/reports/stage_04_final_comparison.md) |
| Limitations | [`research/reports/stage_05_integration_report.md`](../research/reports/stage_05_integration_report.md) §9, [`research/reports/stage_04_final_comparison.md`](../research/reports/stage_04_final_comparison.md) §10 |
| Future work | [`research/reports/stage_04_final_comparison.md`](../research/reports/stage_04_final_comparison.md), [`research/reports/stage_05_integration_report.md`](../research/reports/stage_05_integration_report.md) |

## Claims to Avoid Without Evidence

- **Cohen's κ / second annotator** — not performed.
- **Five seed runs** — not available; do not report mean ± std across seeds.
- **DeBERTa-v3-small** — zero runs/metrics.
- **ONNX DistilBERT** — not produced.
- **Physiological effect** — only structural plan balance was measured, not a randomized trial.
- **Real user preferences** — `preferred_patterns` in the 600-profile simulation are synthetic.
- **Production scale** — 2,909 exercises and 600 synthetic profiles.

## Numerical Consistency

Prefer values from [`research/reports/stage_04_final_comparison.md`](../research/reports/stage_04_final_comparison.md) and [`research/reports/stage_05_integration_report.md`](../research/reports/stage_05_integration_report.md). Do not mix:

- manual/LLM annotation counts and stored predicted patterns;
- MiB and MB;
- p50 and mean latency;
- different empty-description denominators.
