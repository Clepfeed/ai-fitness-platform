# Research: Multi-Label Movement-Pattern Classification

Research workspace for the NLP/ML part of AI Fitness: a taxonomy of 14 movement patterns, stratified `gold_dev` / `gold_test` / `silver_pool` splits, enrichment and labelling experiments, reports, figures, scripts, and lightweight model metadata.

## Structure

```text
research/
├── README.md
├── ANNOTATION_GUIDE.md          # 14-pattern taxonomy and annotation rules
├── EXPERIMENT_LOG.md            # experiment chronology and environment notes
├── PIPELINE_LOG.md              # data enrichment / labelling pipeline log
├── THESIS_NOTES.md              # thesis framing notes
├── ARTIFACTS_LOCAL_ONLY.md      # what is intentionally omitted and how to rebuild it
├── requirements.txt             # full research dependencies
├── requirements-test.txt        # minimal dependencies for research/tests
├── data/
│   ├── splits/                  # gold_dev, gold_test, silver_labeled, silver_pool, review CSV
│   └── processed/               # all_exercises_labeled.csv, gold_labeled.csv
├── artifacts/
│   ├── figures/                 # benchmark, ablation, pipeline, ER and architecture figures
│   ├── tables/                  # summary/ablation/slice/integration tables
│   └── models/                  # lightweight metadata, tokenizers, small joblib baselines
├── reports/                     # Stage 01–05 reports and chapter listing helpers
├── scripts/                     # data preparation, training, evaluation, backup utilities
├── tests/                       # pytest for eval_utils
└── tools/                       # annotator_app.py, batch_labeler.py
```

Large neural weights (`*.onnx`, `*.pt`), raw caches, LLM batch outputs, prediction arrays, database dumps, academic archives, and internal thesis context bundles are intentionally excluded from this public repository. See [`ARTIFACTS_LOCAL_ONLY.md`](ARTIFACTS_LOCAL_ONLY.md).

## Data

The source exercise table is `backend/data/Dataset_features.csv` (2,909 rows, 41 columns). It has no `id` column, so the deterministic identifier is `row_idx` (0..2908).

Held-out evaluation protocol:

- `train` = `silver_labeled` (2,459 rows);
- `dev` = `gold_dev` (150 rows);
- `test` = `gold_test` (300 rows);
- thresholds are tuned only on `gold_dev`; `gold_test` is used only for final measurement.

## Dependencies

```bash
pip install -r research/requirements.txt
```

For tests only:

```bash
pip install -r research/requirements-test.txt
```

## Reproduction Workflow

Run commands from the repository root, with the backend virtual environment active.

1. **Stage 1 — split preparation**

   ```bash
   python research/scripts/prepare_gold_splits.py
   ```

2. **Stages 2–3 — enrichment and silver labelling**

   ```bash
   python research/scripts/prepare_silver_enrich_batches.py
   python research/scripts/validate_and_merge_silver.py
   python research/scripts/validate_all_labels.py
   ```

3. **Stage 4 — baselines, transformer fine-tuning, LLM benchmark, reports**

   ```bash
   python research/scripts/train_baselines.py
   python research/scripts/train_transformer.py
   python research/scripts/prepare_blind_test.py
   python research/scripts/eval_llm_benchmark.py
   python research/scripts/generate_stage4_report.py
   ```

4. **Stage 5 — integration simulation (600 profiles)**

   ```bash
   python research/scripts/eval_stage5_integration.py --profiles 600
   ```

Some scripts expect local caches or large weights that are not included for repository hygiene; regenerate them first or adapt the paths to your environment. The scripts use `RANDOM_SEED = 42`.

## Tests

```bash
python -m pytest research/tests -q
```

The 15 tests cover `eval_utils`: metrics, thresholding, fallback rules, text builders, JSON/Markdown helpers, and split invariants.

## Key Artifacts

- Reports: [`reports/`](reports/) — Stage 01–05.
- Final model comparison: [`reports/stage_04_final_comparison.md`](reports/stage_04_final_comparison.md).
- Integration simulation: [`reports/stage_05_integration_report.md`](reports/stage_05_integration_report.md).
- Figures: [`artifacts/figures/`](artifacts/figures/).
- Summary tables: [`artifacts/tables/`](artifacts/tables/).
- Lightweight model metadata: [`artifacts/models/`](artifacts/models/).
- Backup/restore guidance: [`docs/BACKUP_AND_RESTORE.md`](../docs/BACKUP_AND_RESTORE.md).

## Reproducibility

- `RANDOM_SEED = 42` across training and evaluation scripts.
- Stratified gold/silver splits frozen as CSV files.
- Per-label thresholds tuned only on `gold_dev`.
- Metrics, latency quantiles, and bootstrap confidence intervals recorded in `research/reports/` and `research/EXPERIMENT_LOG.md`.
