# Artifacts Intentionally Omitted from the Public Repository

This is a curated public portfolio repository. To keep it lightweight, reproducible, and free of personal data, the following research artifacts are not tracked:

| Excluded category | Examples / reason |
| --- | --- |
| Large model weights (> 50 MB / GitHub limits) | `model.onnx` (~115 MB) and fine-tuned transformer `best_model.pt` checkpoints (~115 MB each) |
| Raw research caches | `research/data/caches/` (`hf_cache/`, enrichment caches, LLM batch inputs/outputs, embedding caches) |
| Raw prediction arrays and duplicate neural experiment folders | `research/artifacts/predictions/`, `research/artifacts/stage4_neural_outputs/` |
| Local database dumps and backups | `*.dump`, `*.dump.sha256`, `*.bak`, `research/data/caches/backups/` — may contain personal data and password hashes |
| Internal thesis/planning bundles | thesis context bundles, prior-coursework summaries, local trackers, and archives |

## What Is Included Instead

- **Reports:** `research/reports/` contains the full written analyses, tables, and benchmark results.
- **Figures:** `research/artifacts/figures/` contains publication-ready PNG/SVG diagrams and charts.
- **Tables:** `research/artifacts/tables/` contains summary, ablation, slice, latency, and integration CSV/MD tables.
- **Lightweight model metadata:** `research/artifacts/models/` contains metadata JSON files, tokenizer configs/tokenizers, verification results, and small baseline joblib artifacts.
- **Splits and processed data:** `research/data/splits/` and `research/data/processed/` contain the frozen CSV datasets needed for evaluation.
- **Training/evaluation code:** `research/scripts/` contains the scripts used to build data, train models, evaluate metrics, and run the integration simulation.

## Rebuilding Large Weights

1. Install research dependencies:

   ```bash
   pip install -r research/requirements.txt
   ```

2. Re-run the training scripts with the frozen splits and `RANDOM_SEED = 42`:

   ```bash
   python research/scripts/train_transformer.py
   ```

3. Or distribute the large files outside git (for example Git LFS, object storage, or a release asset) and place them under the paths expected by the scripts.

The production movement classifier used by the FastAPI backend (`TF-IDF + LogReg`) is small and is already included in `backend/ml_models/`; large neural weights are **not required** to run the application.

## Database Dumps

No database dumps are included. Create a local database and follow [`docs/BACKUP_AND_RESTORE.md`](../docs/BACKUP_AND_RESTORE.md) to seed or restore your own instance. Never commit dumps or backups to a public repository.
