# Backup, Restore, and Omitted Artifacts

This public portfolio repository is intentionally curated. It does **not** contain live environment files, user data, database dumps, raw caches, or very large model weights.

## What Is Included

| Category | Location |
| --- | --- |
| Backend source, tests, Alembic migrations, small runtime model files | `backend/` |
| Frontend source and configuration | `frontend/` |
| Playwright E2E tests | `e2e/` |
| Stratified CSV splits and processed CSVs | `research/data/splits/`, `research/data/processed/` |
| Research scripts, tools, tests, reports | `research/scripts/`, `research/tools/`, `research/tests/`, `research/reports/` |
| Figures, summary tables, lightweight model metadata/tokenizers | `research/artifacts/figures/`, `research/artifacts/tables/`, `research/artifacts/models/` |

## What Is Intentionally Omitted

| Excluded item | Reason |
| --- | --- |
| `.env`, `.env.local` | Local secrets/configuration; copy from `.env.example` instead |
| `*.dump`, `*.dump.sha256`, `*.bak`, `backups/` | May contain personal data/password hashes; not safe for a public repository |
| `research/data/caches/` and `hf_cache/` | Re-downloadable caches, local snapshots, and raw LLM batches |
| `model.onnx` (> 100 MB), transformer `best_model.pt` files (> 100 MB) | Excluded due to repository size and GitHub file limits |
| `research/stage4_neural_outputs/`, raw prediction arrays | Redundant/large intermediate outputs; summary reports and figures are included |
| Academic/archive files (`*.docx`, `*.pdf`, archives) | Not part of the public code portfolio |
| Internal planning/context bundles and trackers | Personal workspace artifacts; not needed to run or understand the project |

See [`research/ARTIFACTS_LOCAL_ONLY.md`](../research/ARTIFACTS_LOCAL_ONLY.md) for regeneration notes.

## Local Database Backup

Use PostgreSQL client tools available on your `PATH` (or pass full executable paths through `PG_DUMP` / your shell configuration). Credentials are read from `DATABASE_URL` in `backend/.env` or environment variables.

```bash
# Example: create a custom-format backup outside the repository
pg_dump --format=custom --file=ai_fitness_backup.dump "$DATABASE_URL"
```

The optional helper script uses `backend/.env` and writes timestamped backups under `research/data/caches/backups/` (ignored by git):

```bash
python research/scripts/backup_postgres.py
```

Never commit database dumps or backups. Treat any local dump as sensitive because it can contain user accounts, password hashes, emails, and feedback.

## Restore a Local Backup

```bash
# 1. Create an empty database (use your own role; values below are placeholders)
psql -U postgres -c "CREATE DATABASE ai_fitness_restore"

# 2. Restore a custom-format dump
pg_restore -U postgres -d ai_fitness_restore --no-owner --no-acl ai_fitness_backup.dump
```

Then point `backend/.env` at the restored database using a placeholder connection string, replacing `user` and `password` with local values:

```env
DATABASE_URL=postgresql+pg8000://user:password@localhost:5432/ai_fitness_restore
JWT_SECRET_KEY=change-me-to-a-random-secret
```

Verify counts from `backend/` with the project virtual environment active:

```bash
python -c "from app.core.database import SessionLocal; from sqlalchemy import text; db=SessionLocal(); print(db.execute(text('select count(*) from exercises')).scalar(), db.execute(text('select count(*) from exercise_movement_patterns')).scalar())"
```

Expected after a complete seed: `2909 4421`.

## Rebuild from Scratch

From a fresh clone, without any database dump or large model checkpoint:

```bash
# Backend
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env            # edit DATABASE_URL and JWT_SECRET_KEY
python -m alembic upgrade head
python scripts/seed_db.py
python scripts/import_csv.py
python scripts/classify_exercises.py

# Frontend
cd ../frontend
pnpm install
cp .env.example .env.local
pnpm dev
```

## Large Model Weights

Large weights are not required to start the backend: the production movement classifier (`backend/ml_models/baseline_tfidf.joblib` and metadata) is included. Research-only neural weights can be regenerated with the scripts in `research/scripts/` using `research/requirements.txt`; see [`research/ARTIFACTS_LOCAL_ONLY.md`](../research/ARTIFACTS_LOCAL_ONLY.md).

## Security Notes

- Never commit real `.env` files, JWT secrets, API keys, database passwords, dumps, bcrypt hashes, or personal email addresses.
- Use placeholder connection strings in documentation: `postgresql+pg8000://user:password@localhost:5432/ai_fitness`.
- Rotate any secret that may have been exposed outside your machine.
- Do not publish internal archives (for example, full workspace zip files) that may contain `.env` files or database dumps.
