# Quick Start

This guide takes a fresh clone to a running local instance of AI Fitness.

## Prerequisites

- **Python 3.11+**
- **Node.js 20+** and **pnpm 11+**
- **PostgreSQL 17** running locally (or a reachable server)
- **Git**

## 1. Repository Root

All commands below are relative to the monorepo root:

```text
backend/     FastAPI + PostgreSQL + ML inference
frontend/    Next.js 16 + React 19 + react-admin
e2e/         Playwright smoke tests
research/    Data splits, research scripts, reports, figures, lightweight metadata
docs/        Operational documentation and README images
```

## 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Create the PostgreSQL user/database (or use an existing role) and edit `.env`:

```env
DATABASE_URL=postgresql+pg8000://user:password@localhost:5432/ai_fitness
JWT_SECRET_KEY=change-me-to-a-random-secret
CORS_ORIGINS=http://localhost:3000
```

Replace `user`, `password`, and the database name with your local values. The values above are placeholders.

Initialize the schema and seed the catalogue:

```bash
python -m alembic upgrade head
python scripts/seed_db.py
python scripts/import_csv.py
python scripts/classify_exercises.py
uvicorn app.main:app --reload --port 8000
```

- API root: <http://localhost:8000>
- Swagger UI: <http://localhost:8000/docs>

Optional administrator account:

```bash
python scripts/create_admin.py --email admin@example.com --password <your-password> --name Admin
```

## 3. Frontend

In a second terminal from the repository root:

```bash
cd frontend
pnpm install
cp .env.example .env.local      # Windows: copy .env.example .env.local
pnpm dev
```

Open <http://localhost:3000>. `frontend/.env.example` already contains `NEXT_PUBLIC_API_URL=http://localhost:8000`; update it if the API runs on another host or port.

On Windows only, `.\start_site.ps1` from the repository root can start both servers after the backend `venv` and frontend dependencies have been installed.

## 4. Verify the Environment

Expected versions: Python 3.11, Node 20+, pnpm 11, PostgreSQL 17.

```bash
# Backend
cd backend
python --version
python -c "import fastapi, sqlalchemy, sklearn; print('backend ok')"

# Frontend
cd ../frontend
node -v
pnpm -v

# Database shape (after migrations and import)
cd ../backend
python -c "from app.core.database import SessionLocal; from sqlalchemy import text; db=SessionLocal(); print(db.execute(text('select count(*) from exercises')).scalar(), db.execute(text('select count(*) from exercise_movement_patterns')).scalar(), db.execute(text('select version_num from alembic_version')).scalar())"
```

Expected output after a full seed: `2909 4421 7c1f0a2b9d4e`.

## 5. Run Tests

```bash
# Backend: 191 pytest cases, coverage gate 80%
cd backend
pytest -q --cov=app --cov-branch --cov-report=term-missing

# Frontend: 37 Vitest tests
cd ../frontend
pnpm lint
pnpm test:coverage
pnpm build

# Research: 15 pytest tests
cd ..
pip install -r research/requirements-test.txt
python -m pytest research/tests -q

# Repository integrity
python scripts/check_repo.py

# E2E: 6 Playwright scenarios (requires ai_fitness_e2e database)
cd e2e
pnpm install
pnpm test
```

See [`TESTING_AND_CI.md`](TESTING_AND_CI.md) for database preparation and CI details.

## 6. Troubleshooting

- **Backend cannot connect** — verify `backend/.env` and the PostgreSQL service; integration tests also need permission to create/use `ai_fitness_test`.
- **Frontend cannot reach API** — check `frontend/.env.local` and `NEXT_PUBLIC_API_URL`.
- **Large model weights are missing** — they are intentionally not in git; see [`research/ARTIFACTS_LOCAL_ONLY.md`](../research/ARTIFACTS_LOCAL_ONLY.md).
- **E2E database errors** — prepare the e2e database with `python scripts/prepare_e2e_db.py` from `backend/` and a `DATABASE_URL` whose database name contains `e2e` or `test` (or set `E2E_DATABASE_URL`).
