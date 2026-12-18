# AI Fitness — Backend

Server-side part of AI Fitness: FastAPI, PostgreSQL, SQLAlchemy, Alembic, and in-process ML inference. It generates personalized workouts using a content-based recommender, safety filters, a pattern-aware template engine, and a movement-pattern classifier.

## Stack

- Python 3.11+
- FastAPI, Uvicorn
- SQLAlchemy 2.x
- PostgreSQL 17 (driver `pg8000`)
- Alembic migrations
- pandas, NumPy, scikit-learn
- JWT (`python-jose`), `bcrypt`

## Setup

1. Create and activate a virtual environment, then install dependencies:

   ```bash
   cd backend
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt -r requirements-dev.txt
   ```

2. Create `.env` from `.env.example` and update the database and JWT settings:

   ```bash
   cp .env.example .env            # Windows: copy .env.example .env
   ```

   ```env
   DATABASE_URL=postgresql+pg8000://user:password@localhost:5432/ai_fitness
   JWT_SECRET_KEY=change-me-to-a-random-secret
   CORS_ORIGINS=http://localhost:3000
   ```

3. Create the database/user in PostgreSQL and initialize the schema:

   ```bash
   python -m alembic upgrade head
   ```

4. Seed reference data, import the exercise catalogue, and populate movement patterns:

   ```bash
   python scripts/seed_db.py
   python scripts/import_csv.py
   python scripts/classify_exercises.py
   ```

5. Start the API:

   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

API documentation: <http://localhost:8000/docs>

## Structure

```text
app/
  api/endpoints/   # workouts, admin, users, exercises
  core/            # config, database, security
  models/          # SQLAlchemy models
  schemas/         # Pydantic schemas
  services/        # recommender, filters, templates, movement classifier
alembic/           # migrations
data/              # exercise dataset CSV
ml_models/         # lightweight production TF-IDF pipeline + metadata
scripts/           # DB setup, import, seeding, classification, admin user
tests/             # unit and integration tests
```

## Database Migrations

The schema is versioned with Alembic:

```bash
python -m alembic current
python -m alembic upgrade head
python -m alembic revision --autogenerate -m "describe change"
python -m alembic check
```

The database URL is loaded from `.env` (`DATABASE_URL`) in `alembic/env.py`; no password is stored in `alembic.ini`. `ALEMBIC_DATABASE_URL` can override the URL for a separate migration database.

## Environment Variables

| Variable | Description |
| --- | --- |
| `DATABASE_URL` | SQLAlchemy PostgreSQL connection string |
| `JWT_SECRET_KEY` | Secret used to sign JWTs (required) |
| `CORS_ORIGINS` | Comma-separated allowed origins |

## Tests

```bash
pytest -q
pytest -q --cov=app --cov-branch --cov-report=term-missing
```

Integration tests require a PostgreSQL role with `CREATE DATABASE`; see the root [`docs/TESTING_AND_CI.md`](../docs/TESTING_AND_CI.md).

## Administrator Account

Create an administrator or promote an existing user:

```bash
python scripts/create_admin.py --email user@example.com
python scripts/create_admin.py --email admin@example.com --password <your-password> --name Admin
```
