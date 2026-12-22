# Testing and CI

## Test Pyramid

| Suite | Tests | Tooling | Coverage / scope |
| --- | ---: | --- | --- |
| Backend | **194** pytest cases | pytest, PostgreSQL, FastAPI TestClient | **90.8%** lines (**88.3%** with branches); CI gate **80%** |
| Frontend | **40** Vitest tests | Vitest 5, jsdom, React Testing Library, user-event | **63.3%** lines; CI gate **60%** |
| Research | **15** pytest tests | pytest | Metrics, thresholds, text builders, split invariants |
| E2E | **6** Playwright scenarios | Chromium in CI / Edge on Windows | Auth, generator, guest prompt, workout, profile guard, admin |

All suites live in this monorepo and are exercised by the workflows in `.github/workflows/`.

## Backend

```bash
cd backend
# activate venv first
pytest -q
pytest -q --cov=app --cov-branch --cov-report=term-missing
```

What is covered:

- JWT, password hashing, expired and malformed tokens;
- `range` / `sort` / `filter` parsing and `Content-Range`;
- Pydantic schemas and validation boundaries;
- 14-pattern taxonomy and movement classifier behavior (probabilities, thresholds, fallback, batch, missing model);
- `SafetyFilter`, `RecommenderSystem`, `TemplateEngine`, `DataBridge`;
- authentication, roles, 401/403/404/422 responses;
- exercise catalogue, search, filters, pagination;
- admin CRUD;
- workout generation, feedback, and history;
- database consistency: 2,909 exercises, each with movement patterns.

### Test Database

Integration tests use a separate `ai_fitness_test` database. `backend/tests/conftest.py`:

1. reads `TEST_DATABASE_URL`, otherwise uses `DATABASE_URL` from `.env` and rewrites the database name to `ai_fitness_test`;
2. refuses to run if the database name does not contain `test`;
3. creates the database when missing;
4. loads 2,909 exercises once and classifies them;
5. rolls back each test transaction.

The local PostgreSQL role needs `CREATE DATABASE` permission. CI uses a PostgreSQL 17 service container.

### Coverage Gate

CI runs:

```bash
python -m pytest -q --cov=app --cov-branch --cov-report=term-missing --cov-report=xml --cov-fail-under=80 --timeout=180
```

## Frontend

```bash
cd frontend
pnpm install
pnpm lint
pnpm test
pnpm test:coverage
pnpm build
```

Stack: Vitest 5, jsdom, React Testing Library, user-event, coverage-v8.

Covered areas:

- `API_URL` and fallback behavior;
- `authProvider`: login/logout/checkAuth/checkError;
- `dataProvider`: headers, pagination, sorting, filters, CRUD;
- Header: guest, user, admin, `/me` error, logout;
- login/register: success, errors, loading, redirect;
- workout generator: form data, chips, generation, pattern display, cooldown, skip/rating, API errors;
- profile: empty history, 401, missing exercises.

CI enforces a 60% line-coverage threshold; the remaining metrics are tracked more softly because thin react-admin wrappers are covered by E2E scenarios.

## Research

```bash
pip install -r research/requirements-test.txt
python -m pytest research/tests -q
```

Checks `eval_utils`: Macro/Micro/Example-F1, Hamming loss, Jaccard, subset accuracy, mAP/LRAP, thresholding, `build_texts`, JSON/Markdown helpers, `text_frame`, and split invariants.

## Repository Integrity

```bash
python scripts/check_repo.py
```

Validates:

- row counts and 14-label invariants for `gold_dev` (150), `gold_test` (300), `silver_labeled` (2,459), and `all_exercises_labeled` (2,909);
- `split` values in the combined CSV;
- valid JSON metadata in research artifacts;
- documentation links;
- no tracked files larger than 50 MB.

## E2E

```bash
# 1. Prepare the e2e database (recreates ai_fitness_e2e)
cd backend
export DATABASE_URL='postgresql+pg8000://user:password@localhost:5432/ai_fitness_e2e'
python scripts/prepare_e2e_db.py

# 2. Install and run Playwright
cd ../e2e
pnpm install
pnpm test
```

On Windows, Playwright uses the installed **Microsoft Edge** (`channel: 'msedge'`) so Chromium does not need to be downloaded; in Linux CI, Chromium is installed automatically. Set `E2E_PYTHON` if the backend virtual environment is in a non-default location.

`prepare_e2e_db.py`:

- refuses to run unless the database name contains `e2e` or `test`;
- recreates the database;
- applies Alembic migrations;
- loads the 2,909 exercises and movement patterns;
- creates the test administrator `admin@example.com` with the test-only password `admin-password` (fixture credentials, not production secrets).

Scenarios:

1. Home page, workout form, guest links.
2. Guest is prompted to log in before generating a workout.
3. Registration → login → user name in Header.
4. Guest profile redirects to login.
5. Workout generation → movement patterns → cooldown → skip → history.
6. Admin opens the exercise catalogue.

## GitHub Actions

| Workflow | File | What it does |
| --- | --- | --- |
| Backend CI | `.github/workflows/backend-ci.yml` | PostgreSQL 17, 194 pytest cases + coverage ≥ 80%, separate Alembic migration job |
| Frontend CI | `.github/workflows/frontend-ci.yml` | ESLint, 40 Vitest tests + coverage ≥ 60%, production build |
| Repository checks | `.github/workflows/repo-checks.yml` | 15 research tests, `scripts/check_repo.py`, `git diff --check` |
| E2E | `.github/workflows/e2e.yml` | PostgreSQL 17, 6 Playwright smoke scenarios against real backend/frontend |

All workflows run on `push` and `pull_request` with `concurrency` groups that cancel superseded runs.

## Troubleshooting

- **Backend integration tests fail** — ensure PostgreSQL is running and the test role can create `ai_fitness_test`.
- **Frontend test output** — use `pnpm test -- --reporter=verbose`.
- **E2E failure artifacts** — run `pnpm test:headed`; traces/screenshots land in `e2e/test-results/`.
- **Coverage reports** — backend: `htmlcov/index.html` or `backend/coverage.xml`; frontend: `frontend/coverage/index.html`.
