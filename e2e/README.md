# E2E Smoke Tests

Playwright tests verify the integration of the frontend, FastAPI backend, and PostgreSQL.

## Local Run

> Use a dedicated database whose name contains `e2e` or `test`. Replace the placeholder credentials before running.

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

On Windows, Playwright uses the installed Microsoft Edge (`channel: 'msedge'`), so Chromium does not need to be downloaded. If Edge is unavailable, install Chromium:

```bash
pnpm exec playwright install chromium
```

and adjust `channel` in `playwright.config.ts`. In CI (Ubuntu), Chromium is installed automatically.

## Environment Variables

| Variable | Default / behavior |
| --- | --- |
| `E2E_DATABASE_URL` | Derived from `backend/.env` with the database name replaced by `ai_fitness_e2e` |
| `E2E_API_URL` | `http://127.0.0.1:8000` |
| `E2E_ADMIN_EMAIL` | `admin@example.com` (test fixture) |
| `E2E_ADMIN_PASSWORD` | `admin-password` (test fixture) |
| `E2E_PYTHON` | `venv\Scripts\python.exe` on Windows, `venv/bin/python` otherwise |

## Scenarios

1. Home page and workout form.
2. Registration → login → Header displays the user name.
3. Workout generation → movement patterns → cooldown → skip → history.
4. Guest profile redirects to login.
5. Admin opens the exercise catalogue.

See the root [`docs/TESTING_AND_CI.md`](../docs/TESTING_AND_CI.md) for CI details.
