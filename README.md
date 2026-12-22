# AI Fitness Platform

**An end-to-end hybrid workout recommendation platform with a multi-label NLP classifier for 14 biomechanical movement patterns.**

[![FastAPI](https://img.shields.io/badge/FastAPI-0.165.0-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL 17](https://img.shields.io/badge/PostgreSQL-17-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=161616)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Playwright](https://img.shields.io/badge/Playwright-1.56-2EAD33?style=flat-square&logo=playwright&logoColor=white)](https://playwright.dev/)
[![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?style=flat-square&logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

AI Fitness is a full-stack SaaS-style application for personalized workout generation. It combines a cold-start content recommender, a safety-aware template engine, and a machine-learning classifier that labels exercises by movement pattern. The platform includes a Next.js user experience, a react-admin back office for human-in-the-loop verification, a FastAPI backend, PostgreSQL persistence, and a reproducible ML research pipeline.

> **Impact at a glance:** **−39.2%** duplicate movement patterns and **−95.9%** adjacent pattern repeats across 1,800 simulated plans · **0.8727** Macro-F1 on `gold_test` · **4.01 ms** p50 CPU latency · **2.24 MiB** model artifact · **255** automated tests.

---

## Table of Contents

- [Overview & Key Features](#overview--key-features)
- [Architecture & Data Model](#architecture--data-model)
- [ML Research & Evaluation](#ml-research--evaluation)
- [UI Preview](#ui-preview)
- [Testing & Quality](#testing--quality)
- [Quick Start (Cross-Platform)](#quick-start-cross-platform)
- [Repository Layout](#repository-layout)
- [Documentation](#documentation)
- [License](#license)

---

## Overview & Key Features

- **Cold-start hybrid recommender**: `SafetyFilter` removes exercises that conflict with user injuries/constraints, a weighted k-NN/content recommender ranks remaining exercises from profile and exercise features, and `TemplateEngine` composes a balanced workout without needing collaborative history.
- **Movement-pattern-aware training plans**: every exercise is classified into one or more of **14 biomechanical movement patterns** (for example `horizontal_push`, `hip_dominant`, `rotation_spiral`, `carry_locomotion`, `mobility_stretch`). The generator uses these labels to reduce duplicate patterns, avoid adjacent primary-pattern repeats, and balance push/pull and knee/hip work.
- **Multi-label NLP classifier**: a lightweight `TF-IDF + Logistic Regression` pipeline predicts movement patterns from exercise text. It is served in-process by FastAPI and was selected from a benchmark of 20 local, neural, and LLM configurations.
- **Human-in-the-loop administration**: a `react-admin` back office lets administrators inspect exercises, edit or verify predicted patterns, manage users, injuries, equipment, ML weight settings, and exercise metadata.
- **User-facing product flows**: registration/login with JWT, profile and workout history, exercise catalogue filters, workout generation preferences, and post-workout feedback.
- **Research-grade evaluation**: stratified gold/silver splits, enrichment ablation, bootstrap confidence intervals, latency benchmarks, and a 600-profile / 1,800-plan integration simulation with safety checks.
- **Quality engineering**: backend, frontend, research, and browser E2E tests; GitHub Actions CI workflows; Alembic migrations; reproducible data and artifact checks.

### Technology Stack

| Layer | Technologies |
| --- | --- |
| Backend | Python 3.11, FastAPI, SQLAlchemy 2, Alembic, Pydantic, PostgreSQL 17 (`pg8000`), JWT, bcrypt, pandas, NumPy, scikit-learn |
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS, MUI, react-admin, Axios |
| ML / Research | scikit-learn, LightGBM, PyTorch, Transformers, ONNX Runtime, sentence-transformers, pandas, Matplotlib |
| Testing & CI | pytest, pytest-cov, Vitest, React Testing Library, Playwright, GitHub Actions |
| Delivery | Monorepo with independent `backend/`, `frontend/`, `e2e/`, and `research/` workspaces |

---

## Architecture & Data Model

The backend loads the movement-pattern classifier once during FastAPI `lifespan`. Requests flow from the Next.js client or react-admin panel through REST endpoints into PostgreSQL, while generated workouts pass through the safety filter, recommender, and pattern-aware template engine.

![Integration architecture](docs/images/fig_integration_architecture.png)

*High-level integration of the Next.js client, react-admin, FastAPI, PostgreSQL, and the in-process movement-pattern classifier.*

The relational model separates exercise content, user profiles/constraints, workout history, feedback, and predicted movement patterns. The `exercise_movement_patterns` table stores confidence, source, model version, and verification state so administrators can audit and override model output.

![ER data model](docs/images/fig_er_data_model.png)

*Entity-relationship model for users, exercises, workout plans/history, feedback, and movement-pattern predictions.*

---

## ML Research & Evaluation

### Benchmark Summary

The full benchmark evaluates **20 configurations** across sparse text baselines, frozen sentence embeddings, fine-tuned transformer models, and LLM prompting. All models were evaluated on the held-out `gold_test` split (300 exercises); thresholds were tuned on `gold_dev` (150 exercises). The production choice follows a composite score balancing Macro-F1, CPU latency, and local autonomy:

`composite = 0.60 × Macro-F1 + 0.30 × 1 / (1 + latency_ms / 10) + 0.10 × autonomy`

| Model | Level | Macro-F1 | Example-F1 | CPU latency (single; p50, mean) | Artifact size | Composite | Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **TF-IDF + LogReg · Enriched (Text-only)** | L1 | **0.8727** | **0.8811** | **4.01 ms** (mean 4.46 ms) | 2.24 MiB | **0.8310** | **Selected for production** |
| TF-IDF + LogReg · Raw (Text-only) | L1 | 0.8429 | 0.8610 | mean 4.21 ms | 2.01 MiB | 0.8169 | Raw-text ablation |
| Frozen bge-small-en-v1.5 + MLP · Enriched (Text+Meta) | L2A | 0.8429 | 0.8783 | 34.5 ms | 1.43 MiB head | 0.6673 | Semantic baseline |
| DistilBERT · Enriched (Text-only) | L2B (Colab T4) | 0.8117 | 0.8254 | — (GPU run) | 110 MiB checkpoint | — | GPU experiment, no ONNX |
| BERT-small · Enriched (Text+Meta) → ONNX | L2B | 0.6501 | 0.6679 | 9.4 ms (mean 48.01 ms) | 115.2 MiB | 0.5418 | ONNX proof of concept |
| DeepSeek Zero-shot (LLM API) | L3 | 0.9042 | 0.9217 | ~2.97 s end-to-end* | API | 0.5435 | Teacher / upper bound |

\* LLM latency is an end-to-end harness measurement across isolated API sessions; it is not directly comparable to a local CPU microbenchmark. Few-shot prompting scored Macro-F1 0.8960 (composite 0.5386). The full 20-configuration table, confidence intervals, and per-class results are in [`research/reports/stage_04_final_comparison.md`](research/reports/stage_04_final_comparison.md) and [`research/reports/stage_04c_llm_composite_api.md`](research/reports/stage_04c_llm_composite_api.md).

![Model benchmark composite](docs/images/model_comparison_f1_composite_main.png)

*Quality versus latency and composite ranking for the main candidate models.*

### Ablation: Enrichment and Metadata

Enriching empty exercise descriptions raises the TF-IDF text-only baseline from **0.8429 to 0.8727 Macro-F1** (+0.030), while adding one-hot metadata to TF-IDF reduces test Macro-F1 (Enriched Text+Meta: 0.8206; average metadata contrast −0.038). The ablation confirms that text enrichment is useful for empty descriptions, but metadata can introduce noise for sparse lexical models.

![Ablation raw vs enriched](docs/images/ablation_raw_vs_enriched.png)

*Raw versus enriched descriptions and text-only versus text+metadata ablations.*

### Integration Simulation: 600 Profiles, 1,800 Plans

A deterministic simulation (`RANDOM_SEED = 42`) generated **1,800 plans** for **600 synthetic user profiles** across three generator variants: legacy, pattern-balanced, and pattern-balanced with preferred patterns. Comparing legacy → pattern-balanced shows:

- **−39.2%** duplicate movement patterns (rate 0.331 → 0.202);
- **−95.9%** adjacent primary-pattern duplicates (1.017 → 0.042);
- **−46.5%** push/pull imbalance (1.380 → 0.738);
- **−49.6%** knee/hip imbalance (0.450 → 0.227);
- **+40.5%** unique movement patterns per plan;
- **0 safety violations**, **100%** slot fulfillment and muscle coverage.

The preferred-pattern mode intentionally trades some balance for user preference alignment (preferred hits 3.74 → 7.40). These results measure structural plan quality, not physiological outcomes; details are in [`research/reports/stage_05_integration_report.md`](research/reports/stage_05_integration_report.md).

---

## UI Preview

The screenshots below were captured from the running application using demo accounts; they contain no personal data.

| Workout generator | Admin exercise catalogue |
| --- | --- |
| ![Workout generator](docs/images/ui_generator.png) | ![Admin exercise catalogue](docs/images/ui_admin.png) |
| Settings, preferred movement patterns, and generated plan with model confidence badges | Exercise catalogue filtered by movement pattern; tags show model predictions |

| Workout plan and cooldown | Pattern editor (admin) |
| --- | --- |
| ![Workout plan](docs/images/ui_generator_plan.png) | ![Pattern editor](docs/images/ui_admin_editor.png) |
| Full plan with movement-pattern chips, skip/rating controls, and mobility cooldown | `PatternEditor`: add or remove patterns, confirm manually, or reclassify with the model |

| Profile and workout history | Sign-in page |
| --- | --- |
| ![Profile](docs/images/ui_profile.png) | ![Sign-in page](docs/images/ui_login.png) |
| Workout history with expandable plans and skipped exercises | JWT sign-in form (`ui_register.png` for registration) |

Additional screenshots: [`ui_generator_full.png`](docs/images/ui_generator_full.png) (full generator page), [`ui_register.png`](docs/images/ui_register.png) (registration), [`ui_admin_difficulty.png`](docs/images/ui_admin_difficulty.png) (difficulty words), [`ui_admin_settings.png`](docs/images/ui_admin_settings.png) (algorithm weights).

---

## Testing & Quality

| Suite | Tests | Tooling | Coverage / scope |
| --- | ---: | --- | --- |
| Backend | **194** pytest cases | pytest, PostgreSQL, FastAPI TestClient | **90.8%** line coverage (**88.3%** with branches); CI gate ≥ 80% |
| Frontend | **40** Vitest tests | Vitest, jsdom, React Testing Library | **63.3%** line coverage; CI gate ≥ 60% |
| Research | **15** pytest tests | pytest | Metrics, thresholds, input builders, split invariants |
| E2E | **6** Playwright scenarios | Chromium in CI / Edge on Windows | Auth, generator, guest prompt, workout flow, profile guard, admin |

All four suites are present in this monorepo; CI mirrors the local commands below.

### Run Tests Locally

**Backend** (requires PostgreSQL and a `.env` or `DATABASE_URL`; integration tests create/use a separate `ai_fitness_test` database and need `CREATE DATABASE` permission):

```bash
cd backend
# activate your venv first
pip install -r requirements.txt -r requirements-dev.txt
pytest -q --cov=app --cov-branch --cov-report=term-missing
```

**Frontend**:

```bash
cd frontend
pnpm install
pnpm lint
pnpm test
pnpm test:coverage
pnpm build
```

**Research**:

```bash
pip install -r research/requirements-test.txt
python -m pytest research/tests -q
```

**E2E** (requires an `ai_fitness_e2e` database; see [`docs/TESTING_AND_CI.md`](docs/TESTING_AND_CI.md)):

```bash
cd e2e
pnpm install
pnpm test
```

**Repository integrity**:

```bash
python scripts/check_repo.py
```

### CI Workflows

| Workflow | Scope |
| --- | --- |
| Backend CI | PostgreSQL 17, 194 pytest cases, coverage ≥ 80%, Alembic migration job |
| Frontend CI | ESLint, 40 Vitest tests with coverage ≥ 60%, production build |
| Repository checks | Research tests, dataset/documentation integrity, `git diff --check` |
| E2E | PostgreSQL 17, backend/frontend startup, 6 Playwright smoke scenarios |

---

## Quick Start (Cross-Platform)

### Prerequisites

- Python **3.11+**
- Node.js **20+** and **pnpm 11+**
- PostgreSQL **17** running locally (or a reachable PostgreSQL instance)
- Git

### 1. Clone the Repository

```bash
git clone <your-repository-url> ai-fitness-platform
cd ai-fitness-platform
```

### 2. Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

Create the environment file and configure your database and JWT secret:

```bash
cp .env.example .env              # Windows: copy .env.example .env
```

`.env.example` uses a safe placeholder connection string. Create the database/user in PostgreSQL and update `DATABASE_URL` accordingly, for example:

```env
DATABASE_URL=postgresql+pg8000://user:password@localhost:5432/ai_fitness
JWT_SECRET_KEY=change-me-to-a-random-secret
CORS_ORIGINS=http://localhost:3000
```

Initialize the schema and load the exercise catalogue:

```bash
python -m alembic upgrade head
python scripts/seed_db.py
python scripts/import_csv.py
python scripts/classify_exercises.py
uvicorn app.main:app --reload --port 8000
```

The API is available at <http://localhost:8000>, with interactive docs at <http://localhost:8000/docs>. To create an administrator account:

```bash
python scripts/create_admin.py --email admin@example.com --password <your-password> --name Admin
```

### 3. Frontend Setup

Open a second terminal from the repository root:

```bash
cd frontend
pnpm install
cp .env.example .env.local        # Windows: copy .env.example .env.local
pnpm dev
```

The application runs at <http://localhost:3000>. `frontend/.env.example` points to `http://localhost:8000` by default; adjust `NEXT_PUBLIC_API_URL` if the backend runs elsewhere.

On Windows, after the backend virtual environment and frontend dependencies are installed, you can also launch both processes with `.\start_site.ps1` from the repository root.

### 4. Research Environment (Optional)

```bash
pip install -r research/requirements.txt
python -m pytest research/tests -q
```

The research workspace contains the held-out splits, key reports, figures, training/evaluation scripts, and lightweight model metadata. Large model weights, raw caches, personal database dumps, and internal thesis bundles are intentionally excluded; see [`research/ARTIFACTS_LOCAL_ONLY.md`](research/ARTIFACTS_LOCAL_ONLY.md).

---

## Repository Layout

```text
ai-fitness-platform/
├── backend/              # FastAPI API, SQLAlchemy models, Alembic migrations, ML inference, pytest suite
├── frontend/             # Next.js 16 + React 19 + react-admin client
├── e2e/                  # Playwright end-to-end tests against the real backend/PostgreSQL
├── research/             # Splits, training/evaluation scripts, reports, figures, lightweight metadata
├── docs/                 # Setup, testing/CI, backup, thesis mapping, and README images
├── scripts/              # Repository integrity checks
├── .github/workflows/    # Backend, frontend, research/repo, and E2E CI workflows
├── start_site.ps1/.bat   # Optional Windows local launcher
├── .gitignore
├── LICENSE
└── README.md
```

---

## Documentation

- [**Project Wiki**](https://github.com/Clepfeed/ai-fitness-platform/wiki) — full development story (2025 MVP → 2026 SaaS → 2026 NLP module), coursework conclusions, experiments, tests, and reproducibility.
- [`docs/QUICK_START.md`](docs/QUICK_START.md) — concise setup, verification, and troubleshooting guide.
- [`docs/TESTING_AND_CI.md`](docs/TESTING_AND_CI.md) — test suites, coverage, database preparation, and CI workflows.
- [`docs/BACKUP_AND_RESTORE.md`](docs/BACKUP_AND_RESTORE.md) — local backup/restore practices and omitted artifacts.
- [`docs/THESIS_WRITING_MAP.md`](docs/THESIS_WRITING_MAP.md) — mapping from research reports/figures to thesis chapters.
- [`research/README.md`](research/README.md) — research workspace structure and reproducible commands.
- [`research/reports/stage_04_final_comparison.md`](research/reports/stage_04_final_comparison.md) — full model benchmark and ablation.
- [`research/reports/stage_05_integration_report.md`](research/reports/stage_05_integration_report.md) — integration simulation on 600 profiles.

---

## License

The original source code in this repository is licensed under the [GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-only`). Copyright © 2026 Alexey Shamyna.

You are free to test, study, modify, and contribute to the project (including via pull requests), provided that any derivative work is distributed under the same license and its complete corresponding source code is made available, including when the work is offered to users over a network (AGPL-3.0 Section 13).

Commercial or closed-source use outside the terms of AGPL-3.0 is prohibited without separate permission from the author.
