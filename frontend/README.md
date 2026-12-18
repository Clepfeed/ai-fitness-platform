# AI Fitness — Frontend

Web client for AI Fitness built with Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS, MUI, and react-admin.

## Requirements

- Node.js 20+
- pnpm 11+

## Setup

1. Install dependencies:

   ```bash
   cd frontend
   pnpm install
   ```

2. Create `.env.local` from `.env.example` and point it at the backend:

   ```bash
   cp .env.example .env.local      # Windows: copy .env.example .env.local
   ```

   ```env
   NEXT_PUBLIC_API_URL=http://localhost:8000
   ```

3. Start the development server:

   ```bash
   pnpm dev
   ```

Open <http://localhost:3000>.

## Scripts

| Command | Description |
| --- | --- |
| `pnpm dev` | Development server |
| `pnpm build` | Production build |
| `pnpm start` | Run the production build |
| `pnpm lint` | ESLint checks |
| `pnpm test` | Vitest test suite (37 tests) |
| `pnpm test:coverage` | Vitest with coverage (CI threshold 60%) |
| `pnpm test:watch` | Vitest watch mode |

## Structure

```text
src/
  app/                 # App Router pages
    admin/             # react-admin panel
    login/             # login
    register/          # registration
    profile/           # workout history
  components/          # Header and admin components
  lib/api.ts           # API base URL and helpers
```

## Backend

The FastAPI backend lives in [`../backend`](../backend) and runs in this monorepo. Follow the root [`README.md`](../README.md) or [`docs/QUICK_START.md`](../docs/QUICK_START.md) for full-stack setup.
