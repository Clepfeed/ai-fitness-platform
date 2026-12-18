import fs from 'node:fs'
import path from 'node:path'

import { defineConfig, devices } from '@playwright/test'

const rootDir = path.resolve(__dirname, '..')
const backendDir = path.join(rootDir, 'backend')
const frontendDir = path.join(rootDir, 'frontend')

function readDatabaseUrl(): string {
  const explicit = process.env.E2E_DATABASE_URL
  if (explicit) return explicit

  const envFile = path.join(backendDir, '.env')
  if (fs.existsSync(envFile)) {
    const line = fs
      .readFileSync(envFile, 'utf8')
      .split(/\r?\n/)
      .find((item) => item.trim().startsWith('DATABASE_URL='))
    if (line) {
      const base = line.split('=', 2)[1].trim()
      return base.replace(/\/[^/?]+(\?|$)/, '/ai_fitness_e2e$1')
    }
  }

  throw new Error(
    'E2E_DATABASE_URL не задан и DATABASE_URL не найден в backend/.env',
  )
}

const databaseUrl = readDatabaseUrl()
const python =
  process.env.E2E_PYTHON ??
  (process.platform === 'win32' ? 'venv\\Scripts\\python.exe' : 'venv/bin/python')

export default defineConfig({
  testDir: './tests',
  fullyParallel: false,
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: process.env.CI ? [['github'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: 'http://127.0.0.1:3000',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'off',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        // На Windows локально используем установленный Edge, чтобы не
        // скачивать 300+ МБ Chromium. В CI Linux ставится обычный Chromium.
        channel: process.platform === 'win32' ? 'msedge' : undefined,
      },
    },
  ],
  webServer: [
    {
      command: `${python} -m uvicorn app.main:app --host 127.0.0.1 --port 8000`,
      cwd: backendDir,
      url: 'http://127.0.0.1:8000/',
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
      env: {
        DATABASE_URL: databaseUrl,
        JWT_SECRET_KEY: 'e2e-secret',
        CORS_ORIGINS: 'http://127.0.0.1:3000,http://localhost:3000',
      },
    },
    {
      command: 'pnpm exec next dev -H 127.0.0.1 -p 3000',
      cwd: frontendDir,
      url: 'http://127.0.0.1:3000',
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
      env: {
        NEXT_PUBLIC_API_URL: 'http://127.0.0.1:8000',
      },
    },
  ],
})
