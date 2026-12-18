import { APIRequestContext, Page, expect } from '@playwright/test'

export const API_URL = process.env.E2E_API_URL ?? 'http://127.0.0.1:8000'

export function uniqueEmail(prefix = 'e2e'): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}@example.com`
}

export async function registerUser(
  request: APIRequestContext,
  email: string,
  password = 'secret-password',
  name = 'E2E User',
): Promise<void> {
  const response = await request.post(`${API_URL}/api/users/register`, {
    data: { name, email, password },
  })
  expect(response.ok(), await response.text()).toBeTruthy()
}

export async function loginToken(
  request: APIRequestContext,
  email: string,
  password: string,
): Promise<string> {
  const response = await request.post(`${API_URL}/api/users/login`, {
    form: { username: email, password },
  })
  expect(response.ok(), await response.text()).toBeTruthy()
  const payload = await response.json()
  return payload.access_token
}

export async function loginAs(
  page: Page,
  request: APIRequestContext,
  email: string,
  password: string,
): Promise<void> {
  const token = await loginToken(request, email, password)
  await page.addInitScript((value) => {
    localStorage.setItem('token', value)
  }, token)
}

export const ADMIN_EMAIL = process.env.E2E_ADMIN_EMAIL ?? 'admin@example.com'
export const ADMIN_PASSWORD = process.env.E2E_ADMIN_PASSWORD ?? 'admin-password'
