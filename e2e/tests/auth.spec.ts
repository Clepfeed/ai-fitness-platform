import { expect, test } from '@playwright/test'

import { uniqueEmail } from './helpers'

test('register, login and see the user in the header', async ({ page }) => {
  const email = uniqueEmail('auth')

  await page.goto('/register')
  await page.getByLabel('Имя (Никнейм)').fill('E2E User')
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Пароль').fill('secret-password')
  await page.getByRole('button', { name: 'Зарегистрироваться' }).click()

  await expect(page.getByText('Успешно! Перенаправление...')).toBeVisible()
  await page.waitForURL('**/login', { timeout: 10_000 })

  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Пароль').fill('secret-password')
  await page.getByRole('button', { name: 'Войти' }).click()

  await page.waitForURL('**/')
  await expect(page.locator('header').getByText('E2E User')).toBeVisible()
})

test('profile redirects a guest to login', async ({ page }) => {
  await page.goto('/profile')
  await page.waitForURL('**/login')
  await expect(page.getByRole('heading', { name: 'Вход в аккаунт' })).toBeVisible()
})
