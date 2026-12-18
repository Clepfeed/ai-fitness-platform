import { expect, test } from '@playwright/test'

test('home page loads generator and form data', async ({ page }) => {
  await page.goto('/')

  await expect(
    page.getByRole('heading', { name: /AI Фитнес-Тренер/ }),
  ).toBeVisible()
  await expect(page.getByText('Целевые мышцы')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Chest' })).toBeVisible()
  await expect(page.locator('header').getByRole('link', { name: 'Войти' })).toBeVisible()
  await expect(
    page.locator('header').getByRole('link', { name: 'Регистрация' }),
  ).toBeVisible()
})

test('guest is prompted to log in before generating', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Chest' }).click()
  await page.getByRole('button', { name: 'Создать программу' }).click()

  await expect(
    page.getByText('Пожалуйста, авторизуйтесь для генерации тренировки'),
  ).toBeVisible()
})
