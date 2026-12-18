import { expect, test } from '@playwright/test'

import { loginAs, registerUser, uniqueEmail } from './helpers'

test('generate a workout, skip an exercise and see it in history', async ({
  page,
  request,
}) => {
  const email = uniqueEmail('workout')
  await registerUser(request, email)
  await loginAs(page, request, email, 'secret-password')

  await page.goto('/')
  await page.getByRole('button', { name: 'Chest' }).click()
  await page.getByRole('button', { name: 'Создать программу' }).click()

  await expect(page.locator('h4').first()).toBeVisible()
  await expect(page.getByText('Заминка (Растяжка)')).toBeVisible()
  await expect(page.getByText(/· \d+%/).first()).toBeVisible()

  page.on('dialog', (dialog) => dialog.accept())
  await page.getByRole('button', { name: 'Заменить (Скип)' }).first().click()

  await page.goto('/profile')
  await expect(page.getByText('Тренировка: Chest')).toBeVisible()
  await page.getByText('Посмотреть план тренировки').first().click()
  await expect(page.getByText('(Пропущено)')).toBeVisible()
})
