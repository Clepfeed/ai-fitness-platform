import { expect, test } from '@playwright/test'

import { ADMIN_EMAIL, ADMIN_PASSWORD, loginAs } from './helpers'

test('admin can open the exercise catalog', async ({ page, request }) => {
  await loginAs(page, request, ADMIN_EMAIL, ADMIN_PASSWORD)

  await page.goto('/admin')
  await expect(
    page.getByRole('menuitem', { name: 'Все упражнения' }),
  ).toBeVisible()

  await page.goto('/admin/exercises')
  await page.waitForURL('**/admin/exercises')
  await expect(page.locator('table')).toBeVisible()
  await expect(page.getByText('Название').first()).toBeVisible()
})
