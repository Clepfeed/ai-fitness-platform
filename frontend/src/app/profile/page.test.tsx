import { render, screen, waitFor } from '@testing-library/react'
import axios from 'axios'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { routerMock } = vi.hoisted(() => ({
  routerMock: { push: vi.fn(), replace: vi.fn() },
}))

vi.mock('next/navigation', () => ({
  useRouter: () => routerMock,
}))

import ProfilePage from './page'

const historyItem = {
  id: 1,
  date: '2026-12-13T10:00:00',
  duration: 60,
  muscles: ['Chest'],
  level: 'Intermediate',
  exercises_count: 2,
  exercises: [
    { title: 'Bench Press', skipped: false },
    { title: 'Skipped Fly', skipped: true },
  ],
}

beforeEach(() => {
  localStorage.clear()
  routerMock.replace.mockReset()
  vi.restoreAllMocks()
})

describe('ProfilePage', () => {
  it('redirects to login without a token', () => {
    render(<ProfilePage />)
    expect(routerMock.replace).toHaveBeenCalledWith('/login')
  })

  it('shows an empty state when there is no history', async () => {
    localStorage.setItem('token', 'jwt-token')
    vi.spyOn(axios, 'get').mockResolvedValue({ data: [] })

    render(<ProfilePage />)

    expect(
      await screen.findByText('Вы еще не сгенерировали ни одной тренировки.'),
    ).toBeInTheDocument()
  })

  it('renders workout history and marks skipped exercises', async () => {
    localStorage.setItem('token', 'jwt-token')
    vi.spyOn(axios, 'get').mockResolvedValue({ data: [historyItem] })

    render(<ProfilePage />)

    expect(await screen.findByText('Тренировка: Chest')).toBeInTheDocument()
    expect(screen.getByText('60 мин')).toBeInTheDocument()
    expect(screen.getByText('2 упр.')).toBeInTheDocument()
    expect(screen.getByText('Уровень: Intermediate')).toBeInTheDocument()

    const skipped = screen.getByText(/Skipped Fly/)
    expect(skipped).toHaveClass('line-through')
    expect(screen.getByText('(Пропущено)')).toBeInTheDocument()
  })

  it('clears the token and redirects on 401', async () => {
    localStorage.setItem('token', 'jwt-token')
    vi.spyOn(axios, 'get').mockRejectedValue({ response: { status: 401 } })
    vi.spyOn(axios, 'isAxiosError').mockReturnValue(true)

    render(<ProfilePage />)

    await waitFor(() => expect(routerMock.replace).toHaveBeenCalledWith('/login'))
    expect(localStorage.getItem('token')).toBeNull()
  })

  it('shows a generic error for other failures', async () => {
    localStorage.setItem('token', 'jwt-token')
    vi.spyOn(axios, 'get').mockRejectedValue({ response: { status: 500 } })
    vi.spyOn(axios, 'isAxiosError').mockReturnValue(true)

    render(<ProfilePage />)

    expect(
      await screen.findByText('Не удалось загрузить историю тренировок'),
    ).toBeInTheDocument()
  })
})
