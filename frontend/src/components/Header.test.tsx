import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import axios from 'axios'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { routerMock } = vi.hoisted(() => ({
  routerMock: { push: vi.fn(), replace: vi.fn(), prefetch: vi.fn(), back: vi.fn() },
}))

vi.mock('next/navigation', () => ({
  useRouter: () => routerMock,
}))

import Header from './Header'

beforeEach(() => {
  localStorage.clear()
  routerMock.push.mockReset()
  vi.restoreAllMocks()
})

describe('Header', () => {
  it('shows guest links without a token', () => {
    render(<Header />)

    expect(screen.getByText('Генератор')).toBeInTheDocument()
    expect(screen.getByText('Войти')).toBeInTheDocument()
    expect(screen.getByText('Регистрация')).toBeInTheDocument()
    expect(screen.queryByText('Выйти')).not.toBeInTheDocument()
  })

  it('loads the user name and shows the admin link for admins', async () => {
    localStorage.setItem('token', 'jwt-token')
    vi.spyOn(axios, 'get').mockResolvedValue({
      data: { name: 'Alice', role: 'admin' },
    })

    render(<Header />)

    expect(await screen.findByText('Alice')).toBeInTheDocument()
    expect(screen.getByText('Админ-Панель')).toBeInTheDocument()
    expect(axios.get).toHaveBeenCalledWith(
      expect.stringContaining('/api/users/me'),
      expect.objectContaining({
        headers: { Authorization: 'Bearer jwt-token' },
      }),
    )
  })

  it('logs out when /me fails', async () => {
    localStorage.setItem('token', 'jwt-token')
    vi.spyOn(axios, 'get').mockRejectedValue(new Error('unauthorized'))

    render(<Header />)

    await waitFor(() => expect(routerMock.push).toHaveBeenCalledWith('/login'))
    expect(localStorage.getItem('token')).toBeNull()
  })

  it('clears the token and redirects on logout', async () => {
    localStorage.setItem('token', 'jwt-token')
    vi.spyOn(axios, 'get').mockResolvedValue({
      data: { name: 'Alice', role: 'user' },
    })

    render(<Header />)
    await screen.findByText('Alice')

    await userEvent.click(screen.getByText('Выйти'))

    expect(localStorage.getItem('token')).toBeNull()
    expect(routerMock.push).toHaveBeenCalledWith('/login')
  })
})
