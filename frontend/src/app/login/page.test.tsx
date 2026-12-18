import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import axios from 'axios'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import LoginPage from './page'

beforeEach(() => {
  localStorage.clear()
  vi.restoreAllMocks()
  Object.defineProperty(window, 'location', {
    configurable: true,
    value: { href: '' },
  })
})

describe('LoginPage', () => {
  it('submits credentials, stores the token and redirects', async () => {
    const post = vi.spyOn(axios, 'post').mockResolvedValue({
      data: { access_token: 'jwt-token' },
    })

    render(<LoginPage />)

    fireEvent.change(screen.getByLabelText('Email'), {
      target: { value: 'user@example.com' },
    })
    fireEvent.change(screen.getByLabelText('Пароль'), {
      target: { value: 'secret-password' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Войти' }))

    await waitFor(() => expect(localStorage.getItem('token')).toBe('jwt-token'))
    expect(window.location.href).toBe('/')
    expect(post).toHaveBeenCalledWith(
      expect.stringContaining('/api/users/login'),
      expect.any(URLSearchParams),
    )
  })

  it('shows the API error detail', async () => {
    vi.spyOn(axios, 'post').mockRejectedValue({ response: { data: { detail: 'Bad login' } } })
    vi.spyOn(axios, 'isAxiosError').mockReturnValue(true)

    render(<LoginPage />)
    fireEvent.change(screen.getByLabelText('Email'), {
      target: { value: 'user@example.com' },
    })
    fireEvent.change(screen.getByLabelText('Пароль'), {
      target: { value: 'bad' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Войти' }))

    expect(await screen.findByText('Bad login')).toBeInTheDocument()
    expect(localStorage.getItem('token')).toBeNull()
  })

  it('uses a generic error for non-API failures', async () => {
    vi.spyOn(axios, 'post').mockRejectedValue(new Error('network'))
    vi.spyOn(axios, 'isAxiosError').mockReturnValue(false)

    render(<LoginPage />)
    fireEvent.change(screen.getByLabelText('Email'), {
      target: { value: 'user@example.com' },
    })
    fireEvent.change(screen.getByLabelText('Пароль'), {
      target: { value: 'bad' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Войти' }))

    expect(await screen.findByText('Ошибка авторизации')).toBeInTheDocument()
  })
})
