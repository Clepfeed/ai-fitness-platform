import { act, fireEvent, render, screen } from '@testing-library/react'
import axios from 'axios'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { routerMock } = vi.hoisted(() => ({
  routerMock: { push: vi.fn(), replace: vi.fn() },
}))

vi.mock('next/navigation', () => ({
  useRouter: () => routerMock,
}))

import RegisterPage from './page'

beforeEach(() => {
  vi.restoreAllMocks()
  routerMock.push.mockReset()
  vi.useRealTimers()
})

describe('RegisterPage', () => {
  it('registers a user and redirects to login after a delay', async () => {
    vi.useFakeTimers()
    const post = vi.spyOn(axios, 'post').mockResolvedValue({ data: { id: 1 } })

    render(<RegisterPage />)
    fireEvent.change(screen.getByLabelText('Имя (Никнейм)'), {
      target: { value: 'Alice' },
    })
    fireEvent.change(screen.getByLabelText('Email'), {
      target: { value: 'alice@example.com' },
    })
    fireEvent.change(screen.getByLabelText('Пароль'), {
      target: { value: 'secret-password' },
    })

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Зарегистрироваться' }))
    })

    expect(post).toHaveBeenCalledWith(expect.stringContaining('/api/users/register'), {
      name: 'Alice',
      email: 'alice@example.com',
      password: 'secret-password',
    })
    expect(screen.getByText('Успешно! Перенаправление...')).toBeInTheDocument()

    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(routerMock.push).toHaveBeenCalledWith('/login')
  })

  it('shows the API error detail', async () => {
    vi.spyOn(axios, 'post').mockRejectedValue({
      response: { data: { detail: 'Email already exists' } },
    })
    vi.spyOn(axios, 'isAxiosError').mockReturnValue(true)

    render(<RegisterPage />)
    fireEvent.change(screen.getByLabelText('Имя (Никнейм)'), {
      target: { value: 'Alice' },
    })
    fireEvent.change(screen.getByLabelText('Email'), {
      target: { value: 'alice@example.com' },
    })
    fireEvent.change(screen.getByLabelText('Пароль'), {
      target: { value: 'secret-password' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Зарегистрироваться' }))

    expect(await screen.findByText('Email already exists')).toBeInTheDocument()
    expect(routerMock.push).not.toHaveBeenCalled()
  })

  it('uses a generic error for non-API failures', async () => {
    vi.spyOn(axios, 'post').mockRejectedValue(new Error('network'))
    vi.spyOn(axios, 'isAxiosError').mockReturnValue(false)

    render(<RegisterPage />)
    fireEvent.change(screen.getByLabelText('Имя (Никнейм)'), {
      target: { value: 'Alice' },
    })
    fireEvent.change(screen.getByLabelText('Email'), {
      target: { value: 'alice@example.com' },
    })
    fireEvent.change(screen.getByLabelText('Пароль'), {
      target: { value: 'secret-password' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Зарегистрироваться' }))

    expect(
      await screen.findByText('Ошибка регистрации. Возможно, email уже занят.'),
    ).toBeInTheDocument()
  })
})
