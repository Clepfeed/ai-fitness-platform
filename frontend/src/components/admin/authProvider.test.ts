import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { authProvider } from './authProvider'

const fetchMock = vi.fn()

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock)
  fetchMock.mockReset()
  localStorage.clear()
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('authProvider.login', () => {
  it('sends form data and stores the token', async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({ access_token: 'jwt-token' }),
    })

    await authProvider.login!({ username: 'user@example.com', password: 'secret' })

    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, options] = fetchMock.mock.calls[0]
    expect(url).toContain('/api/users/login')
    expect(options.method).toBe('POST')
    expect(options.headers['Content-Type']).toBe('application/x-www-form-urlencoded')
    expect(String(options.body)).toContain('username=user%40example.com')
    expect(localStorage.getItem('token')).toBe('jwt-token')
  })

  it('throws a readable error on invalid credentials', async () => {
    fetchMock.mockResolvedValue({ ok: false, json: async () => ({}) })

    await expect(
      authProvider.login!({ username: 'user@example.com', password: 'bad' }),
    ).rejects.toThrow('Неверный email или пароль')
    expect(localStorage.getItem('token')).toBeNull()
  })
})

describe('authProvider session checks', () => {
  it('checkAuth resolves with a token and rejects without one', async () => {
    await expect(authProvider.checkAuth!({})).rejects.toBeUndefined()

    localStorage.setItem('token', 'jwt-token')
    await expect(authProvider.checkAuth!({})).resolves.toBeUndefined()
  })

  it('checkError clears the token on 401 and 403', async () => {
    for (const status of [401, 403]) {
      localStorage.setItem('token', 'jwt-token')
      await expect(authProvider.checkError!({ status })).rejects.toBeUndefined()
      expect(localStorage.getItem('token')).toBeNull()
    }
  })

  it('checkError keeps the token on other statuses', async () => {
    localStorage.setItem('token', 'jwt-token')
    await expect(authProvider.checkError!({ status: 500 })).resolves.toBeUndefined()
    expect(localStorage.getItem('token')).toBe('jwt-token')
  })

  it('getPermissions resolves', async () => {
    await expect(authProvider.getPermissions!({})).resolves.toBeUndefined()
  })
})

describe('authProvider.logout', () => {
  it('removes the token and redirects to login', async () => {
    localStorage.setItem('token', 'jwt-token')
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: { href: '' },
    })

    await authProvider.logout!({})

    expect(localStorage.getItem('token')).toBeNull()
    expect(window.location.href).toBe('/login')
  })
})
