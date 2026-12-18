import { afterEach, describe, expect, it, vi } from 'vitest'

describe('API_URL', () => {
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.resetModules()
  })

  it('uses NEXT_PUBLIC_API_URL when set', async () => {
    vi.stubEnv('NEXT_PUBLIC_API_URL', 'https://api.example.com')
    vi.resetModules()
    const { API_URL } = await import('./api')
    expect(API_URL).toBe('https://api.example.com')
  })

  it('falls back to localhost', async () => {
    delete process.env.NEXT_PUBLIC_API_URL
    vi.resetModules()
    const { API_URL } = await import('./api')
    expect(API_URL).toBe('http://localhost:8000')
  })
})
