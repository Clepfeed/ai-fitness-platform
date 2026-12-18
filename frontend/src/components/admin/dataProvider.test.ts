import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { dataProvider, httpClient } from './dataProvider'

const fetchMock = vi.fn()

function jsonResponse(payload: unknown, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: { 'Content-Type': 'application/json', ...headers },
  })
}

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock)
  fetchMock.mockReset()
  localStorage.clear()
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('httpClient', () => {
  it('adds Accept and Authorization headers', async () => {
    localStorage.setItem('token', 'jwt-token')
    fetchMock.mockResolvedValue(jsonResponse({}))

    await httpClient('http://localhost:8000/api/admin/users')

    const [url, options] = fetchMock.mock.calls[0]
    expect(url).toBe('http://localhost:8000/api/admin/users')
    const headers = options.headers as Headers
    expect(headers.get('Accept')).toBe('application/json')
    expect(headers.get('Authorization')).toBe('Bearer jwt-token')
  })

  it('does not add Authorization without a token', async () => {
    fetchMock.mockResolvedValue(jsonResponse({}))

    await httpClient('http://localhost:8000/api/admin/users')

    const headers = fetchMock.mock.calls[0][1].headers as Headers
    expect(headers.has('Authorization')).toBe(false)
  })

  it('preserves custom headers', async () => {
    fetchMock.mockResolvedValue(jsonResponse({}))

    await httpClient('http://localhost:8000/api/admin/users', {
      headers: new Headers({ 'X-Custom': 'yes' }),
    })

    const headers = fetchMock.mock.calls[0][1].headers as Headers
    expect(headers.get('X-Custom')).toBe('yes')
    expect(headers.get('Accept')).toBe('application/json')
  })
})

describe('dataProvider', () => {
  it('getList sends range, sort and filter and parses Content-Range', async () => {
    fetchMock.mockResolvedValue(
      jsonResponse([{ id: 1 }, { id: 2 }], { 'Content-Range': 'exercises 0-1/42' }),
    )

    const result = await dataProvider.getList('exercises', {
      pagination: { page: 1, perPage: 2 },
      sort: { field: 'title', order: 'ASC' },
      filter: { q: 'bench' },
    })

    expect(result.data).toHaveLength(2)
    expect(result.total).toBe(42)

    const [url] = fetchMock.mock.calls[0]
    expect(url).toContain('/api/admin/exercises?')
    expect(url).toContain('range=%5B0%2C1%5D')
    expect(url).toContain('sort=%5B%22title%22%2C%22ASC%22%5D')
    expect(url).toContain('filter=%7B%22q%22%3A%22bench%22%7D')
  })

  it('getOne requests a single record', async () => {
    fetchMock.mockResolvedValue(jsonResponse({ id: 7 }))

    const result = await dataProvider.getOne('users', { id: 7 })

    expect(result.data).toEqual({ id: 7 })
    expect(fetchMock.mock.calls[0][0]).toContain('/api/admin/users/7')
  })

  it('create, update and delete use the expected methods', async () => {
    fetchMock.mockImplementation(async () => jsonResponse({ id: 1 }))

    await dataProvider.create('injuries', { data: { name: 'Knee' } })
    await dataProvider.update('injuries', { id: 1, data: { name: 'Spine' } })
    await dataProvider.delete('injuries', { id: 1 })

    expect(fetchMock.mock.calls[0][1].method).toBe('POST')
    expect(fetchMock.mock.calls[1][1].method).toBe('PUT')
    expect(fetchMock.mock.calls[2][1].method).toBe('DELETE')
  })
})
