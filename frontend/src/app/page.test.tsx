import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import axios from 'axios'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import Home from './page'

const formData = {
  muscles: ['Chest', 'Middle Back'],
  equipment: ['Barbell', 'Dumbbell'],
  injuries: ['Knee (Колени)'],
  movement_patterns: [
    { id: 'horizontal_push', label_ru: 'Горизонтальный жим' },
    { id: 'mobility_stretch', label_ru: 'Мобильность' },
  ],
}

const workout = {
  error: false,
  plan: [
    {
      id: 1,
      title: 'Barbell Bench Press',
      desc: 'Press the bar.',
      desc_source: 'original',
      body_part: 'Chest',
      equipment: 'Barbell',
      type: 'Strength',
      slot_type: 'Базовое (Compound)',
      movement_patterns: [
        { pattern: 'horizontal_push', confidence: 0.94, is_verified: false },
      ],
    },
  ],
  cooldown: [
    {
      id: 2,
      title: 'Chest Stretch',
      desc: 'Stretch the chest.',
      desc_source: 'llm_composed',
      body_part: 'Chest',
      equipment: 'Body Only',
      type: 'Stretching',
      slot_type: 'Растяжка (Cool-down)',
      movement_patterns: [
        { pattern: 'mobility_stretch', confidence: 0.8, is_verified: true },
      ],
    },
  ],
}

function mockFormData() {
  vi.spyOn(axios, 'get').mockResolvedValue({ data: formData })
}

beforeEach(() => {
  localStorage.clear()
  vi.restoreAllMocks()
})

describe('Home generator', () => {
  it('loads form data and renders chips', async () => {
    mockFormData()
    render(<Home />)

    expect(await screen.findByRole('button', { name: 'Chest' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Barbell' })).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Knee (Колени)' }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Горизонтальный жим' }),
    ).toBeInTheDocument()
  })

  it('requires at least one muscle', async () => {
    mockFormData()
    render(<Home />)
    await screen.findByRole('button', { name: 'Chest' })

    fireEvent.click(screen.getByRole('button', { name: 'Создать программу' }))

    expect(
      screen.getByText('Выберите хотя бы одну группу мышц!'),
    ).toBeInTheDocument()
  })

  it('requires authentication before generating', async () => {
    mockFormData()
    render(<Home />)
    await screen.findByRole('button', { name: 'Chest' })

    fireEvent.click(screen.getByRole('button', { name: 'Chest' }))
    fireEvent.click(screen.getByRole('button', { name: 'Создать программу' }))

    expect(
      await screen.findByText('Пожалуйста, авторизуйтесь для генерации тренировки'),
    ).toBeInTheDocument()
  })

  it('generates a workout and renders plan, patterns and cooldown', async () => {
    mockFormData()
    const post = vi.spyOn(axios, 'post').mockResolvedValue({ data: workout })
    localStorage.setItem('token', 'jwt-token')

    render(<Home />)
    await screen.findByRole('button', { name: 'Chest' })
    fireEvent.click(screen.getByRole('button', { name: 'Chest' }))
    fireEvent.click(screen.getByRole('button', { name: 'Создать программу' }))

    expect(await screen.findByText(/Barbell Bench Press/)).toBeInTheDocument()
    expect(screen.getByText('Горизонтальный жим · 94%')).toBeInTheDocument()
    expect(screen.getByText('Заминка (Растяжка)')).toBeInTheDocument()
    expect(screen.getByText('Мобильность · 80%')).toBeInTheDocument()
    expect(screen.getByText('Press the bar.')).toBeInTheDocument()
    expect(screen.getByText('Stretch the chest.')).toBeInTheDocument()

    expect(post).toHaveBeenCalledWith(
      expect.stringContaining('/api/workouts/generate'),
      expect.objectContaining({
        target_muscles: ['Chest'],
        duration: 60,
        user_level_str: 'Intermediate',
      }),
      expect.objectContaining({
        headers: { Authorization: 'Bearer jwt-token' },
      }),
    )
  })

  it('shows API error details', async () => {
    mockFormData()
    vi.spyOn(axios, 'post').mockRejectedValue({
      response: { data: { detail: 'No exercises for this filter' } },
    })
    vi.spyOn(axios, 'isAxiosError').mockReturnValue(true)
    localStorage.setItem('token', 'jwt-token')

    render(<Home />)
    await screen.findByRole('button', { name: 'Chest' })
    fireEvent.click(screen.getByRole('button', { name: 'Chest' }))
    fireEvent.click(screen.getByRole('button', { name: 'Создать программу' }))

    expect(
      await screen.findByText('No exercises for this filter'),
    ).toBeInTheDocument()
  })

  it('sends a skip feedback and shows a confirmation', async () => {
    mockFormData()
    const post = vi.spyOn(axios, 'post').mockResolvedValue({ data: workout })
    localStorage.setItem('token', 'jwt-token')

    render(<Home />)
    await screen.findByRole('button', { name: 'Chest' })
    fireEvent.click(screen.getByRole('button', { name: 'Chest' }))
    fireEvent.click(screen.getByRole('button', { name: 'Создать программу' }))
    await screen.findByText(/Barbell Bench Press/)

    fireEvent.click(screen.getByRole('button', { name: 'Заменить (Скип)' }))

    await waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        expect.stringContaining('/api/workouts/feedback'),
        { workout_item_id: 1, rating: -1, difficulty: 'SKIPPED' },
        expect.any(Object),
      ),
    )
    expect(window.alert).toHaveBeenCalledWith('Упражнение пропущено')
  })

  it('sends a numeric rating from the select', async () => {
    mockFormData()
    const post = vi.spyOn(axios, 'post').mockResolvedValue({ data: workout })
    localStorage.setItem('token', 'jwt-token')

    render(<Home />)
    await screen.findByRole('button', { name: 'Chest' })
    fireEvent.click(screen.getByRole('button', { name: 'Chest' }))
    fireEvent.click(screen.getByRole('button', { name: 'Создать программу' }))
    await screen.findByText(/Barbell Bench Press/)

    const rating = document.getElementById('rating-1') as HTMLSelectElement
    fireEvent.change(rating, { target: { value: '8' } })
    fireEvent.click(screen.getByRole('button', { name: 'Оценить' }))

    await waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        expect.stringContaining('/api/workouts/feedback'),
        { workout_item_id: 1, rating: 8, difficulty: 'Оценено' },
        expect.any(Object),
      ),
    )
    expect(window.alert).toHaveBeenCalledWith('Оценка сохранена')
  })
})
