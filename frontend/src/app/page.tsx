'use client';
import { useState } from 'react';
import axios from 'axios';
import { Activity, Dumbbell, Clock, AlertTriangle } from 'lucide-react';
import { useEffect } from 'react';
import { API_URL } from '@/lib/api';

interface MovementPattern {
  pattern: string;
  confidence: number;
  is_verified: boolean;
}

interface WorkoutExercise {
  id: number;
  title: string;
  desc?: string;
  desc_source?: string | null;
  body_part: string;
  equipment: string;
  type: string;
  slot_type: string;
  movement_patterns?: MovementPattern[];
}

interface WorkoutPlan {
  error: boolean;
  message?: string;
  plan: WorkoutExercise[];
  cooldown: WorkoutExercise[];
}

interface PatternOption {
  id: string;
  label_ru: string;
}

const PATTERN_COLORS: Record<string, string> = {
  knee_dominant: 'bg-amber-100 text-amber-800',
  hip_dominant: 'bg-orange-100 text-orange-800',
  lunge_unilateral: 'bg-yellow-100 text-yellow-800',
  horizontal_push: 'bg-blue-100 text-blue-800',
  vertical_push: 'bg-sky-100 text-sky-800',
  horizontal_pull: 'bg-emerald-100 text-emerald-800',
  vertical_pull: 'bg-teal-100 text-teal-800',
  core_flexion_ext: 'bg-purple-100 text-purple-800',
  core_anti_movement: 'bg-fuchsia-100 text-fuchsia-800',
  rotation_spiral: 'bg-pink-100 text-pink-800',
  carry_locomotion: 'bg-lime-100 text-lime-800',
  explosive_plyometric: 'bg-red-100 text-red-800',
  mobility_stretch: 'bg-green-100 text-green-800',
  local_isolation: 'bg-slate-100 text-slate-800',
};

export default function Home() {
  const [muscles, setMuscles] = useState<string[]>([]);
  const [duration, setDuration] = useState(60);
  const [level, setLevel] = useState('Intermediate');
  const [equipment, setEquipment] = useState<string[]>([]);
  const [injuries, setInjuries] = useState<string[]>([]);
  const [preferredPatterns, setPreferredPatterns] = useState<string[]>([]);

  const [workout, setWorkout] = useState<WorkoutPlan | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const [dbMuscles, setDbMuscles] = useState<string[]>([]);
  const [dbEquip, setDbEquip] = useState<string[]>([]);
  const [dbInjuries, setDbInjuries] = useState<string[]>([]);
  const [dbPatterns, setDbPatterns] = useState<PatternOption[]>([]);
  const [formLoading, setFormLoading] = useState(true);

  useEffect(() => {
    axios.get(`${API_URL}/api/workouts/form-data`)
      .then(res => {
        setDbMuscles(res.data.muscles);
        setDbEquip(res.data.equipment);
        setDbInjuries(res.data.injuries);
        setDbPatterns(res.data.movement_patterns ?? []);
      })
      .catch(err => console.error("Ошибка загрузки списков", err))
      .finally(() => setFormLoading(false));
  }, []);

  const patternLabel = (code: string) =>
    dbPatterns.find(p => p.id === code)?.label_ru ?? code;

  const toggleSelection = (item: string, list: string[], setList: (val: string[]) => void) => {
    setList(list.includes(item) ? list.filter(i => i !== item) : [...list, item]);
  };

  const generateWorkout = async () => {
    if (muscles.length === 0) {
      setError('Выберите хотя бы одну группу мышц!');
      return;
    }
    setError('');
    setLoading(true);
    try {
      const token = localStorage.getItem('token');
      if (!token) {
        setError('Пожалуйста, авторизуйтесь для генерации тренировки');
        setLoading(false);
        return;
      }
      const res = await axios.post(`${API_URL}/api/workouts/generate`, {
        target_muscles: muscles,
        duration: duration,
        user_level_str: level,
        equipment: equipment,
        injuries: injuries,
        preferred_patterns: preferredPatterns.length > 0 ? preferredPatterns : undefined
      }, {
        headers: { Authorization: `Bearer ${token}` }
      });

      if (res.data.error) {
        setWorkout(null);
        setError(res.data.message || 'Не удалось подобрать тренировку');
      } else {
        setWorkout(res.data);
      }
    } catch (err) {
      setWorkout(null);
      const detail = axios.isAxiosError(err) ? err.response?.data?.detail : undefined;
      setError(typeof detail === 'string' ? detail : 'Ошибка соединения с сервером');
    }
    setLoading(false);
  };

  const sendFeedback = async (itemId: number, rating: number, diff?: string) => {
      try {
        await axios.post(`${API_URL}/api/workouts/feedback`, {
          workout_item_id: itemId,
          rating: rating,
          difficulty: diff
        }, {
          headers: { Authorization: `Bearer ${localStorage.getItem('token')}` }
        });
        alert(rating === -1 ? "Упражнение пропущено" : "Оценка сохранена");
      } catch (e) {
        console.error(e);
        alert("Ошибка сохранения оценки");
      }
    };

  return (
    <div className="min-h-screen bg-gray-50 px-4 py-8 text-gray-800 sm:px-6 lg:px-8">
      <div className="mx-auto max-w-[1536px] space-y-8">
        
        {/* ЗАГОЛОВОК */}
        <div className="text-center">
          <h1 className="text-4xl font-bold text-blue-600 flex items-center justify-center gap-2">
            <Activity size={36} /> AI Фитнес-Тренер
          </h1>
          <p className="text-gray-500 mt-2">Генерация персонализированных тренировок</p>
        </div>

        <div className="grid gap-8 lg:grid-cols-2 lg:items-start">
          {/* ПАНЕЛЬ НАСТРОЕК */}
          <div className="space-y-6 rounded-xl border border-gray-100 bg-white p-6 shadow-sm">
            {formLoading && (
              <p className="text-center text-sm text-gray-400">Загрузка параметров...</p>
            )}

            <div className="grid gap-6 sm:grid-cols-2">
              {/* Мышцы */}
              <div>
                <h3 className="mb-2 flex items-center gap-2 font-semibold"><Dumbbell size={18}/> Целевые мышцы</h3>
                <div className="flex flex-wrap gap-2">
                  {dbMuscles.map(m => (
                    <button key={m} onClick={() => toggleSelection(m, muscles, setMuscles)}
                      className={`px-3 py-1 text-sm rounded-full border transition-colors ${muscles.includes(m) ? 'bg-blue-600 text-white border-blue-600' : 'bg-gray-50 hover:bg-gray-100'}`}>
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              {/* Оборудование */}
              <div>
                <h3 className="font-semibold mb-2">Оборудование</h3>
                <div className="flex flex-wrap gap-2">
                  {dbEquip.map(eq => (
                    <button key={eq} onClick={() => toggleSelection(eq, equipment, setEquipment)}
                      className={`px-3 py-1 text-sm rounded-full border transition-colors ${equipment.includes(eq) ? 'bg-green-600 text-white border-green-600' : 'bg-gray-50 hover:bg-gray-100'}`}>
                      {eq}
                    </button>
                  ))}
                </div>
              </div>

              {/* Травмы */}
              <div>
                <h3 className="font-semibold mb-2 flex items-center gap-2 text-red-500"><AlertTriangle size={18}/> Ограничения</h3>
                <div className="flex flex-wrap gap-2">
                  {dbInjuries.map(inj => (
                    <button key={inj} onClick={() => toggleSelection(inj, injuries, setInjuries)}
                      className={`px-3 py-1 text-sm rounded-full border transition-colors ${injuries.includes(inj) ? 'bg-red-500 text-white border-red-500' : 'bg-gray-50 hover:bg-gray-100'}`}>
                      {inj}
                    </button>
                  ))}
                </div>
              </div>

              {/* Паттерны движения (опционально) */}
              <div className="sm:col-span-2">
                <h3 className="font-semibold mb-2">Паттерны движения (опционально)</h3>
                <p className="text-xs text-gray-400 mb-2">
                  Укажите желаемые биомеханические акценты — генератор учтёт их при подборе.
                </p>
                <div className="flex flex-wrap gap-2">
                  {dbPatterns.map(pattern => (
                    <button
                      key={pattern.id}
                      onClick={() => toggleSelection(pattern.id, preferredPatterns, setPreferredPatterns)}
                      className={`px-3 py-1 text-sm rounded-full border transition-colors ${
                        preferredPatterns.includes(pattern.id)
                          ? 'bg-purple-600 text-white border-purple-600'
                          : 'bg-gray-50 hover:bg-gray-100'
                      }`}
                    >
                      {pattern.label_ru}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Ползунки времени и уровня */}
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="font-semibold flex items-center gap-2"><Clock size={18}/> Время: {duration} мин.</label>
                <input type="range" min="30" max="120" step="30" value={duration} onChange={(e) => setDuration(Number(e.target.value))} className="w-full mt-2" />
              </div>
              <div>
                <label className="font-semibold">Уровень подготовки</label>
                <select value={level} onChange={(e) => setLevel(e.target.value)} className="w-full mt-2 p-2 border rounded-lg bg-gray-50">
                  <option value="Beginner">Новичок (Beginner)</option>
                  <option value="Intermediate">Опытный (Intermediate)</option>
                  <option value="Expert">Эксперт (Expert)</option>
                </select>
              </div>
            </div>

            <button onClick={generateWorkout} disabled={loading} className="w-full bg-blue-600 hover:bg-blue-700 text-white font-bold py-3 rounded-lg transition-colors">
              {loading ? 'Генерация...' : 'Создать программу'}
            </button>
            {error && <p className="text-red-500 text-sm text-center">{error}</p>}
          </div>

          {/* ПАНЕЛЬ РЕЗУЛЬТАТОВ */}
          <div className="rounded-xl border border-gray-100 bg-white p-6 shadow-sm">
            <h2 className="text-2xl font-bold mb-4">Ваш План Тренировки</h2>
            {!workout ? (
              <div className="h-full flex items-center justify-center text-gray-400">
                Выберите настройки и нажмите генерацию
              </div>
            ) : (
              <div className="space-y-4">
                {workout.plan.map((ex, idx) => (
                  <div key={idx} className="p-4 border rounded-lg shadow-sm flex flex-col gap-3">
                    <div className="flex justify-between items-start">
                      <div>
                        <h4 className="font-bold text-lg">{idx + 1}. {ex.title}</h4>
                        <p className="text-sm text-gray-500">{ex.body_part} • {ex.equipment} • {ex.slot_type}</p>
                      </div>
                      <span className="bg-blue-100 text-blue-800 text-xs font-semibold px-2.5 py-0.5 rounded">
                        {ex.type}
                      </span>
                    </div>

                    {/* Бейджи паттернов движения */}
                    {ex.movement_patterns && ex.movement_patterns.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {ex.movement_patterns.map(pattern => (
                          <span
                            key={pattern.pattern}
                            className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                              PATTERN_COLORS[pattern.pattern] ?? 'bg-gray-100 text-gray-700'
                            }`}
                            title={pattern.is_verified ? 'Паттерн подтверждён вручную' : 'Паттерн предсказан моделью'}
                          >
                            {patternLabel(pattern.pattern)} · {Math.round(pattern.confidence * 100)}%
                            {pattern.is_verified ? ' ✓' : ''}
                          </span>
                        ))}
                      </div>
                    )}

                    {/* Раскрывающийся блок техники */}
                    <details className="text-sm text-gray-600 border-t border-gray-100 pt-2">
                      <summary className="cursor-pointer select-none font-medium text-gray-700">
                        Техника выполнения
                      </summary>
                      <p className="mt-2 whitespace-pre-line leading-relaxed">
                        {ex.desc?.trim() || 'Описание отсутствует. Ориентируйтесь на название упражнения.'}
                      </p>
                      {ex.desc_source && ex.desc_source !== 'original' && (
                        <p className="mt-1 text-xs text-gray-400">Источник описания: {ex.desc_source}</p>
                      )}
                    </details>

                    {/* Панель кнопок (Скип и Оценка) */}
                    <div className="flex items-center gap-4 mt-2 pt-3 border-t border-gray-100">
                      <button 
                        onClick={() => sendFeedback(ex.id, -1, 'SKIPPED')}
                        className="px-3 py-1.5 text-sm font-medium bg-red-50 text-red-600 rounded-md hover:bg-red-100 transition-colors">
                        Заменить (Скип)
                      </button>
                      
                      <div className="flex items-center gap-2 ml-auto">
                        <span className="text-sm text-gray-500">Оценка (1-10):</span>
                        <select 
                          id={`rating-${ex.id}`}
                          className="p-1 border rounded bg-gray-50 text-sm"
                          defaultValue="10"
                        >
                          {[1,2,3,4,5,6,7,8,9,10].map(n => <option key={n} value={n}>{n}</option>)}
                        </select>
                        <button 
                          onClick={() => {
                            const val = (document.getElementById(`rating-${ex.id}`) as HTMLSelectElement).value;
                            sendFeedback(ex.id, parseInt(val), 'Оценено');
                          }}
                          className="px-3 py-1.5 text-sm font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors">
                          Оценить
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
                
                {workout.cooldown && workout.cooldown.length > 0 && (
                  <div className="mt-6">
                    <h3 className="font-bold text-gray-700 mb-2">Заминка (Растяжка)</h3>
                    {workout.cooldown.map((ex, idx) => (
                      <div key={`cd-${idx}`} className="p-3 bg-green-50 border border-green-100 rounded-lg text-sm mb-2">
                        <div>
                          <span className="font-semibold">{ex.title}</span> — {ex.body_part}
                        </div>
                        {ex.movement_patterns && ex.movement_patterns.length > 0 && (
                          <div className="flex flex-wrap gap-1 mt-1.5">
                            {ex.movement_patterns.map(pattern => (
                              <span
                                key={pattern.pattern}
                                className={`text-xs px-2 py-0.5 rounded-full ${
                                  PATTERN_COLORS[pattern.pattern] ?? 'bg-gray-100 text-gray-700'
                                }`}
                              >
                                {patternLabel(pattern.pattern)} · {Math.round(pattern.confidence * 100)}%
                              </span>
                            ))}
                          </div>
                        )}
                        {ex.desc?.trim() && (
                          <p className="mt-1 text-xs text-gray-500 whitespace-pre-line">{ex.desc}</p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

        </div>
      </div>
    </div>
  );
}