'use client';
import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import axios from 'axios';
import { Calendar, Clock, Dumbbell } from 'lucide-react';
import { API_URL } from '@/lib/api';

interface HistoryExercise {
  title: string;
  skipped: boolean;
}

interface WorkoutHistoryItem {
  id: number;
  date: string;
  duration: number;
  muscles: string[];
  level: string;
  exercises_count: number;
  exercises: HistoryExercise[];
}

export default function ProfilePage() {
  const router = useRouter();
  const [history, setHistory] = useState<WorkoutHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const token = localStorage.getItem('token');
    if (!token) {
      router.replace('/login');
      return;
    }

    const fetchHistory = async () => {
      try {
        const res = await axios.get(`${API_URL}/api/workouts/history`, {
          headers: { Authorization: `Bearer ${token}` }
        });
        setHistory(res.data);
      } catch (err) {
        if (axios.isAxiosError(err) && err.response?.status === 401) {
          localStorage.removeItem('token');
          router.replace('/login');
          return;
        }
        setError('Не удалось загрузить историю тренировок');
      }
      setLoading(false);
    };
    fetchHistory();
  }, [router]);

  return (
    <div className="min-h-screen bg-gray-50 p-8 text-gray-800">
      <div className="max-w-4xl mx-auto bg-white p-8 rounded-xl shadow-sm border border-gray-100">
        <h1 className="text-3xl font-bold mb-6 text-blue-600">Мой профиль</h1>
        
        <h2 className="text-xl font-bold mb-4 border-b pb-2">История тренировок</h2>
        
        {error && <p className="text-red-500 text-sm bg-red-50 p-2 rounded mb-4">{error}</p>}

        {loading ? <p>Загрузка...</p> : history.length === 0 ? (
          <p className="text-gray-500">Вы еще не сгенерировали ни одной тренировки.</p>
        ) : (
          <div className="space-y-4">
            {history.map((hw) => (
              <div key={hw.id} className="p-4 border rounded-lg hover:shadow-md transition-shadow bg-gray-50 flex items-center justify-between">
                <div>
                  <div className="flex items-center gap-2 text-sm text-gray-500 mb-1">
                    <Calendar size={16}/> 
                    {new Date(hw.date).toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' })}
                  </div>
                  <div className="font-bold text-lg">Тренировка: {hw.muscles.join(', ')}</div>
                </div>
                
                <div className="flex gap-4 text-sm font-medium">
                    {/* Плашка 1 */}
                    <div className="flex items-center gap-1 bg-white px-3 py-1 rounded border">
                        <Clock size={16} className="text-blue-500" /> {hw.duration} мин
                    </div>
                    
                    {/* Плашка 2 */}
                    <div className="flex items-center gap-1 bg-white px-3 py-1 rounded border">
                        <Dumbbell size={16} className="text-green-500" /> {hw.exercises_count} упр.
                    </div>
                    
                    {/* Плашка 3 */}
                    <div className="flex items-center gap-1 bg-white px-3 py-1 rounded border text-gray-600">
                        Уровень: {hw.level}
                    </div>

                    {/* ВЫПАДАЮЩИЙ СПИСОК */}
                    <details className="relative group">
                        <summary className="flex items-center gap-1 bg-white px-3 py-1 rounded border font-semibold cursor-pointer text-blue-600 hover:text-blue-800 list-none [&::-webkit-details-marker]:hidden select-none">
                        Посмотреть план тренировки
                        </summary>

                        <div className="absolute left-0 top-full mt-2 w-max min-w-[280px] bg-white rounded p-3 text-sm border border-gray-200 shadow-lg z-10">
                            <ul className="space-y-2 list-decimal pl-5">
                                {hw.exercises.map((ex, i) => (
                                <li key={i} className={ex.skipped ? 'text-gray-400 line-through' : 'text-gray-700 font-medium'}>
                                    {ex.title} {ex.skipped && <span className="text-red-400 text-xs ml-2">(Пропущено)</span>}
                                </li>
                                ))}
                            </ul>
                        </div>
                    </details>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}