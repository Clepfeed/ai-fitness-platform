'use client';
import { useState } from 'react';
import { useRouter } from 'next/navigation';
import axios from 'axios';
import Link from 'next/link';
import { API_URL } from '@/lib/api';

export default function RegisterPage() {
  const router = useRouter();
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [success, setSuccess] = useState(false);
  const [loading, setLoading] = useState(false);

  const handleRegister = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    
    try {
      // Отправляем JSON (как описано в Pydantic схеме UserCreate)
      await axios.post(`${API_URL}/api/users/register`, {
        name,
        email,
        password
      });
      
      setSuccess(true);
      // Если успешно, ждем 2 секунды и кидаем на логин
      setTimeout(() => {
        router.push('/login');
      }, 2000);
      
    } catch (err) {
      const detail = axios.isAxiosError(err) ? err.response?.data?.detail : undefined;
      setError(typeof detail === 'string' ? detail : 'Ошибка регистрации. Возможно, email уже занят.');
      setLoading(false);
    }
  };

  return (
    <div className="min-h-[80vh] flex items-center justify-center bg-gray-50">
      <form onSubmit={handleRegister} className="bg-white p-8 rounded-xl shadow-md w-full max-w-sm space-y-4">
        <h2 className="text-2xl font-bold text-center text-gray-800">Создать аккаунт</h2>
        
        {error && <p className="text-red-500 text-sm text-center bg-red-50 p-2 rounded">{error}</p>}
        {success && <p className="text-green-600 text-sm text-center bg-green-50 p-2 rounded">Успешно! Перенаправление...</p>}
        
        <div>
          <label htmlFor="register-name" className="block text-sm font-medium text-gray-700">Имя (Никнейм)</label>
          <input id="register-name" type="text" required value={name} onChange={e => setName(e.target.value)} 
            className="mt-1 w-full p-2 border rounded-md text-gray-700" placeholder="Иван" />
        </div>
        <div>
          <label htmlFor="register-email" className="block text-sm font-medium text-gray-700">Email</label>
          <input id="register-email" type="email" required value={email} onChange={e => setEmail(e.target.value)} 
            className="mt-1 w-full p-2 border rounded-md text-gray-700" placeholder="user@example.com" />
        </div>
        <div>
          <label htmlFor="register-password" className="block text-sm font-medium text-gray-700">Пароль</label>
          <input id="register-password" type="password" required minLength={6} value={password} onChange={e => setPassword(e.target.value)} 
            className="mt-1 w-full p-2 border rounded-md text-gray-700" placeholder="Минимум 6 символов" />
        </div>
        
        <button type="submit" disabled={success || loading} className="w-full bg-blue-600 text-white py-2 rounded-md hover:bg-blue-700 disabled:bg-blue-300 disabled:cursor-not-allowed">
          {loading ? 'Регистрация...' : 'Зарегистрироваться'}
        </button>
        <p className="text-sm text-center text-gray-600">
          Уже есть аккаунт? <Link href="/login" className="text-blue-600 hover:underline">Войти</Link>
        </p>
      </form>
    </div>
  );
}