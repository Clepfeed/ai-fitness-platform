'use client';
import { useState } from 'react';
import axios from 'axios';
import Link from 'next/link';
import { API_URL } from '@/lib/api';

export default function LoginPage() {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const formData = new URLSearchParams();
      formData.append('username', email);
      formData.append('password', password);

      const res = await axios.post(`${API_URL}/api/users/login`, formData);
      localStorage.setItem('token', res.data.access_token);
      window.location.href = '/';
    } catch (err) {
      const detail = axios.isAxiosError(err) ? err.response?.data?.detail : undefined;
      setError(typeof detail === 'string' ? detail : 'Ошибка авторизации');
      setLoading(false);
    }
  };

  return (
    <div className="min-h-[80vh] flex items-center justify-center bg-gray-50">
      <form onSubmit={handleLogin} className="bg-white p-8 rounded-xl shadow-md w-full max-w-sm space-y-4">
        <h2 className="text-2xl font-bold text-center text-gray-800">Вход в аккаунт</h2>
        {error && <p className="text-red-500 text-sm text-center bg-red-50 p-2 rounded">{error}</p>}
        
        <div>
          <label htmlFor="login-email" className="block text-sm font-medium text-gray-700">Email</label>
          <input id="login-email" type="email" required value={email} onChange={e => setEmail(e.target.value)} 
            className="mt-1 w-full p-2 border rounded-md text-gray-700" />
        </div>
        <div>
          <label htmlFor="login-password" className="block text-sm font-medium text-gray-700">Пароль</label>
          <input id="login-password" type="password" required value={password} onChange={e => setPassword(e.target.value)} 
            className="mt-1 w-full p-2 border rounded-md text-gray-700" />
        </div>
        
        <button type="submit" disabled={loading} className="w-full bg-blue-600 text-white py-2 rounded-md hover:bg-blue-700 disabled:bg-blue-300 disabled:cursor-not-allowed">
          {loading ? 'Вход...' : 'Войти'}
        </button>
        <p className="text-sm text-center text-gray-600">
          Нет аккаунта? <Link href="/register" className="text-blue-600 hover:underline">Зарегистрироваться</Link>
        </p>
      </form>
    </div>
  );
}