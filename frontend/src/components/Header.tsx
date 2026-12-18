'use client';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useCallback, useEffect, useState } from 'react';
import axios from 'axios';
import { Activity, User, LogOut } from 'lucide-react';
import { API_URL } from '@/lib/api';

export default function Header() {
  const router = useRouter();
  const [isAuth, setIsAuth] = useState(false);
  const [userName, setUserName] = useState('');
  const [role, setRole] = useState('');

  const handleLogout = useCallback(() => {
    localStorage.removeItem('token');
    setIsAuth(false);
    setUserName('');
    setRole('');
    router.push('/login');
  }, [router]);

  useEffect(() => {
    const token = localStorage.getItem('token');
    if (!token) return;

    let cancelled = false;
    axios
      .get(`${API_URL}/api/users/me`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      .then((res) => {
        if (cancelled) return;
        setUserName(res.data.name);
        setRole(res.data.role);
        setIsAuth(true);
      })
      .catch(() => {
        if (!cancelled) handleLogout();
      });

    return () => {
      cancelled = true;
    };
  }, [handleLogout]);

  return (
    <header className="bg-white shadow-sm border-b border-gray-200">
      <div className="max-w-[1536px] mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <Link href="/" className="flex items-center gap-2 text-xl font-bold text-blue-600">
          <Activity size={28} />
          <span>AI Fitness</span>
        </Link>

        <nav className="flex items-center gap-6 text-sm font-medium text-gray-600">
          <Link href="/" className="hover:text-blue-600">Генератор</Link>
          {role === 'admin' && (
            <Link href="/admin" className="hover:text-blue-600">Админ-Панель</Link>
          )}

          {isAuth ? (
            <div className="flex items-center gap-4 border-l pl-6">
              <Link href="/profile" className="flex items-center gap-2 hover:text-blue-600 font-bold">
                <User size={18}/> {userName || 'Загрузка...'}
              </Link>
              <button onClick={handleLogout} className="text-red-500 flex items-center gap-1 hover:text-red-600">
                <LogOut size={18}/> Выйти
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-4 border-l pl-6">
              <Link href="/login" className="hover:text-blue-600">Войти</Link>
              <Link href="/register" className="bg-blue-600 text-white px-4 py-2 rounded-lg hover:bg-blue-700">Регистрация</Link>
            </div>
          )}
        </nav>
      </div>
    </header>
  );
}
