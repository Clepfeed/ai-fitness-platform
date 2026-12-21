'use client';
import { useEffect, useState } from 'react';
import { usePathname, useRouter } from 'next/navigation';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import axios from 'axios';
import { API_URL } from '@/lib/api';
import { legacyAdminPathToHash } from '@/components/admin/adminRouting';

const AdminApp = dynamic(() => import('@/components/admin/AdminApp'), { ssr: false });

type AccessStatus = 'checking' | 'allowed' | 'denied';

export default function AdminPage() {
  const router = useRouter();
  const pathname = usePathname();
  const [status, setStatus] = useState<AccessStatus>('checking');

  useEffect(() => {
    const target = legacyAdminPathToHash(
      pathname,
      window.location.search,
      window.location.hash,
    );
    if (target) {
      window.location.replace(target);
    }
  }, [pathname]);

  useEffect(() => {
    const token = localStorage.getItem('token');
    if (!token) {
      router.replace('/login');
      return;
    }

    let cancelled = false;
    axios
      .get(`${API_URL}/api/users/me`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      .then((res) => {
        if (cancelled) return;
        setStatus(res.data.role === 'admin' ? 'allowed' : 'denied');
      })
      .catch(() => {
        if (cancelled) return;
        localStorage.removeItem('token');
        router.replace('/login');
      });

    return () => {
      cancelled = true;
    };
  }, [router]);

  if (status === 'denied') {
    return (
      <div className="flex h-[80vh] flex-col items-center justify-center gap-3 text-gray-600">
        <p className="text-lg font-semibold">Доступ только для администратора</p>
        <Link href="/" className="text-blue-600 hover:underline">
          Вернуться на главную
        </Link>
      </div>
    );
  }

  if (status !== 'allowed') {
    return (
      <div className="flex h-[80vh] items-center justify-center text-gray-500">
        Проверка прав доступа...
      </div>
    );
  }

  return <AdminApp />;
}
