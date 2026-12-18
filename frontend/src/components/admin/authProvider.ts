import { AuthProvider } from 'react-admin';
import { API_URL } from '@/lib/api';

export const authProvider: AuthProvider = {
    login: async ({ username, password }) => {
        const formData = new URLSearchParams();
        formData.append('username', username);
        formData.append('password', password);

        const res = await fetch(`${API_URL}/api/users/login`, {
            method: 'POST',
            body: formData,
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        });

        if (!res.ok) {
            throw new Error('Неверный email или пароль');
        }

        const data = await res.json();
        localStorage.setItem('token', data.access_token);
    },
    logout: () => {
        localStorage.removeItem('token');
        window.location.href = '/login';
        return Promise.resolve();
    },
    checkError: (error) => {
        const status = error.status;
        if (status === 401 || status === 403) {
            localStorage.removeItem('token');
            return Promise.reject();
        }
        return Promise.resolve();
    },
    checkAuth: () => {
        return localStorage.getItem('token') ? Promise.resolve() : Promise.reject();
    },
    getPermissions: () => Promise.resolve(),
};
