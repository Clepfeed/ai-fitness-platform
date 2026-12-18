import { fetchUtils } from 'react-admin';
import simpleRestProvider from 'ra-data-simple-rest';
import { API_URL } from '@/lib/api';

type FetchOptions = NonNullable<Parameters<typeof fetchUtils.fetchJson>[1]>;

export const httpClient = (url: string, options: FetchOptions = {}) => {
    const headers = new Headers(options.headers ?? { Accept: 'application/json' });
    if (!headers.has('Accept')) {
        headers.set('Accept', 'application/json');
    }
    const token = localStorage.getItem('token');
    if (token) {
        headers.set('Authorization', `Bearer ${token}`);
    }
    return fetchUtils.fetchJson(url, { ...options, headers });
};

export const dataProvider = simpleRestProvider(`${API_URL}/api/admin`, httpClient);
