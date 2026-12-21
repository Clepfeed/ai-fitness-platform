const ADMIN_PREFIX = '/admin/';

/**
 * react-admin использует hash-маршрутизацию. Прямые ссылки вида
 * /admin/exercises/1006 (без hash) нужно перевести в /admin#/exercises/1006,
 * иначе откроется только список ресурса.
 */
export function legacyAdminPathToHash(
    pathname: string | null,
    search = '',
    hash = '',
): string | null {
    if (!pathname || !pathname.startsWith(ADMIN_PREFIX)) {
        return null;
    }
    if (hash && hash !== '#') {
        return null;
    }
    const rest = pathname.slice(ADMIN_PREFIX.length).replace(/^\/+|\/+$/g, '');
    if (!rest) {
        return null;
    }
    return `/admin#/${rest}${search}`;
}
