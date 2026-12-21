import { describe, expect, it } from 'vitest';

import { legacyAdminPathToHash } from './adminRouting';

describe('legacyAdminPathToHash', () => {
    it('converts direct edit and show links to hash routes', () => {
        expect(legacyAdminPathToHash('/admin/exercises/1006')).toBe(
            '/admin#/exercises/1006',
        );
        expect(legacyAdminPathToHash('/admin/exercises/1006/show')).toBe(
            '/admin#/exercises/1006/show',
        );
        expect(legacyAdminPathToHash('/admin/difficulty-words/')).toBe(
            '/admin#/difficulty-words',
        );
    });

    it('keeps query string in the hash route', () => {
        expect(legacyAdminPathToHash('/admin/exercises/1006', '?tab=patterns')).toBe(
            '/admin#/exercises/1006?tab=patterns',
        );
    });

    it('does nothing for the admin root or existing hash routes', () => {
        expect(legacyAdminPathToHash('/admin')).toBeNull();
        expect(legacyAdminPathToHash('/admin/')).toBeNull();
        expect(legacyAdminPathToHash('/')).toBeNull();
        expect(legacyAdminPathToHash(null)).toBeNull();
        expect(
            legacyAdminPathToHash('/admin/exercises/1006', '', '#/exercises/1006'),
        ).toBeNull();
    });
});
