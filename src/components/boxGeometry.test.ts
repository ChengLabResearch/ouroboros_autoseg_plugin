import { describe, expect, it } from 'vitest';
import { nativePoint, draggedBox } from './boxGeometry';

describe('frame-zero box editor', () => {
    const size = { width: 160, height: 160 };
    const display = { left: 10, top: 20, width: 320, height: 80 };
    const first = nativePoint({ x: 122, y: 44.5 }, display, size);
    const last = nativePoint({ x: 222, y: 71.5 }, display, size);
    const box = { left: 56, top: 49, right: 106, bottom: 103 };

    it('recovers the PSD probe rectangle at different horizontal and vertical scales', () => {
        expect(draggedBox({ start: last, initial: null, action: 'draw' }, first, size)).toEqual(box);
    });

    it('preserves size on moves and resizes to native image edges', () => {
        const edge = nativePoint({ x: 400, y: -20 }, display, size);
        expect(draggedBox({ action: 'move', start: first, initial: box }, edge, size))
            .toEqual({ left: 110, top: 0, right: 160, bottom: 54 });
        expect(draggedBox({ action: 'ne', start: first, initial: box }, edge, size))
            .toEqual({ left: 56, top: 0, right: 160, bottom: 103 });
    });
});
