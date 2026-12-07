import type { PixelBox } from '../processSettings';

type Point = { x: number; y: number };
export type Size = { width: number; height: number };
export type BoxAction = 'draw' | 'move' | 'nw' | 'ne' | 'sw' | 'se';
export type Drag = { start: Point; initial: PixelBox | null; action: BoxAction };
const clamp = (n: number, max: number) => Math.max(0, Math.min(max, n));

export function nativePoint(client: Point, display: Size & { left: number; top: number }, native: Size): Point {
    return {
        x: clamp(Math.round((client.x - display.left) * native.width / display.width), native.width),
        y: clamp(Math.round((client.y - display.top) * native.height / display.height), native.height),
    };
}

export function draggedBox({ start, initial, action }: Drag, point: Point, size: Size): PixelBox {
    if (action === 'move' && initial) {
        const w = initial.right - initial.left;
        const h = initial.bottom - initial.top;
        const left = clamp(initial.left + point.x - start.x, size.width - w);
        const top = clamp(initial.top + point.y - start.y, size.height - h);
        return { left, top, right: left + w, bottom: top + h };
    }
    const anchor = initial && action !== 'draw' ? {
        x: action.endsWith('w') ? initial.right : initial.left,
        y: action.startsWith('n') ? initial.bottom : initial.top,
    } : start;
    return { left: Math.min(anchor.x, point.x), right: Math.max(anchor.x, point.x),
        top: Math.min(anchor.y, point.y), bottom: Math.max(anchor.y, point.y) };
}
