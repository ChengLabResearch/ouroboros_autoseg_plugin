import { useEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import { BACKEND_URL } from '../config';
import type { PixelBox } from '../processSettings';
import { draggedBox, nativePoint } from './boxGeometry';
import type { BoxAction, Drag, Size } from './boxGeometry';
import styles from './FramePreview.module.css';

type Props = {
    path: string;
    connected: boolean;
    boxMode: boolean;
    box: PixelBox | null;
    size: Size | null;
    onBox: (box: PixelBox | null) => void;
    onReady: (size: Size | null) => void;
    disabled: boolean;
};

export default function FramePreview({ path, connected, boxMode, box, size, onBox, onReady, disabled }: Props) {
    const [preview, setPreview] = useState('');
    const [error, setError] = useState('');
    const [attempt, retry] = useState(0);
    const image = useRef<HTMLImageElement>(null);
    const drag = useRef<(Drag & { pointer: number }) | null>(null);

    useEffect(() => {
        if (!path || !connected || preview) return;
        const controller = new AbortController();
        const load = async () => {
            try {
                const response = await fetch(`${BACKEND_URL}/box-preview`, {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ file_path: path }), signal: controller.signal,
                });
                if (!response.ok) throw new Error(await response.text() || `Preview failed (HTTP ${response.status})`);
                const blob = await response.blob();
                if (controller.signal.aborted) return;
                setError('');
                setPreview(URL.createObjectURL(blob));
            } catch (err) {
                if (!controller.signal.aborted) setError(err instanceof Error ? err.message : 'Could not load frame 0.');
            }
        };
        const delay = setTimeout(load, 400);
        return () => {
            clearTimeout(delay);
            controller.abort();
        };
    }, [path, connected, preview, attempt]);

    useEffect(() => () => {
        if (preview) URL.revokeObjectURL(preview);
    }, [preview]);

    const position = (event: PointerEvent) => {
        const img = image.current!;
        const native = size!;
        return { size: native, point: nativePoint({ x: event.clientX, y: event.clientY }, img.getBoundingClientRect(), native) };
    };
    const begin = (event: PointerEvent<HTMLDivElement>) => {
        if (!boxMode || disabled || event.button !== 0 || drag.current || !size || !image.current) return;
        const action = (event.target as HTMLElement).closest<HTMLElement>('[data-action]')?.dataset.action as BoxAction | undefined;
        const { point } = position(event);
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = { start: point, initial: box, action: action ?? 'draw', pointer: event.pointerId };
        event.preventDefault();
    };
    const update = (event: PointerEvent) => {
        if (!boxMode || disabled || drag.current?.pointer !== event.pointerId) return;
        const { size, point } = position(event);
        const next = draggedBox(drag.current, point, size);
        onBox(next.right > next.left && next.bottom > next.top ? next : null);
    };
    const end = (event: PointerEvent) => {
        update(event);
        if (drag.current?.pointer === event.pointerId) drag.current = null;
    };
    let content;
    if (!path) {
        content = <p>Select an input volume to see frame 0.</p>;
    } else if (!preview && !connected) {
        content = <p role="status">Waiting for the segmentation backend…</p>;
    } else if (error) {
        content = <div role="alert">
            {error}{' '}
            <button type="button" onClick={() => {
                setError('');
                setPreview('');
                retry(attempt + 1);
            }}>Retry preview</button>
        </div>;
    } else if (!preview) {
        content = <p role="status">Loading frame 0…</p>;
    } else {
        content = <div className={styles.frame} data-editable={boxMode && !disabled}
            style={size ? { width: `min(100cqw, ${100 * size.width / size.height}cqh)` } : undefined}
            onPointerDown={begin} onPointerMove={update} onPointerUp={end}
            onLostPointerCapture={() => { drag.current = null; }}
            onPointerCancel={() => {
                if (boxMode && drag.current) onBox(drag.current.initial);
                drag.current = null;
            }}>
            <img ref={image} src={preview} alt="Frame 0 of the selected straightened volume" draggable={false}
                onLoad={e => onReady({ width: e.currentTarget.naturalWidth, height: e.currentTarget.naturalHeight })}
                onError={() => { onReady(null); setError('Could not decode the frame preview.'); }} />
            {boxMode && box && size && <div data-action="move" className={styles.box} style={{
                left: `${100 * box.left / size.width}%`, top: `${100 * box.top / size.height}%`,
                width: `${100 * (box.right - box.left) / size.width}%`, height: `${100 * (box.bottom - box.top) / size.height}%`,
            }}>
                {(['nw', 'ne', 'sw', 'se'] as const).map(corner => <span key={corner} data-action={corner} className={styles.handle} />)}
            </div>}
        </div>;
    }

    return <section aria-label="Frame 0 preview" className={styles.preview}>
        {boxMode && <p>Draw a box on frame 0. Drag inside to move it or drag a corner to resize. Cleanup and repair use the trace.</p>}
        <div className={styles.stage}>{content}</div>
        {boxMode && <div className={styles.coordinates}>
            {box && <>
                <output>({box.left}, {box.top}) – ({box.right}, {box.bottom}) px</output>
                <button type="button" disabled={disabled} onClick={() => onBox(null)}>Clear box</button>
            </>}
        </div>}
    </section>;
}
