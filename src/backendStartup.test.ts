import { afterEach, expect, it, vi } from 'vitest';
import { watchBackendStartup } from './backendStartup';
import { presentInitialization } from './statusPresentation';

afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

it('connects on the first poll after a late startup without remounting or querying dev Compose', async () => {
    vi.useFakeTimers();
    const ready = { is_ready: true, initialization_steps: [], start_time: null, ready_time: null };
    const fetcher = vi.fn().mockRejectedValueOnce(new Error('refused'))
        .mockResolvedValueOnce(new Response(null, { status: 503 }))
        .mockResolvedValueOnce(Response.json({ ...ready, is_ready: false }))
        .mockResolvedValueOnce(Response.json(ready));
    vi.stubGlobal('fetch', fetcher);
    const update = vi.fn(), ask = vi.fn();
    const stop = watchBackendStartup('http://backend', update, ask, false);
    await vi.advanceTimersByTimeAsync(15000);
    expect(update.mock.calls.map(([snapshot]) => snapshot)).toEqual([
        null, null, { source: 'backend', status: { ...ready, is_ready: false } }, { source: 'backend', status: ready },
    ]);
    expect(ask).toHaveBeenCalledTimes(2);
    expect(fetcher.mock.calls.every(([url]) => url === 'http://backend/startup-status')).toBe(true);
    expect(presentInitialization(null, undefined, 'waiting-for-docker').summary.label).toBe('Waiting for Docker');
    expect(presentInitialization(null, undefined, 'started').summary.label).toBe('Backend starting');
    expect(presentInitialization(ready, undefined, 'waiting-for-docker').summary.label).toBe('Ready');
    stop();
    await vi.advanceTimersByTimeAsync(5000);
    expect(fetcher).toHaveBeenCalledTimes(4);
});

it('keeps development Compose diagnostics without treating a started container as a ready backend', async () => {
    vi.useFakeTimers();
    const compose = { is_ready: true, initialization_steps: [{name:'Container Startup', status:'completed'}] };
    vi.stubGlobal('fetch', vi.fn().mockRejectedValueOnce(new Error('refused')).mockResolvedValueOnce(Response.json(compose)));
    const update = vi.fn();
    const stop = watchBackendStartup('/api', update, () => {}, true);
    await vi.advanceTimersByTimeAsync(0);
    expect(update).toHaveBeenCalledWith({ source: 'dev-compose', status: { ...compose, is_ready: false } });
    stop();
});
