import type { BackendStatus } from './statusPresentation';

export type StartupObservation = { source: 'backend' | 'dev-compose'; status: BackendStatus };

// Compose can report a running container before its HTTP service accepts jobs.
export function watchBackendStartup(
    backendUrl: string,
    onStatus: (observation: StartupObservation | null) => void,
    requestHostState: () => void,
    development: boolean,
): () => void {
    const lifetime = new AbortController();
    const interval = 5000;
    const poll = async () => {
        const signal = AbortSignal.any([lifetime.signal, AbortSignal.timeout(interval - 500)]);
        async function read(url: string): Promise<BackendStatus | null> {
            try {
                const response = await fetch(url, { signal, cache: 'no-store' });
                if (!response.ok) return null;
                const status = await response.json() as BackendStatus;
                return typeof status?.is_ready === 'boolean' && Array.isArray(status.initialization_steps)
                    ? status : null;
            } catch {
                return null;
            }
        }

        const status = await read(`${backendUrl}/startup-status`);
        if (lifetime.signal.aborted) return;
        if (status) {
            onStatus({ source: 'backend', status });
            return;
        }
        requestHostState();
        const compose = development ? await read('/docker-status') : null;
        if (!lifetime.signal.aborted) {
            onStatus(compose ? { source: 'dev-compose', status: { ...compose, is_ready: false } } : null);
        }
    };
    void poll();
    const timer = setInterval(() => void poll(), interval);
    return () => { lifetime.abort(); clearInterval(timer); };
}
