import { useState, useEffect, useRef } from 'react';
import styles from '../assets/styles.module.css';
import FramePreview from '../components/FramePreview';
import { usePrompt } from './usePrompt';
import OptionsPanel from '../components/OptionsPanel';
import { lastSettings, rememberSettings } from '../processSettings';
import type { ProcessSettings } from '../processSettings';
import ProgressPanel, { ErrorEntry, VolumeServerState } from '../components/ProgressPanel';
import ModelsPanel from '../components/ModelsPanel';
import { watchBackendStartup, type StartupObservation } from '../backendStartup';
import type { LocalLaunchState } from '../statusPresentation';
import { BACKEND_URL } from '../config';
import { findRunningJob } from '../jobReconnect';
import { jobFailureMessage, type JobObservation, type JobStatusRecord } from '../jobStatus';

const MAX_ERRORS = 5;
const DEDUP_WINDOW_MS = 5000;
const VOLUME_SERVER_URL = 'http://localhost:3001';

export default function SAM3Page() {
    const [jobObservation, setJobObservation] = useState<JobObservation>(null);
    const [form, setForm] = useState(() => ({ key: '', settings: lastSettings() }));
    const prompt = usePrompt(form.settings);
    const restorePrompt = prompt.restore;
    const [run, setRun] = useState(false);
    const [jobId, setJobId] = useState<string | null>(null);
    const [startup, setStartup] = useState<StartupObservation | null>(null);
    const connected = startup?.source === 'backend';
    const backendStatus = startup?.status ?? null;
    const [localLaunchState, setLocalLaunchState] = useState<LocalLaunchState | null>(null);
    const [reconnected, setReconnected] = useState(false);
    const [errors, setErrors] = useState<ErrorEntry[]>([]);
    const [volumeServer, setVolumeServer] = useState<VolumeServerState>('unchecked');
    const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
    const errorIdRef = useRef(0);
    const lastErrorRef = useRef<{ message: string; at: number } | null>(null);
    const storageKey = 'ouroboros.autoseg.jobId';

    const addError = (message: string): void => {
        const now = Date.now();
        const last = lastErrorRef.current;
        if (last && last.message === message && now - last.at < DEDUP_WINDOW_MS) return;
        lastErrorRef.current = { message, at: now };
        const id = `err-${++errorIdRef.current}`;
        setErrors((prev) => [...prev.slice(-(MAX_ERRORS - 1)), { id, message }]);
    };

    const dismissError = (id: string): void => {
        setErrors((prev) => prev.filter((e) => e.id !== id));
    };

    // Once Docker is ready, probe the volume server directly from the plugin.
    // The volume server has no /-status endpoint yet; a HEAD to the root that
    // resolves (2xx / 3xx / 404) is enough to prove it's listening.
    useEffect(() => {
        if (!connected) {
            setVolumeServer('unchecked');
            return;
        }
        let cancelled = false;
        const probe = async (): Promise<void> => {
            try {
                await fetch(VOLUME_SERVER_URL, { method: 'HEAD', mode: 'no-cors' });
                if (!cancelled) setVolumeServer('ok');
            } catch {
                if (!cancelled) setVolumeServer('unreachable');
            }
        };
        probe();
        const interval = setInterval(probe, 10000);
        return () => {
            cancelled = true;
            clearInterval(interval);
        };
    }, [connected]);

    const getStoredJobId = () => {
        try {
            return localStorage.getItem(storageKey);
        } catch {
            return null;
        }
    };

    const setStoredJobId = (id: string) => {
        try {
            localStorage.setItem(storageKey, id);
        } catch (error) {
            console.warn('Failed to persist job id in localStorage', error);
        }
    };

    const clearStoredJobId = () => {
        try {
            localStorage.removeItem(storageKey);
        } catch (error) {
            console.warn('Failed to clear job id in localStorage', error);
        }
    };

    const scheduleReconnectBannerClear = () => {
        if (reconnectTimer.current) {
            clearTimeout(reconnectTimer.current);
        }
        setReconnected(true);
        reconnectTimer.current = setTimeout(() => setReconnected(false), 6000);
    };

    useEffect(() => {
        const receive = (event: MessageEvent) => {
            if (window.parent === window || event.source !== window.parent || event.data?.type !== 'local-launch-state') return;
            const state = event.data.data?.state;
            if (state === 'waiting-for-docker' || state === 'starting' || state === 'started' || state === 'failed' || state === 'idle') {
                setLocalLaunchState(state);
            }
        };
        window.addEventListener('message', receive);
        const stop = watchBackendStartup(BACKEND_URL, setStartup, () => {
            if (window.parent !== window) window.parent.postMessage({ type: 'request-local-launch-state', data: {} }, '*');
        }, import.meta.env.DEV);
        return () => { stop(); window.removeEventListener('message', receive); };
    }, []);

    const handleRun = async (settings: ProcessSettings) => {
        setRun(true);
        setJobObservation({ kind: 'pending', model: settings.model_type });
        clearStoredJobId();
        try {
            const res = await fetch(`${BACKEND_URL}/process-stack`, {
                method:'POST', 
                headers:{'Content-Type':'application/json'}, 
                body: JSON.stringify(settings)
            });
            if (!res.ok) {
                const detail = await res.text().catch(() => '');
                addError(`Failed to start job (HTTP ${res.status})${detail ? `: ${detail.slice(0, 200)}` : ''}`);
                setRun(false);
                return;
            }
            const data = await res.json();
            if (data.job_id) {
                setJobId(data.job_id);
                setStoredJobId(data.job_id);
                rememberSettings(settings);
            } else {
                addError('Backend accepted the request but did not return a job id.');
                setRun(false);
            }
        } catch (error) {
            addError(`Failed to start job: ${error instanceof Error ? error.message : String(error)}`);
            setRun(false);
        }
    };

    useEffect(() => {
        if (!connected || run || jobId) return;

        let cancelled = false;

        const tryReconnect = async () => {
            const storedJobId = getStoredJobId();
            const restored = await findRunningJob(fetch, BACKEND_URL, storedJobId);
            if (cancelled) return;
            if (!restored) {
                if (storedJobId) clearStoredJobId();
                return;
            }
            if (restored.record.settings) {
                restorePrompt(restored.record.settings);
                setForm({ key: restored.jobId, settings: restored.record.settings });
                rememberSettings(restored.record.settings);
            }
            setJobObservation({ kind: 'status', record: restored.record });
            setJobId(restored.jobId);
            setStoredJobId(restored.jobId);
            setRun(true);
            scheduleReconnectBannerClear();
        };

        tryReconnect();
        return () => { cancelled = true; };
    }, [connected, run, jobId, restorePrompt]);

    useEffect(() => {
        let interval: ReturnType<typeof setInterval> | null = null;
        if(run && jobId) {
            interval = setInterval(async () => {
                try {
                    const res = await fetch(`${BACKEND_URL}/status/${jobId}`);
                    if(res.ok) {
                        const data: JobStatusRecord = await res.json();
                        setJobObservation({ kind: 'status', record: data });
                        if(data.status === 'completed' || data.status === 'error') {
                            if (data.status === 'error') {
                                addError(jobFailureMessage(data));
                            }
                            setRun(false);
                            setJobId(null);
                            clearStoredJobId();
                        }
                    } else if (res.status === 404) {
                        setJobObservation(previous => previous?.kind === 'missing' ? previous : {
                            kind: 'missing',
                            lastRecord: previous?.kind === 'status' ? previous.record : null,
                        });
                        addError('Job disappeared from the backend before it completed.');
                        setRun(false);
                        setJobId(null);
                        clearStoredJobId();
                    }
                } catch (error) {
                    addError(
                        `Lost contact with the backend while polling job status: ${
                            error instanceof Error ? error.message : String(error)
                        }`
                    );
                }
            }, 500);
        }
        return () => {
            if (interval) clearInterval(interval);
        };
    }, [run, jobId]);

    useEffect(() => {
        return () => {
            if (reconnectTimer.current) {
                clearTimeout(reconnectTimer.current);
            }
        };
    }, []);

    return (
        <div className={styles.pageLayout}>
            <div className={styles.centerArea}>
                <div className={styles.previewArea}>
                    <FramePreview key={prompt.path} path={prompt.path} connected={connected}
                        boxMode={prompt.boxMode} box={prompt.box} size={prompt.size}
                        onBox={prompt.setBox} onReady={prompt.setSize} disabled={run} />
                </div>
                <div className={styles.progressArea}>
                    <ProgressPanel
                        jobObservation={jobObservation}
                        isRunning={run}
                        jobId={jobId}
                        connected={connected}
                        backendStatus={backendStatus}
                        localLaunchState={connected ? null : localLaunchState}
                        reconnected={reconnected}
                        errors={errors}
                        onDismissError={dismissError}
                        volumeServer={volumeServer}
                    />
                </div>
			</div>
            <div className={styles.rightSidebar}>
                <div className={styles.optionsArea}>
                    <OptionsPanel key={form.key} initial={form.settings} prompt={prompt}
                        onSubmit={handleRun}
                        isRunning={run}
                    />
                </div>
                <div className={styles.modelsArea}>
                    <ModelsPanel connected={connected} />
                </div>
            </div>
        </div>
    );
}
