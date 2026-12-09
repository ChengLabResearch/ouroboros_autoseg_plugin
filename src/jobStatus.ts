import type { PresentationStatus } from './statusPresentation';

export type ProgressItem = { name: string; progress: number; };
export type JobStatusRecord = {
    settings?: import('./processSettings').ProcessSettings;
    status: string;
    steps: ProgressItem[];
    active_phase?: string;
    error?: string;
};

// The submitted method identifies the pending job until its first status arrives.
export type JobObservation =
    | { kind: 'pending'; model: string; }
    | { kind: 'status'; record: JobStatusRecord; }
    | { kind: 'missing'; lastRecord: JobStatusRecord | null; }
    | null;

const PHASE_NAMES = ['Transferring', 'Inference', 'Saving'] as const;
type JobDisplay = {
    summary: { status: PresentationStatus; label?: string; } | null;
    detail?: string;
    steps: (ProgressItem & { status: PresentationStatus; })[];
};

function phaseLabel(name: string, model?: string): string {
    return model === 'polar_dp' && name.toLowerCase() === 'inference' ? 'Segmentation' : name;
}

export function jobFailureMessage({ settings, error, active_phase }: JobStatusRecord): string {
    if (error == null) return `${phaseLabel(active_phase ?? 'Unknown', settings?.model_type)} phase failed`;
    // Keep the diagnostic text as reported. Only its backend-generated phase prefix is a label.
    return active_phase === 'inference'
        ? error.replace(/^Inference(?=: )/, name => phaseLabel(name, settings?.model_type))
        : error;
}

// Render-time display only: percentages, phase, and outcome remain response facts.
export function presentJob(observation: JobObservation, isRunning: boolean, jobId: string | null): JobDisplay {
    if (observation?.kind === 'missing') {
        return {
            summary: { status: 'unknown', label: 'Outcome unknown' },
            detail: observation.lastRecord ? 'Last reported progress.' : 'No job status was received.',
            steps: observation.lastRecord?.steps.map((step) => ({
                ...step, name: phaseLabel(step.name, observation.lastRecord?.settings?.model_type), status: 'unknown',
            })) ?? [],
        };
    }
    if (!observation || observation.kind === 'pending') {
        return isRunning ? {
            summary: { status: 'waiting', label: jobId ? 'Waiting for job status…' : 'Starting job…' },
            steps: PHASE_NAMES.map((name) => ({ name: phaseLabel(name, observation?.model), progress: 0, status: 'waiting' })),
        } : { summary: null, steps: [] };
    }

    const record = observation.record;
    const phaseName = PHASE_NAMES.find((name) => name.toLowerCase() === record.active_phase);
    const phaseIndex = record.steps.findIndex((step) => step.name === phaseName);
    const label = phaseName && phaseLabel(phaseName, record.settings?.model_type);
    const knownState = record.status === 'running' || record.status === 'error';
    const summary: JobDisplay['summary'] = record.status === 'completed'
        ? { status: 'complete' }
        : record.status === 'error'
            ? { status: 'failed', label: label ? `Failed during ${label}` : 'Failed' }
            : record.status === 'running'
                ? { status: 'running', label: label ? `Running — ${label}` : 'Running' }
                : { status: 'unknown' };

    return {
        summary,
        steps: record.steps.map((step, index) => {
            let status: PresentationStatus = 'unknown';
            if (record.status === 'completed') status = 'complete';
            else if (knownState && phaseIndex >= 0) {
                status = index < phaseIndex ? 'complete'
                    : index > phaseIndex ? 'waiting'
                        : record.status === 'error' ? 'failed' : 'running';
            }
            return { ...step, name: phaseLabel(step.name, record.settings?.model_type), status };
        }),
    };
}
