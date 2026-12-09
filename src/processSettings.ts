export type PixelBox = { left: number; top: number; right: number; bottom: number };
export type BoxPrompt = PixelBox & { frame_index: 0 };

export type PromptMode = 'trace' | 'box' | 'text' | 'text_points';

export type ProcessSettings = {
    file_path: string;
    output_file: string;
    model_type: string;
    predictor_type: string;
    overlay_annotation_points: boolean;
    keep_centerline_component: boolean;
    max_prompt_gap: number | null;
    repair_inconsistent_frames: boolean;
    keep_unrepaired: boolean;
    input_window: { margin: number; max_growth: number; window_size: number | null } | null;
} & (
    | { prompt_mode?: 'trace'; box_prompt?: null; prompt_text?: never }
    | { prompt_mode: 'box'; box_prompt: BoxPrompt; prompt_text?: never }
    | { prompt_mode: 'text' | 'text_points'; prompt_text: string; box_prompt?: null }
);

const storageKey = 'ouroboros.autoseg.lastSettings';

// The last accepted request restores the form after a reload. An active job's
// status supplies its own settings when reconnecting to that job.
export function lastSettings(): ProcessSettings | undefined {
    try {
        const value = JSON.parse(localStorage.getItem(storageKey) ?? 'null');
        return value && typeof value.file_path === 'string' && typeof value.output_file === 'string'
            ? value : undefined;
    } catch { return undefined; }
}

export function rememberSettings(settings: ProcessSettings) {
    try { localStorage.setItem(storageKey, JSON.stringify(settings)); }
    catch { /* Storage may be disabled in the host iframe. */ }
}
