import { useCallback, useState } from 'react';
import type { Size } from '../components/boxGeometry';
import type { PixelBox, ProcessSettings, PromptMode } from '../processSettings';

type Prompt = {
    path: string;
    model: string;
    predictor: string;
    mode: PromptMode;
    concept: string;
    box: PixelBox | null;
    size: Size | null;
};

function initialPrompt(settings?: ProcessSettings): Prompt {
    return {
        path: settings?.file_path ?? '',
        model: settings?.model_type ?? 'sam3',
        predictor: settings?.predictor_type ?? 'ImagePredictor',
        mode: settings?.prompt_mode ?? 'trace',
        concept: settings?.prompt_text ?? '',
        box: settings?.box_prompt ?? null,
        size: null,
    };
}

export function usePrompt(initial?: ProcessSettings) {
    const [state, setState] = useState(() => initialPrompt(initial));
    const restore = useCallback((settings: ProcessSettings) => {
        setState(current => ({
            ...initialPrompt(settings),
            size: current.path === settings.file_path ? current.size : null,
        }));
    }, []);
    const selectInput = useCallback((path: string) => {
        setState(current => current.path === path ? current : { ...current, path, box: null, size: null });
    }, []);
    return {
        ...state,
        boxMode: state.mode === 'box' && state.predictor === 'VideoPredictor',
        restore,
        selectInput,
        selectModel: (model: string) => setState(current => model === 'polar_dp'
            ? { ...current, model, predictor: 'ImagePredictor', mode: 'trace' }
            : { ...current, model }),
        selectPredictor: (predictor: string) => setState(current => ({ ...current, predictor, mode: current.mode === 'box' ? 'trace' : current.mode })),
        setConcept: (concept: string) => setState(current => ({ ...current, concept })),
        selectMode: (mode: PromptMode) => setState(current => ({ ...current, mode })),
        setBox: (box: PixelBox | null) => setState(current => ({ ...current, box })),
        setSize: (size: Size | null) => setState(current => ({ ...current, size })),
    };
}
