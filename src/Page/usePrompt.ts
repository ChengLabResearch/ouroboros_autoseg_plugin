import { useCallback, useState } from 'react';
import type { Size } from '../components/boxGeometry';
import type { PixelBox, ProcessSettings } from '../processSettings';

type Prompt = {
    path: string;
    predictor: string;
    mode: 'trace' | 'box';
    box: PixelBox | null;
    size: Size | null;
};

function initialPrompt(settings?: ProcessSettings): Prompt {
    return {
        path: settings?.file_path ?? '',
        predictor: settings?.predictor_type ?? 'ImagePredictor',
        mode: settings?.prompt_mode ?? 'trace',
        box: settings?.box_prompt ?? null,
        size: null,
    };
}

export function usePrompt(initial?: ProcessSettings) {
    const [state, setState] = useState(() => initialPrompt(initial));
    const restore = useCallback((settings: ProcessSettings) => setState(initialPrompt(settings)), []);
    const selectInput = useCallback((path: string) => {
        setState(current => current.path === path ? current : { ...current, path, box: null, size: null });
    }, []);
    return {
        ...state,
        boxMode: state.mode === 'box' && state.predictor === 'VideoPredictor',
        restore,
        selectInput,
        selectPredictor: (predictor: string) => setState(current => ({ ...current, predictor, mode: 'trace', size: null })),
        selectMode: (mode: 'trace' | 'box') => setState(current => ({ ...current, mode, size: null })),
        setBox: (box: PixelBox | null) => setState(current => ({ ...current, box })),
        setSize: (size: Size | null) => setState(current => ({ ...current, size })),
    };
}
