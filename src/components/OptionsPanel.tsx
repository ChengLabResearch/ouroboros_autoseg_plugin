import React, { useCallback, useEffect, useRef, useState } from 'react';
import styles from '../assets/styles.module.css';

import BoxEditor from './BoxEditor';
import type { Size } from './boxGeometry';
import type { PixelBox, ProcessSettings } from '../processSettings';

type Props = {
    onSubmit: (settings: ProcessSettings) => void;
    isRunning: boolean;
    initial?: ProcessSettings;
};

export default function OptionsPanel({ onSubmit, isRunning, initial }: Props) {
    const [fp, setFp] = useState(initial?.file_path ?? '');
    const [outFp, setOutFp] = useState(initial?.output_file ?? '');
    const [model, setModel] = useState(initial?.model_type ?? 'sam3');
    const [predictor, setPredictor] = useState(initial?.predictor_type ?? 'ImagePredictor');
    const [mode, setMode] = useState<'trace' | 'box'>(initial?.prompt_mode ?? 'trace');
    const [box, setBox] = useState<PixelBox | null>(initial?.box_prompt ?? null);
    const [previewSize, setPreviewSize] = useState<Size | null>(null);
    const [overlayAnnotationPoints, setOverlayAnnotationPoints] = useState(initial?.overlay_annotation_points ?? false);
    const [keepCenterlineComponent, setKeepCenterlineComponent] = useState(initial?.keep_centerline_component ?? false);
    const [maxPromptGap, setMaxPromptGap] = useState(String(initial?.max_prompt_gap ?? ''));
    const [promptGapBadInput, setPromptGapBadInput] = useState(false);
    const [repairFramesEnabled, setRepairFramesEnabled] = useState(initial?.repair_inconsistent_frames ?? false);
    const [keepUnrepaired, setKeepUnrepaired] = useState(initial?.keep_unrepaired ?? false);
    const [inputWindowEnabled, setInputWindowEnabled] = useState(Boolean(initial?.input_window));
    const [windowMargin, setWindowMargin] = useState(String(initial?.input_window?.margin ?? 8));
    const [windowGrowth, setWindowGrowth] = useState(String(initial?.input_window?.max_growth ?? 5));
    const [windowSize, setWindowSize] = useState(String(initial?.input_window?.window_size ?? ''));
    const [windowMarginBadInput, setWindowMarginBadInput] = useState(false);
    const [windowGrowthBadInput, setWindowGrowthBadInput] = useState(false);
    const [windowSizeBadInput, setWindowSizeBadInput] = useState(false);
    const inputFileRef = useRef<HTMLInputElement | null>(null);
    const outputFileRef = useRef<HTMLInputElement | null>(null);

    const selectInput = useCallback((path: string) => {
        if (path === fp) return;
        setFp(path);
        setBox(null);
        setPreviewSize(null);
    }, [fp]);

    const normalizeFileUri = (uri: string): string => {
        let cleaned = uri.trim();
        if (cleaned.startsWith('file://')) {
            cleaned = cleaned.replace(/^file:\/\//, '');
            cleaned = decodeURIComponent(cleaned);
            if (/^\/[A-Za-z]:\//.test(cleaned)) {
                cleaned = cleaned.slice(1);
            }
        }
        return cleaned.trim();
    };

    const parseTextToPath = (text: string): string | null => {
        const trimmed = text.trim();
        if (!trimmed) return null;
        if (trimmed.startsWith('file://')) {
            return normalizeFileUri(trimmed);
        }
        if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
            try {
                const data = JSON.parse(trimmed);
                if (typeof data === 'string') return data;
                if (Array.isArray(data)) {
                    const first = data.find((item) => typeof item === 'string');
                    return first ?? null;
                }
                if (data && typeof data === 'object') {
                    const dataObj = data as Record<string, unknown>;
                    const keys = ['path', 'filePath', 'filepath', 'file_path', 'uri', 'url'];
                    for (const key of keys) {
                        const val = dataObj[key];
                        if (typeof val === 'string') return val;
                    }
                }
            } catch {
                return trimmed;
            }
        }
        return trimmed;
    };

    const isLikelyAbsolutePath = (value: string): boolean => {
        const v = value.trim();
        if (!v) return false;
        return (
            v.startsWith('/') ||
            v.startsWith('\\\\') ||
            /^[A-Za-z]:[\\/]/.test(v)
        );
    };

    type DropCandidate = {
        source: string;
        value: string;
        isPathLike: boolean;
    };

    type FilePathBridge = {
        name: string;
        fn: (file: File) => unknown;
    };

    type HostBridgeWindow = Window & {
        electronAPI?: { getPathForFile?: (file: File) => unknown };
        electronApi?: { getPathForFile?: (file: File) => unknown };
        electron?: { getPathForFile?: (file: File) => unknown };
        ouroboros?: { getPathForFile?: (file: File) => unknown };
    };

    const getHostPathBridgeCandidates = (): FilePathBridge[] => {
        const host = window as HostBridgeWindow;
        const candidates: Array<{ name: string; fn?: (file: File) => unknown }> = [
            { name: 'window.electronAPI.getPathForFile', fn: host?.electronAPI?.getPathForFile },
            { name: 'window.electronApi.getPathForFile', fn: host?.electronApi?.getPathForFile },
            { name: 'window.electron.getPathForFile', fn: host?.electron?.getPathForFile },
            { name: 'window.ouroboros.getPathForFile', fn: host?.ouroboros?.getPathForFile }
        ];
        return candidates.filter((entry): entry is FilePathBridge => typeof entry.fn === 'function');
    };

    const resolvePathViaHostBridge = async (file: File, bridgeCandidates: FilePathBridge[]): Promise<string | null> => {
        for (const fn of bridgeCandidates) {
            try {
                const raw = await Promise.resolve(fn.fn(file));
                if (typeof raw === 'string' && raw.trim()) return raw.trim();
                if (raw && typeof raw === 'object') {
                    const obj = raw as Record<string, unknown>;
                    const candidatePath =
                        typeof obj.path === 'string'
                            ? obj.path
                            : typeof obj.filePath === 'string'
                                ? obj.filePath
                                : null;
                    if (candidatePath && candidatePath.trim()) return candidatePath.trim();
                }
            } catch {
                continue;
            }
        }

        return null;
    };

    const extractPathFromDataTransfer = async (dt: DataTransfer): Promise<string | null> => {
        let fileNameFallback: string | null = null;
        const candidates: DropCandidate[] = [];
        const bridgeCandidates = getHostPathBridgeCandidates();
        const addCandidate = (source: string, value: string | null) => {
            const parsed = value ? parseTextToPath(value) : null;
            if (!parsed) return;
            candidates.push({
                source,
                value: parsed,
                isPathLike: parsed.startsWith('file://') || isLikelyAbsolutePath(parsed)
            });
        };

        if (dt.items && dt.items.length > 0) {
            for (const [index, item] of Array.from(dt.items).entries()) {
                if (item.kind === 'file') {
                    const file = item.getAsFile();
                    if (file) {
                        const fileWithPath = file as File & { path?: string };
                        if (typeof fileWithPath.path === 'string' && fileWithPath.path) {
                            addCandidate(`items[file:${index}].path`, fileWithPath.path);
                        }
                        const bridgePath = await resolvePathViaHostBridge(file, bridgeCandidates);
                        if (bridgePath) {
                            addCandidate(`items[file:${index}].bridge`, bridgePath);
                        }
                        fileNameFallback = fileNameFallback ?? file.name ?? null;
                    }
                }
            }
        }

        if (dt.files && dt.files.length > 0) {
            const file = dt.files[0];
            const fileWithPath = file as File & { path?: string };
            if (typeof fileWithPath.path === 'string' && fileWithPath.path) {
                addCandidate('files[0].path', fileWithPath.path);
            }
            const bridgePath = await resolvePathViaHostBridge(file, bridgeCandidates);
            if (bridgePath) {
                addCandidate('files[0].bridge', bridgePath);
            }
            fileNameFallback = fileNameFallback ?? file.name ?? null;
        }

        const types = Array.from(dt.types || []);
        const preferredTypes = [
            'application/x-ouroboros-path',
            'application/x-ouroboros-file',
            'application/x-file-path',
            'text/uri-list',
            'application/json',
            'text/json',
            'text/plain'
        ];

        const orderedTypes = [
            ...preferredTypes.filter((t) => types.includes(t)),
            ...types.filter((t) => !preferredTypes.includes(t))
        ];

        for (const type of orderedTypes) {
            const raw = dt.getData(type);
            if (!raw) continue;
            if (type === 'text/uri-list') {
                const line = raw
                    .split(/\r?\n/)
                    .map((entry) => entry.trim())
                    .find((entry) => entry && !entry.startsWith('#'));
                if (line) addCandidate(type, normalizeFileUri(line));
                continue;
            }
            addCandidate(type, raw);
        }

        const selectedPathLike = candidates.find((candidate) => candidate.isPathLike)?.value ?? null;
        const selected = selectedPathLike ?? candidates[0]?.value ?? fileNameFallback;
        return selected;
    };

    const handleDrop = async (e: React.DragEvent, setFn: (s: string) => void) => {
        e.preventDefault();
        e.stopPropagation();
        const data = await extractPathFromDataTransfer(e.dataTransfer);
        if (data) setFn(data);
    };

    const handleDragOver = (e: React.DragEvent) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.dataTransfer) {
            e.dataTransfer.dropEffect = 'copy';
        }
    };

    useEffect(() => {
        const isInputTarget = (target: EventTarget | null) => {
            if (!(target instanceof Node)) return false;
            return Boolean(inputFileRef.current?.contains(target));
        };

        const isOutputTarget = (target: EventTarget | null) => {
            if (!(target instanceof Node)) return false;
            return Boolean(outputFileRef.current?.contains(target));
        };

        const handleNativeDragOverCapture = (event: DragEvent) => {
            if (!isInputTarget(event.target) && !isOutputTarget(event.target)) return;
            event.preventDefault();
            event.stopPropagation();
            if (event.dataTransfer) {
                event.dataTransfer.dropEffect = 'copy';
            }
        };

        const handleNativeDropCapture = async (event: DragEvent) => {
            const onInput = isInputTarget(event.target);
            const onOutput = isOutputTarget(event.target);
            if (!onInput && !onOutput) return;

            event.preventDefault();
            event.stopPropagation();

            const dt = event.dataTransfer;
            if (!dt) return;

            const data = await extractPathFromDataTransfer(dt);
            if (data) {
                if (onInput) selectInput(data);
                if (onOutput) setOutFp(data);
            }
        };

        document.addEventListener('dragover', handleNativeDragOverCapture, true);
        document.addEventListener('drop', handleNativeDropCapture, true);
        return () => {
            document.removeEventListener('dragover', handleNativeDragOverCapture, true);
            document.removeEventListener('drop', handleNativeDropCapture, true);
        };
    }, [selectInput]);

    const videoPredictor = predictor === 'VideoPredictor';
    const boxMode = mode === 'box' && videoPredictor;
    const validBox = box && previewSize && box.left >= 0 && box.top >= 0 && box.right <= previewSize.width &&
        box.bottom <= previewSize.height && box.left < box.right && box.top < box.bottom;
    const gapValue = Number(maxPromptGap);
    const validPromptGap = !promptGapBadInput && (maxPromptGap === '' ||
        (Number.isSafeInteger(gapValue) && gapValue > 0));
    const marginValue = Number(windowMargin);
    const growthValue = Number(windowGrowth);
    const sizeValue = Number(windowSize);
    const validWindowMargin = !windowMarginBadInput && windowMargin !== '' &&
        Number.isSafeInteger(marginValue) && marginValue >= 0;
    const validWindowGrowth = !windowGrowthBadInput && windowGrowth !== '' &&
        Number.isSafeInteger(growthValue) && growthValue >= 0;
    const validWindowSize = !windowSizeBadInput && (windowSize === '' ||
        (Number.isSafeInteger(sizeValue) && sizeValue > 0));
    const validInputWindow = validWindowMargin && validWindowGrowth && validWindowSize;
    const canRun = !isRunning && fp && outFp && (boxMode ? validBox : !videoPredictor || validPromptGap) &&
        (!inputWindowEnabled || validInputWindow);

    return (
        <div className={styles.container}>
            <div className={styles.scrollContent}>
                
                {/* --- OPTIONS SECTION --- */}
                <div className={styles.headerRow}>
                    <span className={styles.headerTitle}>OPTIONS</span>
                    <button 
                        className={styles.playBtn} 
                        onClick={() => onSubmit({
                            file_path: fp,
                            output_file: outFp,
                            model_type: model,
                            predictor_type: predictor,
                            overlay_annotation_points: overlayAnnotationPoints,
                            keep_centerline_component: keepCenterlineComponent,
                            max_prompt_gap: videoPredictor && !boxMode && maxPromptGap !== '' ? gapValue : null,
                            input_window: inputWindowEnabled ? {
                                margin: marginValue,
                                max_growth: growthValue,
                                window_size: windowSize === '' ? null : sizeValue,
                            } : null,
                            repair_inconsistent_frames: repairFramesEnabled,
                            keep_unrepaired: keepUnrepaired,
                            ...(boxMode && box ? { prompt_mode: 'box', box_prompt: { ...box, frame_index: 0 } } as const : { prompt_mode: undefined }),
                        })} 
                        disabled={!canRun}
                        title="Run Segmentation"
                    >
                        <svg viewBox="0 0 24 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                            <path d="M3 29V3L21 16L3 29Z" stroke="currentColor" strokeWidth="5" strokeLinejoin="round" />
                        </svg>
                    </button>
                </div>

                <div className={styles.section}>
                    <div className={styles.row}>
                        <span className={styles.label}>Input File</span>
                        <div className={styles.inputContainer}>
                            <input 
                                ref={inputFileRef}
                                className={styles.input} 
                                value={fp} 
                                onChange={e => selectInput(e.target.value)}
                                placeholder="Drag file here..." 
                                onDropCapture={(e) => handleDrop(e, selectInput)}
                                onDrop={(e) => handleDrop(e, selectInput)}
                                onDragOver={handleDragOver} 
                            />
                        </div>
                    </div>

                    <div className={styles.row}>
                        <span className={styles.label}>Output File</span>
                        <div className={styles.inputContainer}>
                            <input 
                                ref={outputFileRef}
                                className={styles.input} 
                                value={outFp} 
                                onChange={e => setOutFp(e.target.value)} 
                                placeholder="/path/to/output.tif" 
                                onDropCapture={(e) => handleDrop(e, setOutFp)}
                                onDrop={(e) => handleDrop(e, setOutFp)} 
                                onDragOver={handleDragOver} 
                            />
                        </div>
                    </div>

                    <div className={styles.row}>
                        <span className={styles.label}>Predictor</span>
                        <div className={styles.inputContainer}>
                            <select className={styles.select} value={predictor} onChange={e => { setPredictor(e.target.value); setMode('trace'); setPreviewSize(null); }}>
                                <option value="ImagePredictor">Image Predictor</option>
                                <option value="VideoPredictor">Video Predictor</option>
                            </select>
                        </div>
                    </div>

                    <div className={styles.row}>
                        <span className={styles.label}>Model</span>
                        <div className={styles.inputContainer}>
                            <select className={styles.select} value={model} onChange={e => setModel(e.target.value)}>
                                <option value="sam3">Sam3</option>
                                <option value="medical_sam3">Medical SAM3</option>
                            </select>
                        </div>
                    </div>

                    <div className={styles.row}>
                        <label htmlFor="prompt-mode" className={styles.label}>Prompt mode</label>
                        <div className={styles.inputContainer}>
                            <select id="prompt-mode" className={styles.select} value={mode} disabled={isRunning}
                                onChange={e => { setMode(e.target.value === 'box' ? 'box' : 'trace'); setPreviewSize(null); }}>
                                <option value="trace">Trace points</option>
                                <option value="box" disabled={!videoPredictor}>Box{videoPredictor ? '' : ' (video only)'}</option>
                            </select>
                        </div>
                    </div>
                    {boxMode && <BoxEditor key={fp} path={fp} box={box} size={previewSize} onBox={setBox}
                        onReady={setPreviewSize} disabled={isRunning} />}
                    {videoPredictor && !boxMode && <>
                        <div className={styles.row}>
                            <label className={styles.label} htmlFor="max-prompt-gap">Max Prompt Gap (slices)</label>
                            <div className={styles.inputContainer}>
                                <input
                                    id="max-prompt-gap"
                                    className={styles.input}
                                    type="number"
                                    min="1"
                                    step="1"
                                    placeholder="Off"
                                    value={maxPromptGap}
                                    onChange={(e) => {
                                        setMaxPromptGap(e.target.value);
                                        setPromptGapBadInput(e.target.validity.badInput);
                                    }}
                                    aria-invalid={!validPromptGap}
                                    aria-describedby="prompt-gap-help"
                                />
                            </div>
                        </div>
                        <p id="prompt-gap-help">
                            Leave blank to keep the original prompts. A positive integer adds
                            interpolated prompts only between existing prompts; leading and trailing
                            slices are unchanged. Small gaps retain more tracker states and use more
                            memory. Added positive points force the traced location into the mask,
                            including off-target tissue if the trace misses the lumen. Draw Prompts
                            marks added prompts with hollow diamonds.
                        </p>
                        {!validPromptGap && <p role="alert">Enter a positive whole number of slices, or leave blank to turn this off.</p>}
                    </>}

                    <div className={styles.row}>
                        <label className={styles.label} htmlFor="input-window">Restrict Input Window</label>
                        <div className={styles.inputContainer}>
                            <input
                                id="input-window"
                                type="checkbox"
                                checked={inputWindowEnabled}
                                onChange={(e) => setInputWindowEnabled(e.target.checked)}
                                aria-describedby="input-window-help"
                            />
                        </div>
                    </div>
                    <p id="input-window-help">
                        Blanks the background outside a window following the accepted component
                        around the trace, without cropping or changing frame geometry. Flagged masks
                        hold the last accepted window; prompted frames recenter it at the same size.
                    </p>
                    {inputWindowEnabled && <>
                        <p>
                            Recommended starting settings: margin 8 px, maximum growth 5 px per edge
                            per frame, and blank initial size for unrestricted startup. Smaller margins
                            or growth limits can exclude parts of a changing structure.
                        </p>
                        <div className={styles.row}>
                            <label className={styles.label} htmlFor="input-window-margin">Window Margin (px)</label>
                            <div className={styles.inputContainer}>
                                <input
                                    id="input-window-margin"
                                    className={styles.input}
                                    type="number"
                                    min="0"
                                    step="1"
                                    value={windowMargin}
                                    onChange={(e) => {
                                        setWindowMargin(e.target.value);
                                        setWindowMarginBadInput(e.target.validity.badInput);
                                    }}
                                    aria-invalid={!validWindowMargin}
                                />
                            </div>
                        </div>
                        <div className={styles.row}>
                            <label className={styles.label} htmlFor="input-window-growth">Maximum Window Growth (px/frame)</label>
                            <div className={styles.inputContainer}>
                                <input
                                    id="input-window-growth"
                                    className={styles.input}
                                    type="number"
                                    min="0"
                                    step="1"
                                    value={windowGrowth}
                                    onChange={(e) => {
                                        setWindowGrowth(e.target.value);
                                        setWindowGrowthBadInput(e.target.validity.badInput);
                                    }}
                                    aria-invalid={!validWindowGrowth}
                                />
                            </div>
                        </div>
                        <div className={styles.row}>
                            <label className={styles.label} htmlFor="input-window-size">Initial Window Size (px)</label>
                            <div className={styles.inputContainer}>
                                <input
                                    id="input-window-size"
                                    className={styles.input}
                                    type="number"
                                    min="1"
                                    step="1"
                                    placeholder="Unrestricted"
                                    value={windowSize}
                                    onChange={(e) => {
                                        setWindowSize(e.target.value);
                                        setWindowSizeBadInput(e.target.validity.badInput);
                                    }}
                                    aria-invalid={!validWindowSize}
                                    aria-describedby="input-window-size-help"
                                />
                            </div>
                        </div>
                        <p id="input-window-size-help">
                            Leave blank for unrestricted input until a component is accepted. Enter a
                            positive whole number to use a trace-centred square during startup.
                            After startup, the window follows accepted components and can change size.
                        </p>
                        <p>
                            Small accepted components can shrink the window enough to miss part of the
                            structure. Flag holds keep that window; prompt recentering moves it without
                            enlarging it. Review the output for missed regions as well as leakage.
                        </p>
                        {!validInputWindow && <p role="alert">
                            Margin and growth must be nonnegative whole numbers. Window size must be
                            a positive whole number, or blank for unrestricted startup.
                        </p>}
                    </>}

                    <div className={styles.row}>
                        <label className={styles.label} htmlFor="keep-centerline-component">Keep Centre-line Component</label>
                        <div className={styles.inputContainer}>
                            <input
                                id="keep-centerline-component"
                                type="checkbox"
                                checked={keepCenterlineComponent}
                                onChange={(e) => setKeepCenterlineComponent(e.target.checked)}
                                aria-describedby="centerline-component-help"
                            />
                        </div>
                    </div>
                    <p id="centerline-component-help">
                        Keeps one connected region per slice. Separate branches or folds may be removed.
                        If no foreground is within 10 pixels of the centre line, the slice is unchanged.
                    </p>

                    <div className={styles.row}>
                        <label className={styles.label} htmlFor="repair-inconsistent-frames">Repair Inconsistent Frames</label>
                        <div className={styles.inputContainer}>
                            <input
                                id="repair-inconsistent-frames"
                                type="checkbox"
                                checked={repairFramesEnabled}
                                onChange={(e) => {
                                    setRepairFramesEnabled(e.target.checked);
                                    if (!e.target.checked) setKeepUnrepaired(false);
                                }}
                                aria-describedby="frame-repair-help"
                            />
                        </div>
                    </div>
                    <p id="frame-repair-help">
                        Keeps trace components, preserves plausible frames, and uses neighbouring
                        accepted frames to clip suspect masks or replace dropouts. A flags JSON file
                        lists frames for review.
                    </p>
                    {repairFramesEnabled &&
                        <div className={styles.row}>
                            <label className={styles.label} htmlFor="repair-keep-unrepaired">Keep Unrepaired Stack</label>
                            <div className={styles.inputContainer}>
                                <input
                                    id="repair-keep-unrepaired"
                                    type="checkbox"
                                    checked={keepUnrepaired}
                                    onChange={(e) => setKeepUnrepaired(e.target.checked)}
                                />
                            </div>
                        </div>
                    }

                    <div className={styles.row}>
                        <span className={styles.label}>Draw Prompts</span>
                        <div className={styles.inputContainer}>
                            <input
                                type="checkbox"
                                checked={overlayAnnotationPoints}
                                onChange={(e) => setOverlayAnnotationPoints(e.target.checked)}
                                title="Draw the submitted prompts in the annotation overlay"
                            />
                        </div>
                    </div>
                </div>

            </div>
        </div>
    );
}
