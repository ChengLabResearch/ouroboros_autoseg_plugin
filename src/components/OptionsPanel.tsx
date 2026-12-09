import React, { useEffect, useRef, useState } from 'react';
import HelpRow from './HelpRow';
import styles from '../assets/styles.module.css';

import type { usePrompt } from '../Page/usePrompt';
import { BACKEND_URL } from '../config';
import type { ProcessSettings, PromptMode } from '../processSettings';

type Props = {
    onSubmit: (settings: ProcessSettings) => void;
    isRunning: boolean;
    initial?: ProcessSettings;
    prompt: ReturnType<typeof usePrompt>;
};

export default function OptionsPanel({ onSubmit, isRunning, initial, prompt }: Props) {
    const { path: fp, model, predictor, mode, concept, box, size: previewSize, boxMode, selectInput } = prompt;
    const [outFp, setOutFp] = useState(initial?.output_file ?? '');
    const textMode = mode === 'text' || mode === 'text_points';
    const usesTrace = mode === 'trace' || mode === 'text_points';
    const [budget, setBudget] = useState<{ concept: string; remaining: number | null } | null>(null);
    useEffect(() => {
        if (!textMode || !concept.trim()) return;
        const controller = new AbortController();
        const timer = setTimeout(async () => {
            try {
                const response = await fetch(`${BACKEND_URL}/prompt-tokens`, {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt_text: concept }), signal: controller.signal,
                });
                if (!response.ok) throw new Error('Token count unavailable');
                const { limit, tokens }: { limit: number; tokens: number } = await response.json();
                if (!controller.signal.aborted) setBudget({ concept, remaining: limit - tokens });
            } catch {
                if (!controller.signal.aborted) setBudget({ concept, remaining: null });
            }
        }, 180);
        return () => { clearTimeout(timer); controller.abort(); };
    }, [concept, textMode]);
    const remaining = budget?.concept === concept ? budget.remaining : undefined;
    const polar = model === 'polar_dp';
    const polarReason = polar ? 'Polar DP uses a trace point on every frame. The nearest frame edge sets the search radius.' : undefined;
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
    const useInputWindow = inputWindowEnabled && !polar;
    const validInputWindow = validWindowMargin && validWindowGrowth && validWindowSize;
    const canRun = !isRunning && fp && outFp && (!boxMode || validBox) && (!usesTrace || !videoPredictor || validPromptGap) &&
        (!textMode || (concept.trim().length > 0 && (remaining == null || remaining >= 0))) &&
        (!useInputWindow || validInputWindow);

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
                            max_prompt_gap: videoPredictor && usesTrace && maxPromptGap !== '' ? gapValue : null,
                            input_window: useInputWindow ? {
                                margin: marginValue,
                                max_growth: growthValue,
                                window_size: windowSize === '' ? null : sizeValue,
                            } : null,
                            repair_inconsistent_frames: repairFramesEnabled,
                            keep_unrepaired: keepUnrepaired,
                            ...(textMode ? { prompt_mode: mode, prompt_text: concept }
                                : boxMode && box ? { prompt_mode: 'box', box_prompt: { ...box, frame_index: 0 } } as const
                                : { prompt_mode: undefined }),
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
                    <HelpRow id="input-file" label="Input File">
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
                    </HelpRow>

                    <HelpRow id="output-file" label="Output File">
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
                    </HelpRow>

                    <HelpRow id="predictor" disabledReason={polarReason} label="Predictor">
                        <select className={styles.select} value={predictor} disabled={polar} onChange={e => prompt.selectPredictor(e.target.value)}>
                            <option value="ImagePredictor">{polar ? 'Per-frame trace' : 'Image Predictor'}</option>
                            <option value="VideoPredictor">Video Predictor</option>
                        </select>
                    </HelpRow>

                    <HelpRow id="model" label="Model">
                        <select className={styles.select} value={model} onChange={e => prompt.selectModel(e.target.value)}>
                            <option value="sam3">Sam3</option>
                            <option value="medical_sam3">Medical SAM3</option>
                            <option value="polar_dp">Polar DP (CPU)</option>
                        </select>
                    </HelpRow>

                    <HelpRow id="prompt-mode" disabledReason={polarReason} label="Prompt mode">
                        <select className={styles.select} value={mode} disabled={isRunning || polar}
                            onChange={e => prompt.selectMode(e.target.value as PromptMode)}>
                            <option value="trace">Trace points</option>
                            <option value="text">Text</option>
                            <option value="text_points">Text + Points</option>
                            <option value="box" disabled={!videoPredictor}>Box{videoPredictor ? '' : ' (video only)'}</option>
                        </select>
                    </HelpRow>
                    {textMode && <>
                        <HelpRow id="prompt-text" label="Concept">
                            <input className={styles.input} value={concept} placeholder="posterior salivary duct"
                                onChange={e => prompt.setConcept(e.target.value)} aria-describedby="prompt-budget"
                                aria-invalid={remaining != null && remaining < 0} />
                        </HelpRow>
                        <p id="prompt-budget" aria-live="polite">{!concept.trim() ? 'Enter a concept.'
                            : remaining === undefined ? 'Counting tokens…'
                            : remaining === null ? 'Token count unavailable. The backend checks the limit at submission.'
                            : remaining < 0 ? `${-remaining} tokens over the limit` : `${remaining} tokens remaining`}</p>
                    </>}
                    {(polar || (videoPredictor && usesTrace)) && <>
                        <HelpRow id="max-prompt-gap" disabledReason={polarReason} label="Max Prompt Gap (slices)">
                            <input
                                className={styles.input}
                                type="number"
                                min="1"
                                step="1"
                                placeholder="Off"
                                disabled={polar}
                                value={polar ? '' : maxPromptGap}
                                onChange={(e) => {
                                    setMaxPromptGap(e.target.value);
                                    setPromptGapBadInput(e.target.validity.badInput);
                                }}
                                aria-invalid={!polar && !validPromptGap}
                            />
                        </HelpRow>
                        {!polar && !validPromptGap && <p role="alert">Enter a positive whole number of slices, or leave blank to turn this off.</p>}
                    </>}

                    <HelpRow id="input-window" disabledReason={polarReason} label="Restrict Input Window">
                        <input
                            type="checkbox"
                            disabled={polar}
                            checked={useInputWindow}
                            onChange={(e) => setInputWindowEnabled(e.target.checked)}
                        />
                    </HelpRow>
                    {useInputWindow && <>
                        <HelpRow id="input-window-margin" label="Window Margin (px)">
                            <input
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
                        </HelpRow>
                        <HelpRow id="input-window-growth" label="Maximum Window Growth (px/frame)">
                            <input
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
                        </HelpRow>
                        <HelpRow id="input-window-size" label="Initial Window Size (px)">
                            <input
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
                            />
                        </HelpRow>
                        {!validInputWindow && <p role="alert">
                            Margin and growth must be nonnegative whole numbers. Window size must be
                            a positive whole number, or blank for unrestricted startup.
                        </p>}
                    </>}

                    <HelpRow id="keep-centerline-component" label="Keep Centre-line Component">
                        <input
                            type="checkbox"
                            checked={keepCenterlineComponent}
                            onChange={(e) => setKeepCenterlineComponent(e.target.checked)}
                        />
                    </HelpRow>

                    <HelpRow id="repair-inconsistent-frames" label="Repair Inconsistent Frames">
                        <input
                            type="checkbox"
                            checked={repairFramesEnabled}
                            onChange={(e) => {
                                setRepairFramesEnabled(e.target.checked);
                                if (!e.target.checked) setKeepUnrepaired(false);
                            }}
                        />
                    </HelpRow>
                    {repairFramesEnabled &&
                        <HelpRow id="repair-keep-unrepaired" label="Keep Unrepaired Stack">
                            <input
                                type="checkbox"
                                checked={keepUnrepaired}
                                onChange={(e) => setKeepUnrepaired(e.target.checked)}
                            />
                        </HelpRow>
                    }

                    <HelpRow id="draw-prompts" label="Draw Prompts">
                        <input
                            type="checkbox"
                            checked={overlayAnnotationPoints}
                            onChange={(e) => setOverlayAnnotationPoints(e.target.checked)}
                        />
                    </HelpRow>
                </div>

            </div>
        </div>
    );
}
