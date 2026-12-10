import { isValidElement, useState } from 'react';
import type { ReactNode } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { usePrompt } from '../Page/usePrompt';
import HelpRow from './HelpRow';
import OptionsPanel from './OptionsPanel';

vi.mock('react', async (importOriginal) => {
    const actual = await importOriginal<typeof import('react')>();
    return {
        ...actual,
        useState: vi.fn(),
        useCallback: <T,>(callback: T) => callback,
        useRef: () => ({ current: null }),
        useEffect: vi.fn(),
    };
});

type Control = {
    id?: string;
    title?: string;
    placeholder?: string;
    checked?: boolean;
    value?: string;
    disabled?: boolean;
    'aria-invalid'?: boolean;
    onChange?: (event: { target: { value: string; checked: boolean; validity: { badInput: boolean } } }) => void;
    onClick?: () => void;
    children?: ReactNode;
};

let states: unknown[];
let cursor: number;

beforeEach(() => {
    states = [];
    cursor = 0;
    // Retain hook state between renders so event handlers exercise the actual
    // form without adding a browser environment dependency to the test suite.
    vi.mocked(useState).mockImplementation(((initial: unknown) => {
        const index = cursor++;
        if (!(index in states)) states[index] = typeof initial === 'function' ? initial() : initial;
        return [states[index], (value: unknown) => { states[index] = typeof value === 'function' ? value(states[index]) : value; }];
    }) as typeof useState);
});

function form() {
    const onSubmit = vi.fn();
    let tree: ReactNode;
    let prompt: ReturnType<typeof usePrompt>;
    const render = () => {
        cursor = 0;
        prompt = usePrompt();
        tree = OptionsPanel({ onSubmit, isRunning: false, prompt });
    };
    const find = (match: (control: Control) => boolean): Control | undefined => {
        const visit = (node: ReactNode): Control | undefined => {
            if (Array.isArray(node)) {
                for (const child of node) {
                    const found = visit(child);
                    if (found) return found;
                }
            } else if (isValidElement<Control>(node)) {
                if (node.type === HelpRow) return visit(HelpRow(node.props as Parameters<typeof HelpRow>[0]));
                if (match(node.props)) return node.props;
                return visit(node.props.children);
            }
            return undefined;
        };
        return visit(tree);
    };
    const control = (id: string) => {
        const result = find((props) => props.id === id || props.placeholder === id || props.title === id || props.value === id);
        if (!result) throw new Error(`Missing control: ${id}`);
        return result;
    };
    const change = (id: string, value: string | boolean, badInput = false) => {
        control(id).onChange?.({ target: {
            value: typeof value === 'string' ? value : '',
            checked: typeof value === 'boolean' ? value : false,
            validity: { badInput },
        } });
        render();
    };
    render();
    change('Drag file here...', '/input.tif');
    change('/path/to/output.tif', '/output.tif');
    return { onSubmit, control, change, find, prompt: () => prompt, render, html: () => renderToStaticMarkup(tree) };
}

describe('inconsistent frame repair options', () => {
    it('starts disabled and submits both options as false', () => {
        const panel = form();
        expect(panel.control('repair-inconsistent-frames').checked).toBe(false);
        expect(panel.find((props) => props.id === 'repair-keep-unrepaired')).toBeUndefined();
        expect(panel.control('Run Segmentation').disabled).toBe(false);
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenCalledWith(expect.objectContaining({
            repair_inconsistent_frames: false,
            keep_unrepaired: false,
        }));
    });

    it.each(['ImagePredictor', 'VideoPredictor'])('submits repair and optional raw output for %s', (predictor) => {
        const panel = form();
        panel.change('ImagePredictor', predictor);
        panel.change('repair-inconsistent-frames', true);
        expect(panel.control('repair-keep-unrepaired').checked).toBe(false);
        expect(panel.control('Run Segmentation').disabled).toBe(false);
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
            predictor_type: predictor,
            repair_inconsistent_frames: true,
            keep_unrepaired: false,
        }));
        panel.change('repair-keep-unrepaired', true);
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
            repair_inconsistent_frames: true,
            keep_unrepaired: true,
        }));
        panel.change('repair-keep-unrepaired', false);
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
            repair_inconsistent_frames: true,
            keep_unrepaired: false,
        }));
    });

    it('clears the raw output option when repair is disabled', () => {
        const panel = form();
        panel.change('repair-inconsistent-frames', true);
        panel.change('repair-keep-unrepaired', true);
        panel.change('repair-inconsistent-frames', false);
        expect(panel.find((props) => props.id === 'repair-keep-unrepaired')).toBeUndefined();
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
            repair_inconsistent_frames: false,
            keep_unrepaired: false,
        }));
        panel.change('repair-inconsistent-frames', true);
        expect(panel.control('repair-keep-unrepaired').checked).toBe(false);
    });
});

describe('input window options', () => {
    it('defaults off and submits null even after disabling edited options', () => {
        const panel = form();
        expect(panel.control('input-window').checked).toBe(false);
        expect(panel.find((props) => props.id === 'input-window-margin')).toBeUndefined();
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ input_window: null }));
        panel.change('input-window', true);
        panel.change('input-window-margin', '-1');
        expect(panel.control('Run Segmentation').disabled).toBe(true);
        panel.change('input-window', false);
        expect(panel.control('Run Segmentation').disabled).toBe(false);
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ input_window: null }));
    });

    it.each(['ImagePredictor', 'VideoPredictor'])('submits defaults and edited settings for %s', (predictor) => {
        const panel = form();
        panel.change('ImagePredictor', predictor);
        panel.change('input-window', true);
        expect(panel.control('Run Segmentation').disabled).toBe(false);
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
            predictor_type: predictor,
            input_window: { margin: 8, max_growth: 5, window_size: null },
        }));
        panel.change('input-window-margin', '0');
        panel.change('input-window-growth', '0');
        panel.change('input-window-size', '32');
        expect(panel.control('Run Segmentation').disabled).toBe(false);
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
            input_window: { margin: 0, max_growth: 0, window_size: 32 },
        }));
        panel.change('input-window-size', '');
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
            input_window: { margin: 0, max_growth: 0, window_size: null },
        }));
    });

    it.each(['input-window-margin', 'input-window-growth', 'input-window-size'])(
        'rejects negative, fractional, unsafe, and browser-invalid values for %s', (id) => {
            const panel = form();
            panel.change('input-window', true);
            for (const value of ['-1', '1.5', '9007199254740992']) {
                panel.change(id, value);
                expect(panel.control(id)['aria-invalid']).toBe(true);
                expect(panel.control('Run Segmentation').disabled).toBe(true);
            }
            panel.change(id, '', true);
            expect(panel.control('Run Segmentation').disabled).toBe(true);
            panel.change(id, '1');
            expect(panel.control(id)['aria-invalid']).toBe(false);
            expect(panel.control('Run Segmentation').disabled).toBe(false);
        },
    );

    it('requires margin and growth but allows unrestricted startup', () => {
        const panel = form();
        panel.change('input-window', true);
        for (const id of ['input-window-margin', 'input-window-growth']) {
            panel.change(id, '');
            expect(panel.control('Run Segmentation').disabled).toBe(true);
            panel.change(id, '0');
            expect(panel.control('Run Segmentation').disabled).toBe(false);
        }
        panel.change('input-window-size', '0');
        expect(panel.control('Run Segmentation').disabled).toBe(true);
        panel.change('input-window-size', '');
        expect(panel.control('Run Segmentation').disabled).toBe(false);
    });
});

describe('prompt mode', () => {
    it('sends the legacy trace request and requires a drawn box and preview for box mode', () => {
        const panel = form();
        panel.control('Run Segmentation').onClick?.();
        expect(JSON.parse(JSON.stringify(panel.onSubmit.mock.lastCall?.[0]))).toEqual({
            file_path: '/input.tif', output_file: '/output.tif', model_type: 'sam3', predictor_type: 'ImagePredictor',
            overlay_annotation_points: false, keep_centerline_component: false, max_prompt_gap: null,
            input_window: null, repair_inconsistent_frames: false, keep_unrepaired: false,
        });
        panel.change('ImagePredictor', 'VideoPredictor');
        panel.change('prompt-mode', 'box');
        expect(panel.control('Run Segmentation').disabled).toBe(true);
        panel.change('prompt-mode', 'trace');
        expect(panel.control('Run Segmentation').disabled).toBe(false);
    });
});

it('reuses the decoded frame across prompt modes and clears it with the rectangle on a new input', () => {
    const panel = form();
    panel.prompt().setSize({ width: 160, height: 160 });
    panel.render();
    panel.change('ImagePredictor', 'VideoPredictor');
    panel.change('prompt-mode', 'box');
    const box = { left: 20, top: 11, right: 70, bottom: 52 };
    expect(panel.control('Run Segmentation').disabled).toBe(true);
    panel.prompt().setBox(box);
    panel.render();
    expect(panel.control('Run Segmentation').disabled).toBe(false);
    panel.control('Run Segmentation').onClick?.();
    expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
        prompt_mode: 'box', box_prompt: { ...box, frame_index: 0 },
    }));
    const submitted = panel.onSubmit.mock.lastCall![0];
    panel.change('model', 'polar_dp');
    panel.prompt().restore(submitted);
    panel.render();
    expect(panel.prompt()).toMatchObject({ size: { width: 160, height: 160 }, box });
    expect(panel.control('Run Segmentation').disabled).toBe(false);
    panel.change('Drag file here...', '/next.tif');
    expect(panel.prompt()).toMatchObject({ path: '/next.tif', box: null, size: null });
    expect(panel.control('Run Segmentation').disabled).toBe(true);
});

it('links every expanded option to its tooltip and keeps validation inline', () => {
    const panel = form();
    panel.change('ImagePredictor', 'VideoPredictor');
    panel.change('input-window', true);
    panel.change('repair-inconsistent-frames', true);
    const html = panel.html();
    for (const [id, phrase] of Object.entries({
        'input-file': 'straightened TIFF', 'output-file': 'output segmentation mask',
        predictor: 'tracks the structure', model: 'Choose a segmentation method', 'prompt-mode': 'rectangle on frame 0',
        'max-prompt-gap': 'interpolated prompts', 'input-window': 'window following the accepted component',
        'input-window-margin': '8 px', 'input-window-growth': '5 px', 'input-window-size': 'unrestricted input',
        'keep-centerline-component': 'connected region', 'repair-inconsistent-frames': 'suspect masks',
        'repair-keep-unrepaired': 'before inconsistent-frame repair', 'draw-prompts': 'annotation overlay',
    })) {
        expect(html).toContain(`aria-describedby="${id}-help"`);
        expect(html).toMatch(new RegExp(`role="tooltip" id="${id}-help"[^>]*>[^<]*${phrase}`));
    }
    expect(html).not.toMatch(/<p\b/);
    panel.change('input-window-margin', '-1');
    expect(panel.html()).toContain('<p role="alert">');
});

it('switches from a video box to checkpoint-free per-frame trace segmentation', () => {
    const panel = form();
    panel.change('predictor', 'VideoPredictor');
    panel.change('max-prompt-gap', '8');
    panel.change('prompt-mode', 'box');
    panel.change('input-window', true);
    panel.change('input-window-margin', '-1');
    panel.change('model', 'polar_dp');
    for (const id of ['predictor', 'prompt-mode', 'max-prompt-gap', 'input-window']) {
        expect(panel.control(id).disabled).toBe(true);
    }
    expect(panel.prompt().boxMode).toBe(false);
    expect(panel.control('Run Segmentation').disabled).toBe(false);
    panel.change('repair-inconsistent-frames', true);
    panel.change('draw-prompts', true);
    panel.control('Run Segmentation').onClick?.();
    expect(panel.onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({
        model_type: 'polar_dp', predictor_type: 'ImagePredictor', prompt_mode: undefined,
        input_window: null, max_prompt_gap: null, repair_inconsistent_frames: true,
        overlay_annotation_points: true,
    }));
});

describe('text concept prompts', () => {
    it.each(['text', 'text_points'])('submits the exact concept in %s mode for either predictor', mode => {
        const panel = form();
        panel.change('prompt-mode', mode);
        expect(panel.control('Run Segmentation').disabled).toBe(true);
        panel.change('prompt-text', 'posterior salivary duct');
        for (const predictor of ['ImagePredictor', 'VideoPredictor']) {
            panel.change('predictor', predictor);
            expect(panel.control('Run Segmentation').disabled).toBe(false);
            panel.control('Run Segmentation').onClick?.();
            const settings = panel.onSubmit.mock.lastCall?.[0];
            expect(settings).toMatchObject({ prompt_mode: mode, prompt_text: 'posterior salivary duct', predictor_type: predictor });
            expect(settings).not.toHaveProperty('box_prompt');
        }
        panel.change('model', 'polar_dp');
        panel.control('Run Segmentation').onClick?.();
        expect(panel.onSubmit.mock.lastCall?.[0]).not.toHaveProperty('prompt_text');
    });
});
