import { cloneElement, useRef, type ReactElement } from 'react';
import styles from '../assets/styles.module.css';

const help = {
    'input-file': 'Path to the straightened TIFF stack or directory of TIFF slices. Type the path or drag the input here.',
    'output-file': 'Path and filename for the output segmentation mask stack.',
    predictor: 'Image Predictor segments each frame independently. Video Predictor tracks the structure through the stack from prompted frames.',
    model: 'Choose a segmentation method. SAM3 checkpoints are available in Models. Polar DP finds the lumen boundary on the CPU without a download.',
    'prompt-mode': 'Text names the structure. Text + Points combines that concept with the embedded trace. Trace points alone guide the tracker. Box seeds a video from a rectangle on frame 0. Cleanup and repair use the trace independently.',
    'prompt-text': 'Enter a label for the structure you want to segment. The bundled CLIP tokenizer counts the concept against the model’s 30-token budget.',
    'max-prompt-gap': 'Leave blank to keep the original prompts. A positive gap adds interpolated prompts between existing prompts. Leading and trailing slices stay unchanged. Smaller gaps use more tracker memory. Added points force the traced location into the mask, including off-target tissue if the trace misses the lumen. Draw Prompts marks added points with hollow diamonds.',
    'input-window': 'Blank the background outside a window following the accepted component around the trace. Frame geometry stays unchanged. A flagged frame holds the last accepted window. A prompted frame recentres it at the same size. Small components can shrink the window enough to miss part of the structure. Review for missed regions and leakage.',
    'input-window-margin': 'Padding around the accepted component, in pixels. Start with 8 px. A smaller margin can exclude part of a changing structure.',
    'input-window-growth': 'Maximum expansion of each window edge per frame. Start with 5 px per edge per frame. A smaller limit can exclude a fast-growing structure.',
    'input-window-size': 'Leave blank for unrestricted input until a component is accepted. Enter a positive whole number for a trace-centred startup square of that width in pixels. After startup the window follows accepted components and can change size.',
    'keep-centerline-component': 'Keep one connected region per slice. Separate branches or folds may be removed. A slice with no foreground within 10 pixels of the centre line stays unchanged.',
    'repair-inconsistent-frames': 'Keep trace components and preserve plausible frames. Neighbouring accepted frames guide clipping suspect masks and replacing dropouts. The flags JSON lists frames for review.',
    'repair-keep-unrepaired': 'Also save the segmentation stack from before inconsistent-frame repair so you can compare the masks.',
    'draw-prompts': 'Draw the submitted prompts in the annotation overlay. Added trace points appear as hollow diamonds.',
    'model-sam3': 'Official SAM3 weights from facebook/sam3 on Hugging Face. Downloading requires access to the gated repository and a Hugging Face token with read permission.',
    'model-medical_sam3': 'Medical SAM3 weights from ChongCong/Medical-SAM3 on Hugging Face, fine-tuned for medical image segmentation. The public checkpoint downloads without a token.',
};

type Control = ReactElement<{ id?: string; disabled?: boolean; 'aria-describedby'?: string }>;

export default function HelpRow({ id, label, children, disabledReason }: {
    id: keyof typeof help;
    label: string;
    children?: Control;
    disabledReason?: string;
}) {
    const tooltip = useRef<HTMLSpanElement>(null);
    const anchor = `--${id}`;
    const description = `${id}-help`;
    return (
        <div className={styles.row} style={{ anchorName: anchor }}
            onMouseEnter={() => tooltip.current?.showPopover()}
            onMouseLeave={event => { if (!event.currentTarget.matches(':focus-within')) tooltip.current?.hidePopover(); }}
            onFocus={() => tooltip.current?.showPopover()}
            onBlur={event => { if (!event.currentTarget.matches(':hover') && !event.currentTarget.contains(event.relatedTarget)) tooltip.current?.hidePopover(); }}>
            {children ? <>
                <label className={styles.label} htmlFor={id}
                    tabIndex={children.props.disabled ? 0 : undefined}
                    aria-describedby={children.props.disabled ? description : undefined}>{label}</label>
                <div className={styles.inputContainer}>
                    {cloneElement(children, { id, 'aria-describedby': [description, children.props['aria-describedby']].filter(Boolean).join(' ') })}
                </div>
            </> : <span className={styles.label} tabIndex={0} aria-describedby={description}>{label}</span>}
            <span ref={tooltip} popover="hint" role="tooltip" id={description}
                className={styles.tooltip} style={{ positionAnchor: anchor }}>{disabledReason ?? help[id]}</span>
        </div>
    );
}
