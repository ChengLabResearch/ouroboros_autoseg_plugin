use std::path::Path;

use crate::{
    error::AppError,
    imaging::{
        cleanup::FrameRepairReport,
        input_window::InputWindowReport,
        overlay::{draw_overlay_marker, OverlayMarker},
        tiff_io::TiffWriter,
    },
    inference::{
        image::{FrameMask, PointPromptKind},
        video::VideoFramePrompt,
    },
};

pub async fn write_mask_stack(target: &Path, masks: &[FrameMask]) -> Result<(), AppError> {
    write_mask_stack_with_progress(target, masks, |_, _| {}).await
}

pub async fn write_mask_stack_with_progress<F>(
    target: &Path,
    masks: &[FrameMask],
    mut on_frame: F,
) -> Result<(), AppError>
where
    F: FnMut(usize, usize),
{
    validate_mask_stack(masks)?;
    let mut writer = TiffWriter::create(target)?;
    for (frame_index, mask) in masks.iter().enumerate() {
        writer.append(mask.width, mask.height, 1, &mask.pixels, None)?;
        on_frame(frame_index, masks.len());
    }
    Ok(())
}

fn validate_mask_stack(masks: &[FrameMask]) -> Result<(), AppError> {
    if masks.is_empty() {
        return Err(AppError::bad_request(
            "Mask stack must contain at least one frame",
        ));
    }

    let expected_width = masks[0].width;
    let expected_height = masks[0].height;
    for mask in masks {
        if (mask.width, mask.height) != (expected_width, expected_height) {
            return Err(AppError::bad_request(
                "Mask stack frames must all share the same geometry",
            ));
        }
        if mask.width.checked_mul(mask.height) != Some(mask.pixels.len()) {
            return Err(AppError::bad_request(
                "Mask pixels do not match the declared frame geometry",
            ));
        }
    }
    Ok(())
}

pub async fn write_annotation_overlay_stack(
    target: &Path,
    masks: &[FrameMask],
    prompts: &[VideoFramePrompt],
    intensity: u8,
    repair_report: Option<&FrameRepairReport>,
    input_window_report: Option<&InputWindowReport>,
) -> Result<(), AppError> {
    if input_window_report.is_some_and(|report| report.frames.len() != masks.len()) {
        return Err(AppError::bad_request(
            "Input window report must contain one record per mask frame",
        ));
    }
    validate_mask_stack(masks)?;
    let mut writer = TiffWriter::create(target)?;
    for (index, mask) in masks.iter().enumerate() {
        let mut pixels = mask.pixels.clone();
        draw_frame_overlay(
            index,
            &mut pixels,
            (mask.width, mask.height),
            prompts,
            intensity,
            repair_report,
            input_window_report,
        );
        writer.append(mask.width, mask.height, 1, &pixels, None)?;
    }
    Ok(())
}

pub(crate) fn draw_frame_overlay(
    frame_index: usize,
    pixels: &mut [u8],
    (width, height): (usize, usize),
    prompts: &[VideoFramePrompt],
    intensity: u8,
    repair_report: Option<&FrameRepairReport>,
    input_window_report: Option<&InputWindowReport>,
) {
    let prompt = prompts
        .binary_search_by_key(&frame_index, VideoFramePrompt::frame_index)
        .ok()
        .map(|i| &prompts[i]);
    if let Some(report) = input_window_report {
        draw_overlay_marker(
            pixels,
            width,
            height,
            0.0,
            0.0,
            if intensity == 96 { 95 } else { 96 },
            OverlayMarker::Rectangle(report.frames[frame_index].bounds),
        );
    }
    if let Some(prompt) = prompt {
        if let VideoFramePrompt::FirstFrameBox(bounds) = prompt {
            draw_overlay_marker(
                pixels,
                width,
                height,
                0.0,
                0.0,
                intensity,
                OverlayMarker::Rectangle(**bounds),
            );
        }
        for point in prompt.points() {
            let marker_intensity = if point.kind == PointPromptKind::Negative {
                if intensity == 64 {
                    63
                } else {
                    64
                }
            } else {
                intensity
            };
            draw_overlay_marker(
                pixels,
                width,
                height,
                point.x,
                point.y,
                marker_intensity,
                OverlayMarker::Prompt(point.kind),
            );
        }
    }
    if repair_report.is_some_and(|report| report.is_repaired(frame_index)) {
        // A fixed top-left X marks repaired frames even without prompts.
        // Draw it last so a prompt at this location cannot conceal repair.
        draw_overlay_marker(
            pixels,
            width,
            height,
            2.0,
            2.0,
            if intensity == 192 { 191 } else { 192 },
            OverlayMarker::RepairedFrame,
        );
    }
}

#[cfg(test)]
mod tests;
