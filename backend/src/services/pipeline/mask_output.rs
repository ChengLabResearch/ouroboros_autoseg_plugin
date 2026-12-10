use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use super::{annotation_overlay_path, unrepaired_mask_path, PreparedPipelineInput};
use crate::{
    domain::{jobs::JobPhase, requests::ProcessRequest},
    error::AppError,
    imaging::{
        cleanup::{
            recover_anchor, repair_runs, CleanupStats, FrameRepairReport, TraceHistory,
            ANCHOR_RECOVERY_RADIUS,
        },
        input_window::{InputWindowController, InputWindowReport, SharedInputWindow},
        output::draw_frame_overlay,
        tiff_io::TiffWriter,
    },
    inference::{image::FrameMask, video::FrameSink},
    services::progress::{report_frame, ProgressSender},
};

struct HeldRun {
    start: usize,
    components: Vec<Arc<FrameMask>>,
}

/// Both predictors hand ownership of each emitted mask to this writer. Only
/// trace feedback and pending repair runs can retain any mask pixels.
pub(super) struct MaskOutput {
    pub(super) prepared: Arc<PreparedPipelineInput>,
    pub(super) request: Arc<ProcessRequest>,
    primary: Option<TiffWriter>,
    unrepaired: Option<TiffWriter>,
    window: Option<SharedInputWindow>,
    history: TraceHistory,
    cleanup_stats: CleanupStats,
    held: VecDeque<HeldRun>,
    pub(super) progress: ProgressSender,
}

impl MaskOutput {
    pub(super) fn new(
        prepared: Arc<PreparedPipelineInput>,
        request: Arc<ProcessRequest>,
        progress: &ProgressSender,
    ) -> Result<Self, AppError> {
        let window = request
            .input_window
            .map(|options| {
                InputWindowController::new(
                    options,
                    prepared.annotation_points.clone(),
                    prepared.prompts.clone(),
                )
            })
            .transpose()?
            .map(|window| Arc::new(Mutex::new(window)));
        Ok(Self {
            prepared,
            request,
            primary: None,
            unrepaired: None,
            window,
            history: TraceHistory::default(),
            cleanup_stats: CleanupStats::default(),
            held: VecDeque::new(),
            progress: progress.clone(),
        })
    }

    pub(super) fn complete(
        mut self,
    ) -> Result<(Option<FrameRepairReport>, Option<InputWindowReport>), AppError> {
        let request = &self.request;
        let geometry = &self.prepared.volume.geometry;
        let count = self.primary.as_ref().map_or(0, TiffWriter::len);
        if count != geometry.frames || count == 0 {
            return Err(AppError::upstream(format!(
                "Inference returned {count} masks for {} staged frames",
                geometry.frames
            )));
        }
        let writer = self.primary.as_mut().expect("nonempty output");
        let mut window = self
            .window
            .as_ref()
            .map(|w| {
                w.lock()
                    .map_err(|_| AppError::internal("Input window controller lock poisoned"))
            })
            .transpose()?;
        let history = window
            .as_mut()
            .map_or(&mut self.history, |w| &mut w.history);
        history.latest = None;
        if request.repair_inconsistent_frames {
            flush_runs(&mut self.held, writer, &mut history.report, true)?;
        }
        let separate_report = request.repair_inconsistent_frames
            || (request.keep_centerline_component && window.is_some());
        let (report, window_report) = if let Some(w) = window.as_mut() {
            let (window_report, records) = w.finish_reporting(separate_report)?;
            (records, Some(window_report))
        } else {
            (
                request
                    .repair_inconsistent_frames
                    .then_some(self.history.report),
                None,
            )
        };
        if request.keep_centerline_component {
            let stats = self.cleanup_stats;
            tracing::info!(output = %request.output_file, frames_changed=stats.frames_changed, pixels_removed=stats.pixels_removed,
                seed_misses=stats.seed_misses, frames_without_seed=stats.frames_without_seed, "centre-line component cleanup complete");
        }
        if request.overlay_annotation_points {
            let mut overlay =
                TiffWriter::create(&annotation_overlay_path(&self.prepared.plan.volume_output))?;
            for i in 0..count {
                let mut pixels = writer.read_pixels(i)?;
                draw_frame_overlay(
                    i,
                    &mut pixels,
                    (geometry.width, geometry.height),
                    &self.prepared.prompts,
                    request.annotation_overlay_intensity,
                    report.as_ref(),
                    window_report.as_ref(),
                );
                overlay.append(geometry.width, geometry.height, 1, &pixels, None)?;
                report_frame(&self.progress, JobPhase::Saving, i, count);
            }
        }
        Ok((report, window_report))
    }
}

impl FrameSink for MaskOutput {
    fn input_window(&self) -> Option<SharedInputWindow> {
        self.window.clone()
    }

    fn push(&mut self, index: usize, mut mask: FrameMask) -> Result<(), AppError> {
        let request = &self.request;
        let geometry = &self.prepared.volume.geometry;
        let next = self.primary.as_ref().map_or(0, TiffWriter::len);
        if index != next || index >= geometry.frames {
            return Err(AppError::upstream(format!(
                "Expected output frame {next} of {}, received {index}",
                geometry.frames
            )));
        }
        if (mask.width, mask.height) != (geometry.width, geometry.height) {
            return Err(AppError::upstream(format!(
                "Inference mask {index} has geometry {}x{}, expected {}x{}",
                mask.width, mask.height, geometry.width, geometry.height
            )));
        }
        if mask.width.checked_mul(mask.height) != Some(mask.pixels.len()) {
            return Err(AppError::upstream(format!(
                "Inference mask {index} has {} pixels, expected {}",
                mask.pixels.len(),
                mask.width * mask.height
            )));
        }

        if self.window.is_none()
            && request.keep_centerline_component
            && !request.repair_inconsistent_frames
        {
            self.cleanup_stats +=
                self.history
                    .keep_frame(&mut mask, &self.prepared.annotation_points, index)?;
        }
        let raw = Arc::new(mask);
        let mut window = self
            .window
            .as_ref()
            .map(|w| {
                w.lock()
                    .map_err(|_| AppError::internal("Input window controller lock poisoned"))
            })
            .transpose()?;
        let history = if let Some(w) = window.as_mut() {
            w.observe(index, raw.clone())?;
            Some(&mut w.history)
        } else if request.repair_inconsistent_frames {
            self.history
                .observe(&raw, &self.prepared.annotation_points, index)?;
            Some(&mut self.history)
        } else {
            None
        };
        if self.primary.is_none() {
            self.primary = Some(TiffWriter::create(&self.prepared.plan.volume_output)?);
            if request.repair_inconsistent_frames && request.keep_unrepaired {
                self.unrepaired = Some(TiffWriter::create(&unrepaired_mask_path(
                    &self.prepared.plan.volume_output,
                ))?);
            }
        }
        let main = self.primary.as_mut().expect("opened output");
        if let Some(history) = history {
            let selected = history.latest.as_ref().expect("classified current frame");
            let before_repair = if request.keep_centerline_component
                && history.cleanup_stats.frames_without_seed == 0
            {
                selected
            } else {
                &raw
            };
            if request.keep_centerline_component {
                self.cleanup_stats += history.cleanup_stats.clone();
            }
            if let Some(writer) = &mut self.unrepaired {
                writer.append(raw.width, raw.height, 1, &before_repair.pixels, None)?;
            }
            let flagged =
                request.repair_inconsistent_frames && history.report.frames[index].is_flagged();
            let provisional = if request.repair_inconsistent_frames && !flagged {
                selected
            } else {
                before_repair
            };
            main.append(raw.width, raw.height, 1, &provisional.pixels, None)?;
            if flagged {
                if self
                    .held
                    .back()
                    .is_none_or(|run| run.start + run.components.len() != index)
                {
                    self.held.push_back(HeldRun {
                        start: index,
                        components: Vec::new(),
                    });
                }
                self.held
                    .back_mut()
                    .unwrap()
                    .components
                    .push(selected.clone());
            }
            if request.repair_inconsistent_frames {
                flush_runs(&mut self.held, main, &mut history.report, false)?;
            }
        } else {
            main.append(raw.width, raw.height, 1, &raw.pixels, None)?;
        }
        report_frame(&self.progress, JobPhase::Inference, index, geometry.frames);
        Ok(())
    }
}

/// Close each initially flagged run using the original global recovery window.
/// Good bracket frames already live on disk and never need a retained copy.
fn flush_runs(
    held: &mut VecDeque<HeldRun>,
    writer: &mut TiffWriter,
    report: &mut FrameRepairReport,
    eof: bool,
) -> Result<(), AppError> {
    while let Some(run) = held.front() {
        let right = run.start + run.components.len();
        if !eof && report.frames.len() <= right + ANCHOR_RECOVERY_RADIUS {
            break;
        }
        let run = held.pop_front().unwrap();
        let sample = &run.components[0];
        let (width, height, encoding) = (sample.width, sample.height, sample.encoding);
        let mut load = |index| -> Result<FrameMask, AppError> {
            Ok(FrameMask {
                width,
                height,
                encoding,
                pixels: writer.read_pixels(index)?,
            })
        };
        let left = run.start.saturating_sub(1);
        let mut bracket = Vec::with_capacity(run.components.len() + 2);
        if left < run.start {
            bracket.push(load(left)?);
        }
        bracket.extend(run.components.into_iter().map(Arc::unwrap_or_clone));
        if right < report.frames.len() {
            bracket.push(load(right)?);
        }
        for i in run.start..right {
            recover_anchor(report, i);
        }
        let end = left + bracket.len();
        repair_runs(&mut bracket, &mut report.frames[left..end]);
        for index in run.start..right {
            writer.overwrite(index, &bracket[index - left].pixels)?;
        }
    }
    Ok(())
}
