use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{
    app_state::{AppState, Sam3ModelHandle},
    domain::{
        jobs::JobPhase,
        paths::{parse_mixed_path, MixedPathParts},
        requests::{ProcessRequest, PromptSelection},
    },
    error::AppError,
    imaging::{
        annotations::{
            annotation_samples_for_image, annotation_samples_for_video, default_annotations,
            fill_prompt_gaps, AnnotationPoint, VolumeShape,
        },
        preprocess::{stage_input_frames_with_progress, PreparedFrame, PreparedFrameEncoding},
        tiff_io::{inspect_volume, read_volume_frames, VolumeInput},
    },
    inference::{
        candle_sam3::{load_sam3_handle, CandleSam3ImageSegmenter, CandleSam3VideoSegmenter},
        image::ImageSegmenter,
        polar_dp,
        video::{FrameSink, VideoFramePrompt, VideoSegmenter},
    },
    services::{
        progress::{report_frame, report_phase, ProgressSender},
        volume::{self, VolumeFileMapping},
    },
};

mod mask_output;
use mask_output::MaskOutput;

#[derive(Debug, Clone)]
pub struct PipelinePlan {
    pub host_source: String,
    pub host_output: MixedPathParts,
    pub volume_source: PathBuf,
    pub temp_volume_dir: PathBuf,
    pub volume_output: PathBuf,
}

#[derive(Debug, Clone)]
pub struct PreparedPipelineInput {
    pub plan: PipelinePlan,
    pub volume: VolumeInput,
    /// Sole trace geometry for per-frame component selection in both cleanup steps.
    pub annotation_points: Arc<[AnnotationPoint]>,
    /// Prepared spatial prompts shared by inference and overlays. The submitted concept applies stack-wide.
    pub prompts: Arc<[VideoFramePrompt]>,
    pub staged_frames: Vec<PreparedFrame>,
}

impl PipelinePlan {
    pub fn copy_to_volume_mappings(&self) -> Vec<VolumeFileMapping> {
        vec![VolumeFileMapping::new(self.host_source.clone(), "")]
    }

    pub fn copy_to_host_mappings(&self, request: &ProcessRequest) -> Vec<VolumeFileMapping> {
        let mut files = vec![VolumeFileMapping::new(
            self.host_output.raw.clone(),
            "Segmentation",
        )];
        let mut artifacts = Vec::new();
        if request.overlay_annotation_points {
            artifacts.push(annotation_overlay_path(&self.volume_output));
        }
        if request.repair_inconsistent_frames || request.input_window.is_some() {
            artifacts.push(frame_repair_report_path(&self.volume_output));
            if request.repair_inconsistent_frames && request.keep_unrepaired {
                artifacts.push(unrepaired_mask_path(&self.volume_output));
            }
        }
        artifacts.push(prompt_metadata_path(&self.volume_output));
        for artifact in artifacts {
            let file_name = artifact
                .file_name()
                .and_then(|name| name.to_str())
                .expect("artifact filename derives from a UTF-8 request path");
            files.push(VolumeFileMapping::new(
                self.host_output.with_file_name(file_name),
                "Segmentation",
            ));
        }
        files
    }
}

pub fn plan(state: &AppState, request: &ProcessRequest) -> Result<PipelinePlan, AppError> {
    let input = parse_mixed_path(&request.file_path)?;
    let output = parse_mixed_path(&request.output_file)?;
    let plugin_root = state.config().plugin_root();

    Ok(PipelinePlan {
        host_source: input.raw,
        volume_source: plugin_root.join(&input.file_name),
        temp_volume_dir: plugin_root.join(format!("{}_temp", input.stem)),
        volume_output: plugin_root.join("Segmentation").join(&output.file_name),
        host_output: output,
    })
}

pub async fn prepare(
    state: &AppState,
    request: &ProcessRequest,
) -> Result<PreparedPipelineInput, AppError> {
    request.validate()?;

    let plan = plan(state, request)?;
    volume::copy_to_volume(
        state.http_client(),
        state.config(),
        &plan.copy_to_volume_mappings(),
    )
    .await?;
    let mut volume = inspect_volume(&plan.volume_source).await?;
    let frames = read_volume_frames(&plan.volume_source).await?;
    let annotations = volume.annotation_points.take();
    if matches!(request.prompt, PromptSelection::TextPoints(_))
        && annotations.as_ref().is_none_or(Vec::is_empty)
    {
        return Err(AppError::bad_request("Text + Points requires embedded trace annotations. Select Text for an unannotated stack."));
    }
    let mut annotation_points = annotations.unwrap_or_else(|| {
        default_annotations(
            VolumeShape {
                frames: volume.geometry.frames,
                height: volume.geometry.height,
                width: volume.geometry.width,
            },
            state.config().fallback_annotation_interval,
        )
    });
    if request.predictor_type == "VideoPredictor"
        && matches!(
            request.prompt,
            PromptSelection::Trace | PromptSelection::TextPoints(_)
        )
    {
        let added_prompts = fill_prompt_gaps(
            &mut annotation_points,
            volume.geometry.frames,
            request.max_prompt_gap,
        );
        tracing::info!(
            file_path = %request.file_path,
            max_prompt_gap = ?request.max_prompt_gap,
            added_prompts,
            "Prepared video annotation prompts"
        );
    }
    let prompts = match (&request.prompt, request.predictor_type.as_str()) {
        (PromptSelection::Box(bounds), _) => {
            if bounds.right > volume.geometry.width || bounds.bottom > volume.geometry.height {
                return Err(AppError::bad_request("box_prompt extends outside frame 0"));
            }
            vec![VideoFramePrompt::FirstFrameBox(bounds.clone())]
        }
        (PromptSelection::Text(_), "VideoPredictor") => vec![VideoFramePrompt::TextSeed],
        (PromptSelection::Text(_), "ImagePredictor") => Vec::new(),
        (PromptSelection::Trace | PromptSelection::TextPoints(_), "ImagePredictor") => {
            annotation_samples_for_image(&annotation_points, frames.len())
        }
        (PromptSelection::Trace | PromptSelection::TextPoints(_), "VideoPredictor") => {
            let mut frames = annotation_samples_for_video(&annotation_points, frames.len());
            if matches!(request.prompt, PromptSelection::TextPoints(_))
                && frames.first().is_none_or(|p| p.frame_index() != 0)
            {
                frames.insert(0, VideoFramePrompt::TextSeed);
            }
            frames
        }
        _ => unreachable!("validated by ProcessRequest::validate"),
    };
    tracing::info!(prompt = %serde_json::to_string(&request.prompt)?, "Prepared segmentation prompts");
    let frame_name_width = frame_name_width(frames.len());
    let encoding = stage_encoding(&request.predictor_type)?;
    let staged_frames = frames
        .into_iter()
        .enumerate()
        .map(|(index, frame)| PreparedFrame {
            frame,
            target: plan
                .temp_volume_dir
                .join(format!("{index:0frame_name_width$}")),
            encoding,
        })
        .collect();

    Ok(PreparedPipelineInput {
        plan,
        volume,
        annotation_points: annotation_points.into(),
        prompts: prompts.into(),
        staged_frames,
    })
}

pub async fn run(
    state: &AppState,
    request: Arc<ProcessRequest>,
    progress: &ProgressSender,
) -> Result<(), AppError> {
    request.validate()?;

    if request.model_type == polar_dp::METHOD {
        let prepared = Arc::new(prepare(state, &request).await?);
        report_phase(progress, JobPhase::Inference);
        tracing::info!(method = polar_dp::METHOD, settings = %polar_dp::settings(), "Starting CPU segmentation");
        let mut output = MaskOutput::new(prepared, request, progress)?;
        segment_image_frames(
            ImageMethod::Polar(polar_dp::PolarDp::default()),
            &mut output,
        )
        .await?;
        return finish_output(state, output).await;
    }
    let handle = model_handle_for_request(state, &request.model_type).await?;

    let prepared = Arc::new(prepare(state, &request).await?);
    if prepared.plan.temp_volume_dir.exists() {
        tokio::fs::remove_dir_all(&prepared.plan.temp_volume_dir).await?;
    }
    tokio::fs::create_dir_all(&prepared.plan.temp_volume_dir).await?;
    let result = run_prepared(state, &handle, &prepared, request, progress).await;
    let cleanup = tokio::fs::remove_dir_all(&prepared.plan.temp_volume_dir).await;
    match (result, cleanup) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error.into()),
        (Ok(()), Ok(())) => Ok(()),
    }
}

async fn run_prepared(
    state: &AppState,
    handle: &Arc<Sam3ModelHandle>,
    prepared: &Arc<PreparedPipelineInput>,
    request: Arc<ProcessRequest>,
    progress: &ProgressSender,
) -> Result<(), AppError> {
    stage_input_frames_with_progress(&prepared.staged_frames, |frame, total| {
        report_frame(progress, JobPhase::Transferring, frame, total)
    })
    .await?;
    report_phase(progress, JobPhase::Inference);

    let mut output = MaskOutput::new(prepared.clone(), request.clone(), progress)?;
    match request.predictor_type.as_str() {
        "ImagePredictor" => {
            let segmenter = CandleSam3ImageSegmenter::new(
                handle.clone(),
                request.prompt.concept().map(AsRef::as_ref),
            )?;
            segment_image_frames(ImageMethod::Model(&segmenter), &mut output).await?;
        }
        "VideoPredictor" => {
            let segmenter = CandleSam3VideoSegmenter {
                handle: handle.clone(),
                concept: request.prompt.concept().cloned(),
            };
            output = segmenter
                .segment_video(
                    &prepared.plan.temp_volume_dir,
                    prepared.prompts.clone(),
                    output,
                )
                .await?;
        }
        _ => unreachable!("validated by ProcessRequest::validate"),
    }
    finish_output(state, output).await
}

async fn finish_output(state: &AppState, output: MaskOutput) -> Result<(), AppError> {
    report_phase(&output.progress, JobPhase::Saving);
    let prepared = output.prepared.clone();
    let request = output.request.clone();
    let (classifications, input_window) = output.complete()?;
    let mut document = serde_json::json!({});
    if request.repair_inconsistent_frames {
        let report = classifications.as_ref().expect("repair emits a report");
        document = serde_json::to_value(&report)?;
        document["schema_version"] = 2.into();
        document["options"] = serde_json::json!({
            "repair_inconsistent_frames": request.repair_inconsistent_frames,
            "keep_unrepaired": request.keep_unrepaired,
        });
        document["summary"] = serde_json::to_value(report.summary())?;
        // Filter using runtime decisions, then log the same indexed output records
        // as the sidecar. Serialized values never drive repair or overlay behavior.
        let flagged_frames: Vec<_> = report
            .frames
            .iter()
            .enumerate()
            .filter(|(_, frame)| frame.is_flagged())
            .map(|(index, _)| &document["frames"][index])
            .collect();
        let recovered_anchors: Vec<_> = report
            .frames
            .iter()
            .enumerate()
            .filter(|(_, frame)| frame.anchor_recovered)
            .map(|(index, _)| &document["frames"][index])
            .collect();
        tracing::info!(
            output = %request.output_file,
            options = %document["options"],
            summary = %document["summary"],
            flagged_frames = %serde_json::to_string(&flagged_frames)?,
            recovered_anchors = %serde_json::to_string(&recovered_anchors)?,
            "inconsistent-frame repair complete"
        );
    } else if let Some(report) = &classifications {
        document = serde_json::to_value(report)?;
    }
    let input_window = input_window.as_ref();
    if let Some(report) = input_window {
        let summary = report.summary();
        tracing::info!(
            output = %request.output_file,
            resets = summary.resets,
            flag_resets = summary.flag_resets,
            prompt_resets = summary.prompt_resets,
            border_frames = summary.border_frames,
            border_fraction = summary.border_fraction,
            "input window feedback complete"
        );
        document["schema_version"] = 3.into();
        document["options"] = serde_json::json!({
            "keep_centerline_component": request.keep_centerline_component,
            "repair_inconsistent_frames": request.repair_inconsistent_frames,
            "keep_unrepaired": request.keep_unrepaired,
            "input_window": request.input_window,
        });
        document["input_window"] = serde_json::to_value(report)?;
        document["input_window"]["summary"] = serde_json::to_value(summary)?;
    }
    if classifications.is_some() || input_window.is_some() {
        tokio::fs::write(
            frame_repair_report_path(&prepared.plan.volume_output),
            serde_json::to_vec_pretty(&document)?,
        )
        .await?;
    }
    let prompt_json = if request.model_type == polar_dp::METHOD {
        let mut metadata = serde_json::to_value(&request.prompt)?;
        metadata["method"] = polar_dp::METHOD.into();
        metadata["settings"] = polar_dp::settings();
        serde_json::to_vec_pretty(&metadata)?
    } else {
        serde_json::to_vec_pretty(&request.prompt)?
    };
    tokio::fs::write(
        prompt_metadata_path(&prepared.plan.volume_output),
        prompt_json,
    )
    .await?;
    volume::copy_to_host(
        state.http_client(),
        state.config(),
        &prepared.plan.copy_to_host_mappings(&request),
    )
    .await?;
    Ok(())
}

async fn model_handle_for_request(
    state: &AppState,
    model_type: &str,
) -> Result<Arc<Sam3ModelHandle>, AppError> {
    let descriptor = state
        .config()
        .model_descriptor(model_type)
        .ok_or_else(|| AppError::bad_request(format!("Unknown model type: {model_type}")))?;
    if !matches!(descriptor.model_name, "sam3" | "medical_sam3") {
        return Err(AppError::bad_request(format!(
            "Unsupported SAM3 model type: {model_type}"
        )));
    }
    if let Some(handle) = state.sam3_handle(descriptor.model_name).await {
        return Ok(handle);
    }

    let checkpoint_path = state.config().checkpoint_path(descriptor.model_name);
    if !checkpoint_path.exists() {
        return Err(AppError::not_found(format!(
            "SAM3 checkpoint missing — download {} first",
            descriptor.checkpoint_file
        )));
    }

    let model_name = descriptor.model_name.to_string();
    let handle = tokio::task::spawn_blocking(move || {
        let device = inference_device()?;
        load_sam3_handle(model_name, &checkpoint_path, device)
    })
    .await
    .map_err(|e| AppError::internal(e.to_string()))??;

    Ok(state.set_sam3_handle(handle).await)
}

fn inference_device() -> Result<candle_core::Device, AppError> {
    #[cfg(feature = "cuda")]
    {
        let ordinal = crate::inference::candle_sam3::configured_cuda_ordinal();
        candle_core::Device::new_cuda(ordinal).map_err(|error| {
            AppError::internal(format!(
                "CUDA backend was requested but device {ordinal} is unavailable: {error}"
            ))
        })
    }

    #[cfg(not(feature = "cuda"))]
    {
        Ok(candle_core::Device::Cpu)
    }
}

enum ImageMethod<'a> {
    Model(&'a dyn ImageSegmenter),
    Polar(polar_dp::PolarDp),
}

async fn segment_image_frames(
    mut method: ImageMethod<'_>,
    output: &mut MaskOutput,
) -> Result<(), AppError> {
    let prepared = output.prepared.clone();
    let input_window = output.input_window();
    let mut prompts = prepared.prompts.iter().peekable();
    for (i, staged) in prepared.staged_frames.iter().enumerate() {
        let points = if prompts
            .peek()
            .is_some_and(|prompt| prompt.frame_index() == i)
        {
            prompts.next().expect("matching prepared prompt").points()
        } else {
            &[]
        };
        let mut windowed_frame;
        let frame = if let Some(controller) = &input_window {
            windowed_frame = staged.frame.clone();
            controller
                .lock()
                .map_err(|_| AppError::internal("Input window controller lock poisoned"))?
                .blank_frame(i, &mut windowed_frame)?;
            &windowed_frame
        } else {
            &staged.frame
        };
        let mask = match &mut method {
            ImageMethod::Model(model) => model.segment(frame, points).await?,
            ImageMethod::Polar(polar) => polar.segment(i, frame, points).await?,
        };
        output.push(i, mask)?;
    }
    Ok(())
}

fn frame_name_width(frame_count: usize) -> usize {
    frame_count.saturating_sub(1).to_string().len().max(1)
}

fn stage_encoding(predictor_type: &str) -> Result<PreparedFrameEncoding, AppError> {
    match predictor_type {
        "ImagePredictor" => Ok(PreparedFrameEncoding::Tiff),
        "VideoPredictor" => Ok(PreparedFrameEncoding::Jpeg),
        other => Err(AppError::bad_request(format!(
            "Unknown predictor type: {other}"
        ))),
    }
}

fn annotation_overlay_path(output_path: &Path) -> PathBuf {
    output_artifact_path(output_path, "annotation_overlay", None)
}

fn prompt_metadata_path(output_path: &Path) -> PathBuf {
    output_artifact_path(output_path, "prompt", Some("json"))
}

fn frame_repair_report_path(output_path: &Path) -> PathBuf {
    output_artifact_path(output_path, "frame_repair", Some("json"))
}

fn unrepaired_mask_path(output_path: &Path) -> PathBuf {
    output_artifact_path(output_path, "unrepaired", None)
}

fn output_artifact_path(output_path: &Path, suffix: &str, extension: Option<&str>) -> PathBuf {
    let extension = extension
        .or_else(|| output_path.extension().and_then(|value| value.to_str()))
        .unwrap_or("tif");
    let stem = output_path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("segmentation");
    output_path.with_file_name(format!("{stem}_{suffix}.{extension}"))
}

#[cfg(test)]
mod tests;
