use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use axum::{extract::State, http::StatusCode, routing::post, Json, Router};
use serde_json::{json, Value};
use tracing::instrument::WithSubscriber;

use super::{
    annotation_overlay_path, finish_output, inference_device, plan, prepare, run,
    segment_image_frames, MaskOutput, PreparedPipelineInput,
};
use crate::{
    app_state::AppState,
    config::AppConfig,
    domain::requests::{InputWindowOptions, ProcessRequest},
    error::AppError,
    imaging::{
        annotations::{annotation_samples_for_video, AnnotationOrigin},
        cleanup::{keep_centerline_components, repair_inconsistent_frames},
        input_window::InputWindowController,
        preprocess::PreparedFrameEncoding,
        tiff_io::{read_volume_frames, write_tiff_pages, ImageFrame, WritableTiffPage},
    },
    inference::image::{FrameMask, ImageSegmenter, PointPrompt},
};
use crate::{inference::video::FrameSink, services::progress::ProgressSender};
use uuid::Uuid;

async fn stream_fixture(
    state: &AppState,
    prepared: &PreparedPipelineInput,
    request: &ProcessRequest,
    masks: &[FrameMask],
    progress: &ProgressSender,
) -> Result<(), AppError> {
    let mut output = MaskOutput::new(
        Arc::new(prepared.clone()),
        Arc::new(request.clone()),
        progress,
    )?;
    for (i, mask) in masks.iter().enumerate() {
        if let Some(window) = output.input_window() {
            window
                .lock()
                .unwrap()
                .blank_frame(i, &mut prepared.staged_frames[i].frame.clone())?;
        }
        output.push(i, mask.clone())?;
    }
    finish_output(state, output).await
}

fn validate_video_masks(
    masks: &[FrameMask],
    prepared: &PreparedPipelineInput,
) -> Result<(), AppError> {
    let (tx, _rx) = crate::services::progress::channel();
    let request = sample_request("VideoPredictor");
    let mut output = MaskOutput::new(Arc::new(prepared.clone()), Arc::new(request.clone()), &tx)?;
    for (i, mask) in masks.iter().enumerate() {
        output.push(i, mask.clone())?;
    }
    output.complete().map(|_| ())
}

fn unique_temp_dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!("ouroboros-rust-phase3-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&path).expect("create temp dir");
    path
}

fn test_state(root: PathBuf) -> AppState {
    test_state_with_volume_server(root, "http://127.0.0.1:3001")
}

fn test_state_with_volume_server(root: PathBuf, volume_server_url: &str) -> AppState {
    let plugin_name = "sam3-segmentation".to_string();
    AppState::new(AppConfig {
        plugin_name: plugin_name.clone(),
        volume_name: "ouroboros-volume".to_string(),
        volume_server_url: volume_server_url.to_string(),
        huggingface_base_url: "https://huggingface.co".to_string(),
        checkpoint_dir: root.join(&plugin_name).join("chkpts"),
        internal_volume_path: root,
        fallback_annotation_interval: 200,
        bind_address: "127.0.0.1:8686".parse().expect("valid socket"),
    })
    .expect("state")
}

fn sample_request(predictor_type: &str) -> ProcessRequest {
    ProcessRequest {
        file_path: r#"C:\data\input-stack.tif"#.to_string(),
        output_file: r#"/host/output/segmented.tif"#.to_string(),
        model_type: "sam3".to_string(),
        predictor_type: predictor_type.to_string(),
        prompt: Default::default(),
        max_prompt_gap: None,
        input_window: None,
        overlay_annotation_points: false,
        keep_centerline_component: false,
        repair_inconsistent_frames: false,
        keep_unrepaired: false,
        annotation_overlay_intensity: 127,
    }
}

fn write_input_volume(path: &Path, description: Option<&str>) {
    write_tiff_pages(
        path,
        &[
            WritableTiffPage {
                width: 4,
                height: 2,
                channels: 1,
                pixels: vec![0, 1, 2, 3, 4, 5, 6, 7],
                description: description.map(str::to_string),
            },
            WritableTiffPage {
                width: 4,
                height: 2,
                channels: 1,
                pixels: vec![8, 9, 10, 11, 12, 13, 14, 15],
                description: None,
            },
        ],
    )
    .expect("write input volume");
}

// Exercise the same HTTP boundary as the packaged host. The virtual Windows
// host paths map to real fixture files; a successful response requires a copy.
struct VolumeFixture {
    state: AppState,
    host_input: PathBuf,
    host_outputs: PathBuf,
    requests: Arc<Mutex<Vec<(String, Value)>>>,
    server: tokio::task::JoinHandle<()>,
    _root: tempfile::TempDir,
}

#[derive(Clone)]
struct VolumeFixtureState {
    plugin_root: PathBuf,
    host_input: PathBuf,
    host_outputs: PathBuf,
    requests: Arc<Mutex<Vec<(String, Value)>>>,
    fail_operation: Option<&'static str>,
}

impl VolumeFixture {
    fn start(description: Option<&str>, fail_operation: Option<&'static str>) -> Self {
        let root = tempfile::tempdir().expect("fixture directory");
        let host_input = root.path().join("host-input.tif");
        write_input_volume(&host_input, description);
        let host_outputs = root.path().join("host-outputs");
        let volume_root = root.path().join("volume");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route(
                "/copy-to-volume",
                post(|State(state), Json(body)| async move {
                    fixture_copy(state, "copy-to-volume", body)
                }),
            )
            .route(
                "/copy-first-frame-to-volume",
                post(|State(state), Json(body)| async move {
                    fixture_copy(state, "copy-first-frame-to-volume", body)
                }),
            )
            .route(
                "/copy-to-host",
                post(|State(state), Json(body)| async move {
                    fixture_copy(state, "copy-to-host", body)
                }),
            )
            .with_state(VolumeFixtureState {
                plugin_root: volume_root.join("sam3-segmentation"),
                host_input: host_input.clone(),
                host_outputs: host_outputs.clone(),
                requests: requests.clone(),
                fail_operation,
            });
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind fixture server");
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let address = listener.local_addr().expect("fixture address");
        let server = tokio::spawn(async move {
            axum::Server::from_tcp(listener)
                .expect("fixture server")
                .serve(app.into_make_service())
                .await
                .expect("serve volume operations");
        });
        Self {
            state: test_state_with_volume_server(volume_root, &format!("http://{address}")),
            host_input,
            host_outputs,
            requests,
            server,
            _root: root,
        }
    }

    fn requests(&self) -> Vec<(String, Value)> {
        self.requests.lock().expect("recorded requests").clone()
    }
}

impl Drop for VolumeFixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn fixture_copy(state: VolumeFixtureState, operation: &str, body: Value) -> (StatusCode, String) {
    state
        .requests
        .lock()
        .expect("record request")
        .push((operation.into(), body.clone()));
    if state.fail_operation == Some(operation) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("fixture {operation} failed"),
        );
    }
    assert_eq!(body["volumeName"], "ouroboros-volume");
    assert_eq!(body["pluginFolderName"], "sam3-segmentation");
    for mapping in body["files"].as_array().expect("file mappings") {
        let host_path = mapping["sourcePath"].as_str().expect("host path");
        let target = mapping["targetPath"].as_str().expect("volume subdirectory");
        // Simulate Node's native Windows basename at the host boundary without
        // borrowing the Rust implementation under test.
        let basename = host_path.rsplit(['\\', '/']).next().expect("basename");
        let volume_path = state.plugin_root.join(target).join(basename);
        if operation == "copy-first-frame-to-volume" {
            assert_eq!(host_path, r"C:\data\input-stack.tif");
            assert!(target.starts_with("box-preview-"));
            let frame = crate::imaging::tiff_io::read_first_volume_frame(&state.host_input)
                .expect("fixture input page");
            write_tiff_pages(
                &volume_path,
                &[WritableTiffPage {
                    width: frame.width,
                    height: frame.height,
                    channels: frame.channels,
                    pixels: frame.pixels,
                    description: None,
                }],
            )
            .expect("fixture first-page delivery");
            assert!(
                volume_path.metadata().unwrap().len() < state.host_input.metadata().unwrap().len()
            );
            continue;
        }
        let (source, destination) = if operation == "copy-to-volume" {
            assert_eq!(host_path, r"C:\data\input-stack.tif");
            assert!(target.is_empty());
            (state.host_input.clone(), volume_path)
        } else {
            assert_eq!(target, "Segmentation");
            (volume_path, state.host_outputs.join(basename))
        };
        std::fs::create_dir_all(destination.parent().expect("destination parent"))
            .expect("create copy destination");
        if let Err(error) = std::fs::copy(&source, &destination) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("fixture copy failed: {error}"),
            );
        }
    }
    (StatusCode::OK, "Files copied successfully.".into())
}

#[tokio::test]
async fn plan_matches_python_volume_mapping_semantics() {
    let state = test_state(PathBuf::from("/tmp/ouroboros-volume"));
    let request = sample_request("ImagePredictor");

    let plan = plan(&state, &request).expect("plan");

    assert_eq!(
        plan.volume_source,
        PathBuf::from("/tmp/ouroboros-volume/sam3-segmentation/input-stack.tif")
    );
    assert_eq!(
        plan.temp_volume_dir,
        PathBuf::from("/tmp/ouroboros-volume/sam3-segmentation/input-stack_temp")
    );
    assert_eq!(
        plan.volume_output,
        PathBuf::from("/tmp/ouroboros-volume/sam3-segmentation/Segmentation/segmented.tif")
    );
    assert_eq!(
        plan.copy_to_volume_mappings()[0].source_path,
        r#"C:\data\input-stack.tif"#
    );
    assert_eq!(plan.copy_to_volume_mappings()[0].target_path, "");
    assert_eq!(
        plan.copy_to_host_mappings(&request)[0].source_path,
        "/host/output/segmented.tif"
    );
    assert_eq!(
        plan.copy_to_host_mappings(&request)[0].target_path,
        "Segmentation"
    );
}

#[tokio::test]
async fn prepare_uses_metadata_annotations_and_video_jpeg_targets() {
    let fixture = VolumeFixture::start(
        Some(r#"{"annotation_points": [[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]]}"#),
        None,
    );
    let state = &fixture.state;
    let plugin_root = state.config().plugin_root();
    assert!(!plugin_root.join("input-stack.tif").exists());

    let prepared = prepare(&state, &sample_request("VideoPredictor"))
        .await
        .expect("prepare pipeline input");

    assert_eq!(prepared.volume.geometry.frames, 2);
    assert_eq!(prepared.annotation_points.len(), 2);
    assert_eq!(prepared.annotation_points[0].x, 1.0);
    assert_eq!(prepared.annotation_points[1].y, 4.0);
    assert!(prepared.volume.annotation_points.is_none());
    assert!(prepared
        .annotation_points
        .iter()
        .all(|point| point.origin == AnnotationOrigin::Metadata));
    assert_eq!(prepared.staged_frames.len(), 2);
    assert_eq!(
        prepared.staged_frames[0].encoding,
        PreparedFrameEncoding::Jpeg
    );
    assert_eq!(
        prepared.staged_frames[0].target,
        plugin_root.join("input-stack_temp").join("0")
    );
}

#[tokio::test]
async fn prepared_prompts_feed_both_adapters_and_exact_overlay_without_changing_masks() {
    use crate::inference::{
        candle_sam3_helpers::{build_geometry_prompt, build_session_prompt},
        image::PointPromptKind,
    };

    for predictor in ["VideoPredictor", "ImagePredictor"] {
        let fixture = VolumeFixture::start(None, None);
        let pages = (0..11)
            .map(|index| WritableTiffPage {
                width: 64,
                height: 64,
                channels: 1,
                pixels: vec![index; 64 * 64],
                description: (index == 0).then(|| {
                    r#"{"annotation_points": [[30.0, 32.0, 2.0], [34.0, 32.0, 8.0]]}"#.to_owned()
                }),
            })
            .collect::<Vec<_>>();
        write_tiff_pages(&fixture.host_input, &pages).unwrap();
        let mut request = sample_request(predictor);
        request.max_prompt_gap = Some(3);
        request.overlay_annotation_points = true;
        let prepared = prepare(&fixture.state, &request).await.unwrap();
        let expected_frames = if predictor == "VideoPredictor" {
            vec![2, 5, 8]
        } else {
            (0..11).collect()
        };
        assert_eq!(
            prepared
                .prompts
                .iter()
                .map(|p| p.frame_index())
                .collect::<Vec<_>>(),
            expected_frames
        );
        for prompt in prepared.prompts.iter() {
            assert_eq!(prompt.points().len(), 1);
            assert!(matches!(
                prompt.points()[0].kind,
                PointPromptKind::Positive(_)
            ));
            let session = build_session_prompt(prompt, None, 64, 64);
            let geometry =
                build_geometry_prompt(prompt.points(), 64, 64, &candle_core::Device::Cpu).unwrap();
            let labels = vec![1];
            assert_eq!(session.point_labels.unwrap(), labels);
            assert_eq!(
                geometry.point_labels.unwrap().to_vec2::<u32>().unwrap()[0],
                labels
            );
        }

        let masks = vec![
            FrameMask {
                encoding: Default::default(),
                width: 64,
                height: 64,
                pixels: vec![255; 64 * 64]
            };
            11
        ];
        let (progress, _receiver) = tokio::sync::mpsc::unbounded_channel();
        stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
            .await
            .unwrap();
        let primary = read_volume_frames(&prepared.plan.volume_output)
            .await
            .unwrap();
        let overlay = read_volume_frames(&annotation_overlay_path(&prepared.plan.volume_output))
            .await
            .unwrap();
        for (index, frame) in overlay.iter().enumerate() {
            assert!(primary[index].pixels.iter().all(|&pixel| pixel == 255));
            assert!(masks[index].pixels.iter().all(|&pixel| pixel == 255));
            if expected_frames.contains(&index) {
                assert!(
                    frame.pixels.contains(&127),
                    "positive marker on prompted frame"
                );
            } else {
                assert_eq!(
                    frame.pixels, primary[index].pixels,
                    "unprompted frame {index}"
                );
            }
        }
    }
}

#[tokio::test]
async fn prepare_fills_video_gaps_after_metadata_or_fallback_and_image_requests_are_unchanged() {
    for (metadata, predictor, max_gap, expected_frames, expected_added) in [
        (true, "VideoPredictor", None, vec![2, 8], 0),
        (true, "VideoPredictor", Some(0), vec![2, 8], 0),
        (true, "VideoPredictor", Some(3), vec![2, 5, 8], 1),
        (true, "ImagePredictor", Some(3), vec![2, 8], 0),
        (false, "VideoPredictor", Some(3), vec![0, 3, 5, 8, 10], 3),
        (false, "ImagePredictor", Some(3), vec![0, 10], 0),
    ] {
        let fixture = VolumeFixture::start(None, None);
        let description =
            metadata.then_some(r#"{"annotation_points": [[2.0, 2.0, 2.0], [6.0, 6.0, 8.0]]}"#);
        let pages = (0..11)
            .map(|index| WritableTiffPage {
                width: 9,
                height: 9,
                channels: 1,
                pixels: vec![index; 81],
                description: if index == 0 {
                    description.map(str::to_owned)
                } else {
                    None
                },
            })
            .collect::<Vec<_>>();
        write_tiff_pages(&fixture.host_input, &pages).expect("write annotated stack");
        let mut request = sample_request(predictor);
        request.max_prompt_gap = max_gap;

        let prepared = prepare(&fixture.state, &request)
            .await
            .expect("prepare prompts");
        assert!(
            prepared.volume.annotation_points.is_none(),
            "prepared annotations have one owner"
        );
        let prompts = annotation_samples_for_video(&prepared.annotation_points, 11);
        assert_eq!(
            prompts
                .iter()
                .map(|prompt| prompt.frame_index())
                .collect::<Vec<_>>(),
            expected_frames
        );
        assert_eq!(
            prepared
                .annotation_points
                .iter()
                .filter(|point| point.origin == AnnotationOrigin::GapFill)
                .count(),
            expected_added
        );
        assert_eq!(
            prepared.annotation_points[0].origin,
            if metadata {
                AnnotationOrigin::Metadata
            } else {
                AnnotationOrigin::Fallback
            }
        );
        if metadata {
            assert_eq!(
                (
                    prepared.annotation_points[0].x,
                    prepared.annotation_points[0].z
                ),
                (2.0, 2.0)
            );
            assert_eq!(
                (
                    prepared.annotation_points[1].y,
                    prepared.annotation_points[1].z
                ),
                (6.0, 8.0)
            );
        }
        if expected_added > 0 {
            let middle = prompts
                .iter()
                .find(|prompt| prompt.frame_index() == 5)
                .unwrap();
            assert_eq!((middle.points()[0].x, middle.points()[0].y), (4.0, 4.0));
        }
    }
}

#[tokio::test]
async fn prepare_copies_windows_host_input_before_reading_missing_or_stale_volume() {
    for stale in [false, true] {
        let fixture = VolumeFixture::start(None, None);
        let volume_source = fixture.state.config().plugin_root().join("input-stack.tif");
        if stale {
            std::fs::create_dir_all(volume_source.parent().unwrap()).expect("volume directory");
            std::fs::write(&volume_source, b"stale invalid TIFF").expect("stale input");
        } else {
            assert!(!volume_source.exists());
        }

        let prepared = prepare(&fixture.state, &sample_request("ImagePredictor"))
            .await
            .expect("transfer supplies current input before TIFF inspection");

        assert_eq!(
            fixture.requests(),
            vec![(
                "copy-to-volume".into(),
                json!({
                    "volumeName": "ouroboros-volume",
                    "pluginFolderName": "sam3-segmentation",
                    "files": [{ "sourcePath": r"C:\data\input-stack.tif", "targetPath": "" }]
                })
            )]
        );
        assert_eq!(prepared.volume.source, volume_source);
        assert_eq!(
            prepared.staged_frames[0].frame.pixels,
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            std::fs::read(&volume_source).expect("copied input"),
            std::fs::read(&fixture.host_input).expect("host input"),
        );
    }
}

#[tokio::test]
async fn prepare_propagates_copy_failure_even_when_a_volume_input_exists() {
    for stale in [false, true] {
        let fixture = VolumeFixture::start(None, Some("copy-to-volume"));
        let volume_source = fixture.state.config().plugin_root().join("input-stack.tif");
        if stale {
            std::fs::create_dir_all(volume_source.parent().unwrap()).expect("volume directory");
            write_input_volume(&volume_source, None);
        }
        let before = std::fs::read(&volume_source).ok();

        let error = prepare(&fixture.state, &sample_request("ImagePredictor"))
            .await
            .expect_err("failed host transfer must not fall back to cached volume input");

        assert!(
            error.to_string().contains("fixture copy-to-volume failed"),
            "{error}"
        );
        assert_eq!(fixture.requests().len(), 1);
        assert_eq!(fixture.requests()[0].0, "copy-to-volume");
        assert_eq!(std::fs::read(&volume_source).ok(), before);
    }
}

#[tokio::test]
async fn save_masks_delivers_primary_and_requested_overlay_to_windows_host() {
    for overlay in [false, true] {
        let fixture = VolumeFixture::start(None, None);
        let mut request = sample_request("ImagePredictor");
        request.output_file = r"C:\Data Set\output\segmented.tif".into();
        request.overlay_annotation_points = overlay;
        let prepared = prepare(&fixture.state, &request)
            .await
            .expect("prepare input");
        let masks = vec![
            FrameMask {
                encoding: Default::default(),
                width: 4,
                height: 2,
                pixels: vec![0; 8],
            },
            FrameMask {
                encoding: Default::default(),
                width: 4,
                height: 2,
                pixels: vec![255; 8],
            },
        ];
        let (progress, _receiver) = crate::services::progress::channel();
        assert!(!fixture.host_outputs.exists());
        assert!(!prepared.plan.volume_output.exists());

        stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
            .await
            .expect("write output before requesting host delivery");

        let mut files = vec![json!({
            "sourcePath": r"C:\Data Set\output\segmented.tif", "targetPath": "Segmentation"
        })];
        if overlay {
            files.push(json!({
                "sourcePath": r"C:\Data Set\output\segmented_annotation_overlay.tif",
                "targetPath": "Segmentation"
            }));
        }
        files.push(json!({"sourcePath": r"C:\Data Set\output\segmented_prompt.json", "targetPath": "Segmentation"}));
        let requests = fixture.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].0, "copy-to-volume");
        assert_eq!(
            requests[1],
            (
                "copy-to-host".into(),
                json!({
                    "volumeName": "ouroboros-volume", "pluginFolderName": "sam3-segmentation",
                    "files": files
                })
            )
        );
        let host_output = fixture.host_outputs.join("segmented.tif");
        assert_eq!(
            std::fs::read(&host_output).expect("delivered primary mask"),
            std::fs::read(&prepared.plan.volume_output).expect("volume primary mask"),
        );
        let frames = read_volume_frames(&host_output)
            .await
            .expect("delivered valid TIFF");
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].pixels, masks[0].pixels);
        assert_eq!(frames[1].pixels, masks[1].pixels);
        let host_overlay = fixture
            .host_outputs
            .join("segmented_annotation_overlay.tif");
        assert_eq!(host_overlay.exists(), overlay);
        if overlay {
            assert_eq!(
                std::fs::read(&host_overlay).expect("delivered overlay"),
                std::fs::read(annotation_overlay_path(&prepared.plan.volume_output))
                    .expect("volume overlay"),
            );
            let overlay_frames = read_volume_frames(&host_overlay)
                .await
                .expect("overlay TIFF");
            assert!(overlay_frames[0]
                .pixels
                .contains(&request.annotation_overlay_intensity));
        }
    }
}

#[tokio::test]
async fn save_masks_propagates_host_delivery_failure_and_retains_volume_output() {
    let fixture = VolumeFixture::start(None, Some("copy-to-host"));
    let request = sample_request("ImagePredictor");
    let prepared = prepare(&fixture.state, &request)
        .await
        .expect("prepare input");
    let masks = vec![
        FrameMask {
            encoding: Default::default(),
            width: 4,
            height: 2,
            pixels: vec![255; 8]
        };
        2
    ];
    let (progress, _receiver) = crate::services::progress::channel();

    let error = stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
        .await
        .expect_err("saving must fail when host delivery fails");

    assert!(
        error.to_string().contains("fixture copy-to-host failed"),
        "{error}"
    );
    assert!(prepared.plan.volume_output.is_file());
    assert!(!fixture.host_outputs.join("segmented.tif").exists());
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].0, "copy-to-volume");
    assert_eq!(requests[1].0, "copy-to-host");
}

#[tokio::test]
async fn prepare_generates_default_annotations_for_missing_metadata() {
    let fixture = VolumeFixture::start(None, None);
    let state = &fixture.state;

    let prepared = prepare(&state, &sample_request("ImagePredictor"))
        .await
        .expect("prepare pipeline input");

    assert_eq!(prepared.annotation_points.len(), 2);
    assert_eq!(prepared.annotation_points[0].x, 2.0);
    assert_eq!(prepared.annotation_points[0].y, 1.0);
    assert_eq!(prepared.annotation_points[0].z, 0.0);
    assert_eq!(prepared.annotation_points[1].z, 1.0);
    assert_eq!(
        prepared.staged_frames[0].encoding,
        PreparedFrameEncoding::Tiff
    );
}

#[tokio::test]
async fn validate_video_masks_accepts_expected_frame_count_and_geometry() {
    let fixture = VolumeFixture::start(None, None);
    let state = &fixture.state;
    let prepared = prepare(&state, &sample_request("VideoPredictor"))
        .await
        .expect("prepare pipeline input");
    let masks = vec![
        FrameMask {
            encoding: Default::default(),
            width: 4,
            height: 2,
            pixels: vec![0; 8],
        },
        FrameMask {
            encoding: Default::default(),
            width: 4,
            height: 2,
            pixels: vec![255; 8],
        },
    ];

    validate_video_masks(&masks, &prepared).expect("valid video masks");
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cpu_build_selects_cpu_without_cuda_initialization() {
    assert!(inference_device().expect("CPU device").is_cpu());
}

#[tokio::test]
async fn validate_video_masks_rejects_frame_count_geometry_and_pixels() {
    let fixture = VolumeFixture::start(None, None);
    let state = &fixture.state;
    let prepared = prepare(&state, &sample_request("VideoPredictor"))
        .await
        .expect("prepare pipeline input");

    let frame_count_error = validate_video_masks(
        &[FrameMask {
            encoding: Default::default(),
            width: 4,
            height: 2,
            pixels: vec![0; 8],
        }],
        &prepared,
    )
    .expect_err("frame count mismatch");
    assert!(
        frame_count_error
            .to_string()
            .contains("returned 1 masks for 2 staged frames"),
        "{frame_count_error}"
    );

    let geometry_error = validate_video_masks(
        &[
            FrameMask {
                encoding: Default::default(),
                width: 3,
                height: 2,
                pixels: vec![0; 6],
            },
            FrameMask {
                encoding: Default::default(),
                width: 4,
                height: 2,
                pixels: vec![0; 8],
            },
        ],
        &prepared,
    )
    .expect_err("geometry mismatch");
    assert!(
        geometry_error.to_string().contains("expected 4x2"),
        "{geometry_error}"
    );

    let pixel_error = validate_video_masks(
        &[
            FrameMask {
                encoding: Default::default(),
                width: 4,
                height: 2,
                pixels: vec![0; 7],
            },
            FrameMask {
                encoding: Default::default(),
                width: 4,
                height: 2,
                pixels: vec![0; 8],
            },
        ],
        &prepared,
    )
    .expect_err("pixel length mismatch");
    assert!(
        pixel_error.to_string().contains("has 7 pixels, expected 8"),
        "{pixel_error}"
    );
}

#[tokio::test]
async fn run_requires_downloaded_sam3_checkpoint_before_staging() {
    let root = unique_temp_dir();
    let state = test_state(root.clone());
    let plugin_root = state.config().plugin_root();
    std::fs::create_dir_all(&plugin_root).expect("create plugin root");
    write_input_volume(&plugin_root.join("input-stack.tif"), None);

    let (progress, _receiver) = crate::services::progress::channel();
    let error = run(
        &state,
        Arc::new(sample_request("ImagePredictor")),
        &progress,
    )
    .await
    .expect_err("run without downloaded model should fail");

    assert!(
        error.to_string().contains("SAM3 checkpoint missing"),
        "unexpected error: {error}"
    );
    // Staging should not have happened since the model availability check is first.
    assert!(!plugin_root.join("input-stack_temp").exists());
}

#[test]
fn annotation_overlay_path_keeps_primary_output_clean() {
    assert_eq!(
        annotation_overlay_path(Path::new("/tmp/Segmentation/segmented.tif")),
        PathBuf::from("/tmp/Segmentation/segmented_annotation_overlay.tif")
    );
}

#[test]
fn cleanup_request_defaults_off_and_accepts_opt_in() {
    let mut json = json!({
        "file_path": "input.tif", "output_file": "output.tif",
        "model_type": "sam3", "predictor_type": "ImagePredictor"
    });
    let request: ProcessRequest = serde_json::from_value(json.clone()).unwrap();
    assert!(!request.keep_centerline_component);
    json["keep_centerline_component"] = json!(true);
    let request: ProcessRequest = serde_json::from_value(json).unwrap();
    assert!(request.keep_centerline_component);
}

#[tokio::test]
async fn cleanup_applies_to_both_predictors_before_primary_and_overlay_delivery() {
    for predictor in ["ImagePredictor", "VideoPredictor"] {
        for enabled in [false, true] {
            let fixture = VolumeFixture::start(
                Some(r#"{"annotation_points": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]}"#),
                None,
            );
            let mut request = sample_request(predictor);
            request.keep_centerline_component = enabled;
            request.overlay_annotation_points = true;
            let prepared = prepare(&fixture.state, &request).await.unwrap();
            let masks = vec![
                FrameMask {
                    encoding: Default::default(),
                    width: 4,
                    height: 2,
                    pixels: vec![255, 0, 0, 0, 0, 0, 0, 255],
                };
                2
            ];
            let (progress, _receiver) = crate::services::progress::channel();
            stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
                .await
                .unwrap();
            let output = read_volume_frames(&fixture.host_outputs.join("segmented.tif"))
                .await
                .unwrap();
            let overlay = read_volume_frames(
                &fixture
                    .host_outputs
                    .join("segmented_annotation_overlay.tif"),
            )
            .await
            .unwrap();
            for frame in 0..2 {
                assert_eq!(
                    output[frame].pixels.iter().filter(|&&p| p != 0).count(),
                    if enabled { 1 } else { 2 }
                );
                assert_eq!(output[frame].pixels[0], 255);
                assert_eq!(output[frame].pixels[7], if enabled { 0 } else { 255 });
                assert_eq!(overlay[frame].pixels[0], 127);
                assert_eq!(overlay[frame].pixels[7], output[frame].pixels[7]);
            }
        }
    }
}

#[tokio::test]
async fn repair_delivers_report_overlay_and_optional_stack_after_cleanup_for_both_predictors() {
    // Other tests emit these events without a subscriber. Register that background
    // alongside the scoped capture so tracing checks both when a different test
    // thread first registers a shared callsite.
    let _background = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    for predictor in ["ImagePredictor", "VideoPredictor"] {
        for cleanup in [false, true] {
            for (keep_unrepaired, window) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let fixture = VolumeFixture::start(None, None);
                let pages: Vec<_> = (0..7)
                    .map(|index| WritableTiffPage {
                        width: 41,
                        height: 41,
                        channels: 1,
                        pixels: vec![0; 41 * 41],
                        description: (index == 0)
                            .then(|| r#"{"annotation_points": [[20, 20, 0], [20, 20, 6]]}"#.into()),
                    })
                    .collect();
                write_tiff_pages(&fixture.host_input, &pages).unwrap();
                let mut request = sample_request(predictor);
                request.output_file = r"C:\Data Set\output\segmented.tif".into();
                request.keep_centerline_component = cleanup;
                request.overlay_annotation_points = true;
                request.repair_inconsistent_frames = true;
                request.keep_unrepaired = keep_unrepaired;
                request.input_window = window.then(|| InputWindowOptions {
                    window_size: Some(16),
                    ..InputWindowOptions::default()
                });
                let prepared = prepare(&fixture.state, &request).await.unwrap();
                let mut accepted = FrameMask {
                    encoding: Default::default(),
                    width: 41,
                    height: 41,
                    pixels: vec![0; 41 * 41],
                };
                for y in 18..=22 {
                    for x in 18..=22 {
                        accepted.pixels[y * 41 + x] = 255;
                    }
                }
                let flooded = FrameMask {
                    encoding: Default::default(),
                    width: 41,
                    height: 41,
                    pixels: vec![255; 41 * 41],
                };
                let mut masks = vec![
                    accepted.clone(),
                    flooded.clone(),
                    accepted.clone(),
                    FrameMask {
                        encoding: Default::default(),
                        width: 41,
                        height: 41,
                        pixels: vec![0; 41 * 41],
                    },
                    accepted.clone(),
                    accepted.clone(),
                    flooded,
                ];
                // Separate foreground is removed by either cleanup, but the optional
                // unrepaired snapshot must reflect only the earlier centre-line step.
                masks[0].pixels[0] = 255;
                let mut expected_unrepaired = masks.clone();
                if cleanup {
                    keep_centerline_components(
                        &mut expected_unrepaired,
                        &prepared.annotation_points,
                    )
                    .unwrap();
                }
                // Algorithm tests own the independent geometry/classification oracle;
                // this test checks that the pipeline delivers the cleanup results.
                let mut expected_masks = expected_unrepaired.clone();
                let expected_report =
                    repair_inconsistent_frames(&mut expected_masks, &prepared.annotation_points)
                        .unwrap();
                let input_window = request.input_window.map(|options| {
                    let mut controller = InputWindowController::new(
                        options,
                        prepared.annotation_points.clone(),
                        prepared.prompts.clone(),
                    )
                    .unwrap();
                    for (index, (staged, mask)) in
                        prepared.staged_frames.iter().zip(&masks).enumerate()
                    {
                        controller
                            .blank_frame(index, &mut staged.frame.clone())
                            .unwrap();
                        controller.observe(index, Arc::new(mask.clone())).unwrap();
                    }
                    controller.finish().unwrap()
                });
                let expected_windows = input_window.as_ref().map(|report| {
                    report
                        .frames
                        .iter()
                        .map(|frame| frame.bounds)
                        .collect::<Vec<_>>()
                });
                let (progress, _receiver) = crate::services::progress::channel();
                // Reuse the file-backed tracing capture used by the prompt-adapter
                // tests, scoped to this future so concurrent jobs cannot leak in.
                let log_file = tempfile::NamedTempFile::new().unwrap();
                let writer = log_file.reopen().unwrap();
                let subscriber = tracing_subscriber::fmt()
                    .with_ansi(false)
                    .without_time()
                    .with_writer(move || writer.try_clone().unwrap())
                    .finish();
                stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
                    .with_subscriber(subscriber)
                    .await
                    .unwrap();

                let output = read_volume_frames(&fixture.host_outputs.join("segmented.tif"))
                    .await
                    .unwrap();
                assert_eq!(output.len(), expected_masks.len());
                for (actual, expected) in output.iter().zip(&expected_masks) {
                    assert_eq!(actual.pixels, expected.pixels);
                }
                let report_path = fixture.host_outputs.join("segmented_frame_repair.json");
                let report: Value =
                    serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
                assert_eq!(report["schema_version"], if window { 3 } else { 2 });
                assert_eq!(
                    report["options"],
                    if window {
                        json!({
                            "keep_centerline_component": cleanup,
                            "repair_inconsistent_frames": true,
                            "keep_unrepaired": keep_unrepaired,
                            "input_window": request.input_window,
                        })
                    } else {
                        json!({
                            "repair_inconsistent_frames": true,
                            "keep_unrepaired": keep_unrepaired,
                        })
                    }
                );
                if let Some(bounds) = &expected_windows {
                    let windows = report["input_window"]["frames"].as_array().unwrap();
                    assert_eq!(windows.len(), bounds.len());
                    for (index, (frame, bounds)) in windows.iter().zip(bounds).enumerate() {
                        assert_eq!(frame["frame_index"], index);
                        assert_eq!(frame["bounds"], serde_json::to_value(bounds).unwrap());
                        assert!(
                            frame.get("raw_detection").is_none(),
                            "classification is owned only by root repair records"
                        );
                    }
                }
                let expected_json = serde_json::to_value(&expected_report).unwrap();
                assert_eq!(report["frames"], expected_json["frames"]);
                assert_eq!(
                    report["summary"],
                    serde_json::to_value(expected_report.summary()).unwrap()
                );
                assert_eq!(report["summary"]["kept_frames"], 4);
                assert_eq!(report["summary"]["clipped_frames"], 2);
                assert_eq!(report["summary"]["replaced_frames"], 1);
                let frames = report["frames"].as_array().unwrap();

                let log = std::fs::read_to_string(log_file.path()).unwrap();
                if window {
                    assert!(log.contains("input window feedback complete"));
                    assert!(log.contains(&format!(
                        "resets={}",
                        report["input_window"]["summary"]["resets"]
                    )));
                }
                let line = log
                    .lines()
                    .find(|line| line.contains("inconsistent-frame repair complete"))
                    .unwrap();
                let (_, summary_and_frames) = line.split_once("summary=").unwrap();
                let (summary_json, frames_and_anchors) =
                    summary_and_frames.split_once(" flagged_frames=").unwrap();
                let (frames_json, anchors_json) = frames_and_anchors
                    .split_once(" recovered_anchors=")
                    .unwrap();
                assert_eq!(
                    serde_json::from_str::<Value>(summary_json).unwrap(),
                    report["summary"]
                );
                assert_eq!(
                    serde_json::from_str::<Value>(frames_json).unwrap(),
                    json!([frames[1], frames[3], frames[6]])
                );
                assert_eq!(
                    serde_json::from_str::<Value>(anchors_json).unwrap(),
                    json!([frames[2], frames[4]])
                );

                let overlay = read_volume_frames(
                    &fixture
                        .host_outputs
                        .join("segmented_annotation_overlay.tif"),
                )
                .await
                .unwrap();
                for (index, frame) in overlay.iter().enumerate() {
                    assert_eq!(
                        frame.pixels[2 * 41 + 2] == 192,
                        expected_report.is_repaired(index)
                    );
                }
                let raw_path = fixture.host_outputs.join("segmented_unrepaired.tif");
                assert_eq!(raw_path.exists(), keep_unrepaired);
                if keep_unrepaired {
                    let raw = read_volume_frames(&raw_path).await.unwrap();
                    assert_eq!(raw.len(), expected_unrepaired.len());
                    for (actual, expected) in raw.iter().zip(&expected_unrepaired) {
                        assert_eq!(actual.pixels, expected.pixels);
                    }
                    assert_eq!(raw[0].pixels[0], if cleanup { 0 } else { 255 });
                    assert!(raw[1].pixels.iter().all(|pixel| *pixel == 255));
                }
                let delivery = fixture.requests().pop().unwrap();
                let files = delivery.1["files"].as_array().unwrap();
                assert_eq!(files.len(), if keep_unrepaired { 5 } else { 4 });
                assert!(files
                    .iter()
                    .any(|file| file["sourcePath"]
                        == r"C:\Data Set\output\segmented_frame_repair.json"));
            }
        }
    }
}

#[tokio::test]
async fn disabled_repair_preserves_mask_bytes_and_delivers_prompt_metadata() {
    for (cleanup, keep_unrepaired) in [(false, false), (true, false), (false, true), (true, true)] {
        let fixture = VolumeFixture::start(
            Some(r#"{"annotation_points": [[0, 0, 0], [0, 0, 1]]}"#),
            None,
        );
        let mut request = sample_request("VideoPredictor");
        request.keep_centerline_component = cleanup;
        request.keep_unrepaired = keep_unrepaired;
        let prepared = prepare(&fixture.state, &request).await.unwrap();
        let masks = vec![
            FrameMask {
                encoding: Default::default(),
                width: 4,
                height: 2,
                pixels: vec![255, 0, 0, 0, 0, 0, 0, 255]
            };
            2
        ];
        let mut expected = masks.clone();
        if cleanup {
            crate::imaging::cleanup::keep_centerline_components(
                &mut expected,
                &prepared.annotation_points,
            )
            .unwrap();
        }
        let expected_path = fixture.host_outputs.with_file_name("expected.tif");
        crate::imaging::output::write_mask_stack(&expected_path, &expected)
            .await
            .unwrap();
        let (progress, _receiver) = crate::services::progress::channel();
        stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(fixture.host_outputs.join("segmented.tif")).unwrap(),
            std::fs::read(expected_path).unwrap()
        );
        assert_eq!(std::fs::read_dir(&fixture.host_outputs).unwrap().count(), 2);
        assert_eq!(
            serde_json::from_slice::<Value>(
                &std::fs::read(fixture.host_outputs.join("segmented_prompt.json")).unwrap()
            )
            .unwrap(),
            json!({"prompt_mode":"trace", "box_prompt":null})
        );
        assert_eq!(
            fixture.requests().pop().unwrap().1["files"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }
}

#[tokio::test]
async fn window_only_and_centerline_jobs_deliver_each_detection_record_once() {
    for cleanup in [false, true] {
        let fixture = VolumeFixture::start(Some(r#"{"annotation_points": [[0, 0, 0]]}"#), None);
        let mut request = sample_request("VideoPredictor");
        request.input_window = Some(InputWindowOptions {
            window_size: Some(16),
            ..InputWindowOptions::default()
        });
        request.keep_centerline_component = cleanup;
        request.keep_unrepaired = true; // Still ignored while repair is disabled.
        request.overlay_annotation_points = true;
        let prepared = prepare(&fixture.state, &request).await.unwrap();
        let masks = vec![
            FrameMask {
                encoding: Default::default(),
                width: 4,
                height: 2,
                pixels: vec![255, 0, 0, 0, 0, 0, 0, 255]
            };
            2
        ];
        let mut controller = InputWindowController::new(
            request.input_window.unwrap(),
            prepared.annotation_points.clone(),
            prepared.prompts.clone(),
        )
        .unwrap();
        for (index, (staged, mask)) in prepared.staged_frames.iter().zip(&masks).enumerate() {
            controller
                .blank_frame(index, &mut staged.frame.clone())
                .unwrap();
            controller.observe(index, Arc::new(mask.clone())).unwrap();
        }
        let window = controller.finish().unwrap();
        let before = serde_json::to_value(&window).unwrap();
        let (progress, _receiver) = crate::services::progress::channel();
        stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
            .await
            .unwrap();

        let primary = read_volume_frames(&fixture.host_outputs.join("segmented.tif"))
            .await
            .unwrap();
        for frame in &primary {
            assert_eq!(frame.pixels[0], 255);
            assert_eq!(frame.pixels[7], if cleanup { 0 } else { 255 });
        }
        let document: Value = serde_json::from_slice(
            &std::fs::read(fixture.host_outputs.join("segmented_frame_repair.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(document["schema_version"], 3);
        assert_eq!(document["options"]["keep_centerline_component"], cleanup);
        assert_eq!(
            document["input_window"]["frames"].as_array().unwrap().len(),
            2
        );
        for (index, window_frame) in document["input_window"]["frames"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            assert_eq!(window_frame["frame_index"], index);
            assert_eq!(window_frame["bounds"], before["frames"][index]["bounds"]);
            if cleanup {
                assert!(window_frame.get("raw_detection").is_none());
                let mut expected_record = before["frames"][index]["raw_detection"].clone();
                expected_record["frame_index"] = index.into();
                assert_eq!(document["frames"][index], expected_record);
            } else {
                assert_eq!(
                    window_frame["raw_detection"],
                    before["frames"][index]["raw_detection"]
                );
                assert!(document.get("frames").is_none());
            }
        }

        let overlay = read_volume_frames(
            &fixture
                .host_outputs
                .join("segmented_annotation_overlay.tif"),
        )
        .await
        .unwrap();
        assert!(overlay[0].pixels.contains(&127));
        assert!(
            overlay[1].pixels.iter().all(|&pixel| pixel == 96),
            "unprompted frame still shows its full-frame window"
        );
        assert!(!fixture
            .host_outputs
            .join("segmented_unrepaired.tif")
            .exists());
        assert_eq!(
            fixture.requests().pop().unwrap().1["files"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
    }
}

#[tokio::test]
async fn image_loop_windows_before_encoding_and_preserves_raw_masks_and_prepared_prompt_identity() {
    struct RecordingSegmenter {
        calls: Mutex<Vec<(ImageFrame, Vec<PointPrompt>, usize)>>,
        output: FrameMask,
    }
    #[async_trait::async_trait]
    impl ImageSegmenter for RecordingSegmenter {
        async fn segment(
            &self,
            frame: &ImageFrame,
            prompts: &[PointPrompt],
        ) -> Result<FrameMask, AppError> {
            self.calls.lock().unwrap().push((
                frame.clone(),
                prompts.to_vec(),
                prompts.as_ptr() as usize,
            ));
            Ok(self.output.clone())
        }
    }
    let fixture = VolumeFixture::start(None, None);
    let pages = (0..2)
        .map(|index| WritableTiffPage {
            width: 96,
            height: 96,
            channels: 1,
            pixels: (0..96 * 96)
                .map(|i| ((i % 96 + i / 96) % 32) as u8)
                .collect(),
            description: (index == 0)
                .then(|| r#"{"annotation_points": [[48,48,0], [48,48,1]]}"#.into()),
        })
        .collect::<Vec<_>>();
    write_tiff_pages(&fixture.host_input, &pages).unwrap();
    let prepared = prepare(&fixture.state, &sample_request("ImagePredictor"))
        .await
        .unwrap();
    let mut raw = FrameMask {
        encoding: Default::default(),
        width: 96,
        height: 96,
        pixels: vec![0; 96 * 96],
    };
    for y in 46..51 {
        for x in 46..51 {
            raw.pixels[y * 96 + x] = 255;
        }
    }
    raw.pixels[65 * 96 + 65] = 255; // A separate region must survive in raw model output.
    let segmenter = RecordingSegmenter {
        calls: Mutex::new(vec![]),
        output: raw,
    };
    let mut request = sample_request("ImagePredictor");
    request.input_window = Some(InputWindowOptions::default());
    let (progress, _receiver) = crate::services::progress::channel();
    let mut output = MaskOutput::new(
        Arc::new(prepared.clone()),
        Arc::new(request.clone()),
        &progress,
    )
    .unwrap();
    segment_image_frames(super::ImageMethod::Model(&segmenter), &mut output)
        .await
        .unwrap();
    let (_, window_report) = output.complete().unwrap();
    let written = read_volume_frames(&prepared.plan.volume_output)
        .await
        .unwrap();
    let calls = segmenter.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].0, prepared.staged_frames[0].frame,
        "automatic startup waits for an accepted component without restricting input"
    );
    let window = &window_report.as_ref().unwrap().frames[1];
    assert_eq!(
        (
            window.bounds.left,
            window.bounds.top,
            window.bounds.right,
            window.bounds.bottom
        ),
        (38, 38, 59, 59),
        "the accepted 5×5 component plus margin determines the prompted window; the detached raw region does not"
    );
    for y in 0..96 {
        for x in 0..96 {
            let inside = (38..59).contains(&x) && (38..59).contains(&y);
            let expected = if inside {
                prepared.staged_frames[1].frame.pixels[y * 96 + x]
            } else {
                window.background[0]
            };
            assert_eq!(calls[1].0.pixels[y * 96 + x], expected);
        }
    }
    assert_ne!(
        calls[1].0.pixels[0],
        prepared.staged_frames[1].frame.pixels[0]
    );
    for (index, (frame, points, identity)) in calls.iter().enumerate() {
        assert_eq!((frame.width, frame.height, frame.channels), (96, 96, 1));
        assert_eq!(points, prepared.prompts[index].points());
        assert_eq!(
            *identity,
            prepared.prompts[index].points().as_ptr() as usize,
            "the canonical prompt slice crosses the adapter unchanged"
        );
        assert_eq!(written[index].pixels, segmenter.output.pixels);
        assert_eq!(
            prepared.staged_frames[index].frame.pixels, pages[index].pixels,
            "source frames remain unchanged"
        );
    }
}

#[tokio::test]
async fn frame_zero_box_owns_the_only_model_prompt_and_overlay() {
    use crate::{domain::requests::PromptSelection, inference::video::VideoFramePrompt};
    let fixture = VolumeFixture::start(Some(r#"{"annotation_points":[[1,0,0],[2,1,1]]}"#), None);
    let bounds = Arc::new(crate::imaging::input_window::PixelBounds {
        left: 1,
        top: 0,
        right: 4,
        bottom: 2,
    });
    let mut request = sample_request("VideoPredictor");
    request.prompt = PromptSelection::Box(bounds.clone());
    request.overlay_annotation_points = true;
    request.max_prompt_gap = Some(1);
    let prepared = prepare(&fixture.state, &request).await.unwrap();
    assert_eq!(prepared.annotation_points.len(), 2);
    let [VideoFramePrompt::FirstFrameBox(prepared_bounds)] = prepared.prompts.as_ref() else {
        panic!("expected exactly one frame-zero box")
    };
    assert!(Arc::ptr_eq(&bounds, prepared_bounds));
    let submitted = crate::inference::candle_sam3_helpers::build_session_prompt(
        &prepared.prompts[0],
        None,
        4,
        2,
    );
    assert_eq!(submitted.boxes.unwrap(), [(0.625, 0.5, 0.75, 1.0)]);
    assert_eq!(submitted.box_labels.unwrap(), [1]);
    assert!(submitted.points.is_none() && submitted.point_labels.is_none());
    let masks = vec![
        FrameMask {
            encoding: Default::default(),
            width: 4,
            height: 2,
            pixels: vec![0; 8]
        };
        2
    ];
    let (progress, _receiver) = crate::services::progress::channel();
    stream_fixture(&fixture.state, &prepared, &request, &masks, &progress)
        .await
        .unwrap();
    let overlay = read_volume_frames(
        &fixture
            .host_outputs
            .join("segmented_annotation_overlay.tif"),
    )
    .await
    .unwrap();
    assert_eq!(overlay[0].pixels, [0, 127, 127, 127, 0, 127, 127, 127]);
    assert_eq!(overlay[1].pixels, [0; 8]);
    let metadata: Value = serde_json::from_slice(
        &std::fs::read(fixture.host_outputs.join("segmented_prompt.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        metadata,
        json!({"prompt_mode":"box","box_prompt":{"frame_index":0,"left":1,"top":0,"right":4,"bottom":2}})
    );
}

#[tokio::test]
async fn box_preview_returns_the_staged_video_frame_from_private_scratch() {
    use crate::api::preview::{box_preview, PreviewRequest};
    use axum::{body::HttpBody, response::IntoResponse};
    let fixture = VolumeFixture::start(None, None);
    let preview = box_preview(
        State(fixture.state.clone()),
        Json(PreviewRequest {
            file_path: sample_request("VideoPredictor").file_path,
        }),
    )
    .await
    .unwrap()
    .into_response();
    assert_eq!(preview.headers()["content-type"], "image/jpeg");
    let mut bytes = Vec::new();
    let mut body = preview.into_body();
    while let Some(chunk) = body.data().await {
        bytes.extend_from_slice(&chunk.unwrap());
    }
    let input = prepare(&fixture.state, &sample_request("VideoPredictor"))
        .await
        .unwrap();
    crate::imaging::preprocess::stage_input_frames(&input.staged_frames)
        .await
        .unwrap();
    assert_eq!(
        bytes,
        std::fs::read(input.staged_frames[0].target.with_extension("jpg")).unwrap()
    );
    let transfers = fixture.requests();
    assert_eq!(transfers[0].0, "copy-first-frame-to-volume");
    assert_eq!(transfers[1].0, "copy-to-volume");
    let scratch = transfers[0].1["files"][0]["targetPath"].as_str().unwrap();
    assert!(scratch.starts_with("box-preview-"));
    assert!(!fixture.state.config().plugin_root().join(scratch).exists());
}

#[tokio::test]
async fn failed_first_frame_transfer_releases_scratch_without_copying_the_whole_input() {
    use crate::api::preview::{box_preview, PreviewRequest};
    let fixture = VolumeFixture::start(None, Some("copy-first-frame-to-volume"));
    let error = box_preview(
        State(fixture.state.clone()),
        Json(PreviewRequest {
            file_path: sample_request("VideoPredictor").file_path,
        }),
    )
    .await
    .err()
    .expect("transfer failed");
    assert!(error
        .to_string()
        .contains("fixture copy-first-frame-to-volume failed"));
    let transfers = fixture.requests();
    assert_eq!(transfers.len(), 1);
    let folder = transfers[0].1["files"][0]["targetPath"].as_str().unwrap();
    assert!(!fixture.state.config().plugin_root().join(folder).exists());
}

#[tokio::test]
async fn concept_modes_use_only_their_selected_geometry() {
    use crate::domain::requests::PromptSelection;
    use crate::inference::candle_sam3_helpers::build_session_prompt;
    let fixture = VolumeFixture::start(Some(r#"{"annotation_points":[[2,1,1]]}"#), None);
    let concept: Arc<str> = "posterior salivary duct".into();
    for predictor in ["ImagePredictor", "VideoPredictor"] {
        let mut request = sample_request(predictor);
        request.prompt = PromptSelection::Text(concept.clone());
        let prepared = prepare(&fixture.state, &request).await.unwrap();
        assert!(prepared.prompts.iter().all(|p| p.points().is_empty()));
        if predictor == "VideoPredictor" {
            assert_eq!(prepared.prompts.len(), 1);
            let seed = &prepared.prompts[0];
            let session = build_session_prompt(seed, Some(&concept), 4, 2);
            assert_eq!(seed.frame_index(), 0);
            assert_eq!(session.text.as_deref(), Some(concept.as_ref()));
            assert!(session.points.is_none() && session.boxes.is_none());
        }

        request.prompt = PromptSelection::TextPoints(concept.clone());
        let prepared = prepare(&fixture.state, &request).await.unwrap();
        assert_eq!(prepared.prompts.len(), 2);
        let second = build_session_prompt(&prepared.prompts[1], Some(&concept), 4, 2);
        assert_eq!(second.text.as_deref(), Some(concept.as_ref()));
        assert_eq!(second.points.as_deref(), Some(&[(0.5, 0.5)][..]));
        assert!(second.boxes.is_none());
    }
}

#[tokio::test]
async fn combined_prompt_does_not_substitute_default_points_for_missing_annotations() {
    use crate::domain::requests::PromptSelection;
    let fixture = VolumeFixture::start(None, None);
    let mut request = sample_request("VideoPredictor");
    request.prompt = PromptSelection::TextPoints("duct".into());
    assert!(prepare(&fixture.state, &request)
        .await
        .unwrap_err()
        .to_string()
        .contains("requires embedded"));
    request.prompt = PromptSelection::Text("duct".into());
    assert!(prepare(&fixture.state, &request).await.is_ok());
}

#[tokio::test]
async fn live_repair_waits_for_the_recovery_window_then_rewrites_only_the_primary_stack() {
    let fixture = VolumeFixture::start(None, None);
    let mut request = sample_request("VideoPredictor");
    request.repair_inconsistent_frames = true;
    request.keep_unrepaired = true;
    request.output_file = "segmented.tif".into();
    let mut prepared = prepare(&fixture.state, &request).await.unwrap();
    let count = 158;
    prepared.volume.geometry = crate::imaging::tiff_io::VolumeGeometry {
        width: 41,
        height: 41,
        frames: count,
    };
    prepared.annotation_points = vec![crate::imaging::annotations::AnnotationPoint {
        x: 20.,
        y: 20.,
        z: 0.,
        origin: AnnotationOrigin::Metadata,
    }]
    .into();
    let good = FrameMask {
        width: 41,
        height: 41,
        encoding: crate::inference::image::MaskEncoding::ObjectLabels,
        pixels: (0..41 * 41)
            .map(|i| {
                if (17..=22).contains(&(i % 41)) && (17..=22).contains(&(i / 41)) {
                    7
                } else {
                    0
                }
            })
            .collect(),
    };
    let mut raw = vec![good.clone(); count];
    for (i, pixel) in raw[0].pixels.iter_mut().enumerate() {
        if !(20..=21).contains(&(i % 41)) || !(20..=21).contains(&(i / 41)) {
            *pixel = 0;
        }
    }
    raw[1].pixels.fill(7);
    raw[count - 1].pixels.fill(0);
    let mut expected = raw.clone();
    let expected_report =
        repair_inconsistent_frames(&mut expected, &prepared.annotation_points).unwrap();
    let mut at_first_good = raw[..4].to_vec();
    let early_report =
        repair_inconsistent_frames(&mut at_first_good, &prepared.annotation_points).unwrap();
    assert!(
        !early_report.frames[2].anchor_recovered,
        "later accepted areas change the median for frame 2"
    );
    let path = &prepared.plan.volume_output;
    let (tx, _rx) = crate::services::progress::channel();
    let mut output =
        MaskOutput::new(Arc::new(prepared.clone()), Arc::new(request.clone()), &tx).unwrap();
    let mut previous_size = 0;
    for (i, mask) in raw.iter().cloned().enumerate() {
        output.push(i, mask).unwrap();
        let size = path.metadata().unwrap().len();
        assert!(size > previous_size);
        previous_size = size;
        if [1, 152, 153].contains(&i) {
            let primary = read_volume_frames(path).await.unwrap();
            let original = read_volume_frames(&super::unrepaired_mask_path(path))
                .await
                .unwrap();
            assert_eq!(primary.len(), i + 1);
            assert_eq!(original.len(), i + 1);
            assert_eq!(
                primary[1].pixels,
                if i == 153 {
                    &expected[1].pixels
                } else {
                    &raw[1].pixels
                }
                .as_slice()
            );
            assert_eq!(original[1].pixels, raw[1].pixels);
        }
    }
    assert_ne!(expected[1].pixels, raw[1].pixels);
    assert!(expected_report.frames[2].anchor_recovered);
    assert_eq!(
        read_volume_frames(path).await.unwrap()[count - 1].pixels,
        raw[count - 1].pixels
    );
    let (report, _) = output.complete().unwrap();
    assert_eq!(report.unwrap(), expected_report);
    let finished = read_volume_frames(path).await.unwrap();
    for (actual, expected) in finished.iter().zip(expected) {
        assert_eq!(actual.pixels, expected.pixels);
    }
}

#[tokio::test]
async fn dropping_a_stream_leaves_readable_pages_and_releases_previous_window_masks() {
    let fixture = VolumeFixture::start(None, None);
    let mut request = sample_request("VideoPredictor");
    request.input_window = Some(InputWindowOptions::default());
    request.keep_centerline_component = true;
    let mut prepared = prepare(&fixture.state, &request).await.unwrap();
    prepared.volume.geometry.frames = 100;
    let (tx, _rx) = crate::services::progress::channel();
    let mut output =
        MaskOutput::new(Arc::new(prepared.clone()), Arc::new(request.clone()), &tx).unwrap();
    let window = output.input_window().unwrap();
    let mut predecessors = Vec::<std::sync::Weak<FrameMask>>::new();
    for index in 0..32 {
        window
            .lock()
            .unwrap()
            .blank_frame(index, &mut prepared.staged_frames[0].frame.clone())
            .unwrap();
        let mut pixels = vec![0; 8];
        pixels[index % 8] = 255;
        output
            .push(
                index,
                FrameMask {
                    width: 4,
                    height: 2,
                    encoding: Default::default(),
                    pixels,
                },
            )
            .unwrap();
        assert!(predecessors.iter().all(|mask| mask.upgrade().is_none()));
        predecessors.push(Arc::downgrade(
            window.lock().unwrap().history.latest.as_ref().unwrap(),
        ));
    }
    // A bad callback cannot expose a gap or append a duplicate TIFF page.
    let unused = FrameMask {
        width: 4,
        height: 2,
        encoding: Default::default(),
        pixels: vec![1; 8],
    };
    for invalid in [31, 33, 100] {
        assert!(output.push(invalid, unused.clone()).is_err());
    }
    drop(window);
    drop(output);
    assert!(predecessors.iter().all(|mask| mask.upgrade().is_none()));
    let pages = read_volume_frames(&prepared.plan.volume_output)
        .await
        .unwrap();
    assert_eq!(pages.len(), 32);
    for (i, page) in pages.iter().enumerate() {
        assert_eq!(page.pixels[i % 8], 255);
    }
    assert!(!fixture.host_outputs.exists());
}
