use candle_core::{Device, Tensor};

use crate::{
    imaging::{annotations::AnnotationOrigin, tiff_io::ImageFrame},
    inference::image::{MaskEncoding, PointPrompt},
};

use super::{
    build_geometry_prompt, build_session_prompt, first_frame_dimensions, frame_to_chw_tensor,
    normalize_for_sam3, select_best_image_mask_logits, threshold_mask_logits_to_frame,
    video_frame_to_mask,
};

#[test]
fn frame_to_chw_single_channel_replicates_to_rgb() {
    let frame = ImageFrame {
        width: 2,
        height: 2,
        channels: 1,
        pixels: vec![0, 128, 255, 64],
    };
    let tensor = frame_to_chw_tensor(&frame, &Device::Cpu).unwrap();
    assert_eq!(tensor.dims(), &[3, 2, 2]);
    let vals = tensor.to_vec3::<f32>().unwrap();
    assert_eq!(vals[0], vals[1], "R and G channels should be identical");
    assert_eq!(vals[0], vals[2], "R and B channels should be identical");
    let flat: Vec<f32> = vals[0].iter().flatten().copied().collect();
    assert!(flat[0].abs() < 1e-5, "pixel 0 should map to 0.0");
    assert!((flat[2] - 1.0).abs() < 1e-5, "pixel 255 should map to 1.0");
}

#[test]
fn frame_to_chw_three_channel_preserves_order() {
    let frame = ImageFrame {
        width: 1,
        height: 1,
        channels: 3,
        pixels: vec![255, 128, 0],
    };
    let tensor = frame_to_chw_tensor(&frame, &Device::Cpu).unwrap();
    assert_eq!(tensor.dims(), &[3, 1, 1]);
    let vals = tensor.to_vec3::<f32>().unwrap();
    assert!((vals[0][0][0] - 1.0).abs() < 1e-5);
    assert!((vals[1][0][0] - 128.0 / 255.0).abs() < 1e-3);
    assert!(vals[2][0][0].abs() < 1e-5);
}

#[test]
fn normalize_for_sam3_resizes_and_returns_correct_shape() {
    let input = Tensor::zeros((1, 3, 8, 8), candle_core::DType::F32, &Device::Cpu).unwrap();
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    let result = normalize_for_sam3(&input, 4, &mean, &std, &Device::Cpu).unwrap();
    assert_eq!(result.dims(), &[1, 3, 4, 4]);
}

#[test]
fn normalize_for_sam3_subtracts_mean() {
    // A tensor filled with mean values should normalise to zero.
    let mean_val = 0.485f32;
    let pixels = vec![mean_val; 3 * 4 * 4];
    let input =
        Tensor::from_vec(pixels, (1, 3, 4, 4), &Device::Cpu).unwrap();
    let mean = [0.485, 0.456, 0.406];
    let std = [1.0, 1.0, 1.0]; // unit std so only mean subtraction is tested
    let result = normalize_for_sam3(&input, 4, &mean, &std, &Device::Cpu).unwrap();
    let vals = result.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    // Channel 0 should be ~0, channels 1 and 2 non-zero
    assert!(vals[0].abs() < 1e-4);
}

#[test]
fn build_geometry_prompt_normalises_pixel_coords() {
    let prompts = vec![
        PointPrompt::positive(100.0, 50.0, AnnotationOrigin::Metadata),
        PointPrompt::positive(200.0, 150.0, AnnotationOrigin::Metadata),
    ];
    let prompt = build_geometry_prompt(&prompts, 400, 200, &Device::Cpu).unwrap();
    let coords = prompt.points_xy.unwrap().to_vec3::<f32>().unwrap();
    assert!((coords[0][0][0] - 0.25).abs() < 1e-5); // 100/400
    assert!((coords[0][0][1] - 0.25).abs() < 1e-5); // 50/200
    assert!((coords[0][1][0] - 0.5).abs() < 1e-5);  // 200/400
    assert!((coords[0][1][1] - 0.75).abs() < 1e-5); // 150/200
    let labels = prompt.point_labels.unwrap().to_vec2::<u32>().unwrap();
    assert_eq!(labels[0], vec![1, 1]);
}

#[test]
fn build_geometry_prompt_clamps_out_of_range_coords() {
    let prompts = vec![PointPrompt::positive(
        -50.0,
        9999.0,
        AnnotationOrigin::Metadata,
    )];
    let prompt = build_geometry_prompt(&prompts, 100, 100, &Device::Cpu).unwrap();
    let coords = prompt.points_xy.unwrap().to_vec3::<f32>().unwrap();
    assert!(coords[0][0][0].abs() < 1e-5);
    assert!((coords[0][0][1] - 1.0).abs() < 1e-5);
}

#[test]
fn build_geometry_prompt_empty_prompts_returns_default() {
    let prompt = build_geometry_prompt(&[], 100, 100, &Device::Cpu).unwrap();
    assert!(prompt.is_empty());
}

#[test]
fn image_and_video_adapters_preserve_mixed_point_labels_and_order() {
    let points = vec![
        PointPrompt::positive(100.0, 50.0, AnnotationOrigin::Metadata),
        PointPrompt::negative(200.0, 150.0),
        PointPrompt::positive(-50.0, 9999.0, AnnotationOrigin::GapFill),
        PointPrompt::positive(300.0, 100.0, AnnotationOrigin::Fallback),
    ];
    let image = build_geometry_prompt(&points, 400, 200, &Device::Cpu).unwrap();
    let video = build_session_prompt(
        &crate::inference::video::VideoFramePrompt::Points {
            frame_index: 0,
            points: points.clone(),
        },
        None,
        400,
        200,
    );
    let expected_coords = vec![(0.25, 0.25), (0.5, 0.75), (0.0, 1.0), (0.75, 0.5)];
    assert_eq!(video.points.unwrap(), expected_coords);
    assert_eq!(video.point_labels.unwrap(), vec![1, 0, 1, 1]);
    assert_eq!(
        image.points_xy.unwrap().to_vec3::<f32>().unwrap()[0],
        expected_coords
            .iter()
            .map(|&(x, y)| vec![x, y])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        image.point_labels.unwrap().to_vec2::<u32>().unwrap()[0],
        vec![1, 0, 1, 1]
    );
}

#[test]
fn build_session_prompt_empty_points_preserves_empty_boundary() {
    let prompt = build_session_prompt(
        &crate::inference::video::VideoFramePrompt::Points {
            frame_index: 0,
            points: vec![],
        },
        None,
        100,
        100,
    );
    assert!(prompt.is_empty());
    assert!(prompt.points.is_none());
    assert!(prompt.point_labels.is_none());
}

#[test]
fn best_image_query_selects_mask_and_score_instead_of_slot_zero() {
    let logits = Tensor::from_vec(
        vec![
            100.0f32, 100.0, 100.0, 100.0, // Query 0: full mask.
            -100.0, 100.0, -100.0, 100.0, // Query 1: right column.
            100.0, -100.0, 100.0, -100.0, // Query 2: left column.
        ],
        (1, 3, 2, 2),
        &Device::Cpu,
    )
    .unwrap();
    let scores = Tensor::from_vec(vec![0.25f32, 0.75, 0.5], (1, 3, 1), &Device::Cpu).unwrap();

    let (selected_logits, selected_score) = select_best_image_mask_logits(&logits, &scores).unwrap();
    assert_eq!(selected_score, 0.75);
    assert_eq!(selected_logits.dims(), &[2, 2]);
    assert_eq!(
        selected_logits.to_vec2::<f32>().unwrap(),
        vec![vec![-100.0, 100.0], vec![-100.0, 100.0]]
    );
    assert_eq!(selected_logits.layout().start_offset(), 0);
    let mask = threshold_mask_logits_to_frame(&selected_logits, 4, 2, 2).unwrap();
    assert_eq!((mask.width, mask.height), (4, 2));
    assert_eq!(mask.pixels, vec![0, 0, 255, 255, 0, 0, 255, 255]);
}

#[test]
fn best_image_query_ties_follow_candle_argmax() {
    let logits = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], (1, 3, 1, 1), &Device::Cpu).unwrap();
    let scores = Tensor::from_vec(vec![0.25f32, 0.75, 0.75], (1, 3, 1), &Device::Cpu).unwrap();
    let (selected_logits, selected_score) = select_best_image_mask_logits(&logits, &scores).unwrap();
    assert_eq!(selected_score, 0.75);
    // Candle's argmax keeps the first of the tied maximum scores.
    assert_eq!(selected_logits.to_vec2::<f32>().unwrap(), vec![vec![2.0]]);
}

#[test]
fn best_image_query_preserves_mask_below_detection_confidence_threshold() {
    let logits = Tensor::from_vec(vec![-100.0f32, 100.0], (1, 2, 1, 1), &Device::Cpu).unwrap();
    let scores = Tensor::from_vec(vec![0.01f32, 0.1], (1, 2, 1), &Device::Cpu).unwrap();

    let (selected_logits, selected_score) = select_best_image_mask_logits(&logits, &scores).unwrap();
    assert_eq!(selected_score, 0.1);
    let mask = threshold_mask_logits_to_frame(&selected_logits, 1, 1, 1).unwrap();
    assert_eq!(mask.pixels, vec![255]);
}

#[test]
fn threshold_mask_logits_positive_becomes_255() {
    // Large positive logit → sigmoid ≈ 1 → 255
    let logits = Tensor::from_vec(vec![100.0f32], (1, 1), &Device::Cpu).unwrap();
    let mask = threshold_mask_logits_to_frame(&logits, 1, 1, 1).unwrap();
    assert_eq!(mask.pixels, vec![255]);
}

#[test]
fn threshold_mask_logits_negative_becomes_0() {
    let logits = Tensor::from_vec(vec![-100.0f32], (1, 1), &Device::Cpu).unwrap();
    let mask = threshold_mask_logits_to_frame(&logits, 1, 1, 1).unwrap();
    assert_eq!(mask.pixels, vec![0]);
}

#[test]
fn threshold_mask_logits_mixed_2x2() {
    let logits =
        Tensor::from_vec(vec![100.0f32, -100.0, -100.0, 100.0], (2, 2), &Device::Cpu).unwrap();
    let mask = threshold_mask_logits_to_frame(&logits, 2, 2, 2).unwrap();
    assert_eq!(mask.width, 2);
    assert_eq!(mask.height, 2);
    assert_eq!(mask.pixels, vec![255, 0, 0, 255]);
}

#[test]
fn threshold_mask_logits_upsample_to_larger_output() {
    let logits = Tensor::from_vec(vec![50.0f32], (1, 1), &Device::Cpu).unwrap();
    let mask = threshold_mask_logits_to_frame(&logits, 4, 4, 4).unwrap();
    assert_eq!(mask.pixels.len(), 16);
    assert!(mask.pixels.iter().all(|&v| v == 255));
}

#[test]
fn first_frame_dimensions_reads_jpeg_in_temp_dir() {
    let dir = tempfile::tempdir().unwrap();
    // Write a tiny 3×2 JPEG to the temp dir.
    let img = image::RgbImage::new(3, 2);
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Jpeg).unwrap();
    let path = dir.path().join("0000.jpg");
    std::fs::write(&path, buf.into_inner()).unwrap();
    let (w, h) = first_frame_dimensions(dir.path()).unwrap();
    assert_eq!(w, 3);
    assert_eq!(h, 2);
}

#[test]
fn first_frame_dimensions_errors_on_empty_dir() {
    let dir = tempfile::tempdir().unwrap();
    let err = first_frame_dimensions(dir.path()).unwrap_err();
    assert!(err.to_string().contains("no image files"));
}

#[test]
fn video_frame_to_mask_empty_objects_returns_zeros() {
    let mask = video_frame_to_mask(&[], 4, 4).unwrap();
    assert_eq!(mask.pixels, vec![0u8; 16]);
}

#[tokio::test]
async fn video_tiff_preserves_object_ids_across_overlap_absence_and_output_order() {
    use crate::imaging::{output::write_mask_stack, tiff_io::read_volume_frames};
    fn object(id: u32, probabilities: [f32; 4]) -> sam3::ObjectFrameOutput {
        let masks = Tensor::from_vec(probabilities.to_vec(), (1, 1, 2, 2), &Device::Cpu).unwrap();
        let unused = Tensor::new(0f32, &Device::Cpu).unwrap();
        sam3::ObjectFrameOutput {
            obj_id: id,
            masks,
            mask_logits: unused.clone(),
            boxes_xyxy: unused.clone(),
            scores: unused,
            presence_scores: None,
            prompt_frame_idx: None,
            memory_frame_indices: vec![],
            text_prompt: None,
            used_explicit_geometry: false,
            reused_previous_output: false,
        }
    }
    let first = object(0, [0.8, 0.6, 0.8, 0.5]);
    let later = object(6, [0.0, 0.9, 0.8, 0.4]);
    let frames = [
        video_frame_to_mask(&[later.clone(), first.clone()], 2, 2).unwrap(),
        video_frame_to_mask(std::slice::from_ref(&later), 2, 2).unwrap(),
        video_frame_to_mask(&[first, later], 2, 2).unwrap(),
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tracks.tif");
    assert!(frames
        .iter()
        .all(|frame| frame.encoding == MaskEncoding::ObjectLabels));
    write_mask_stack(&path, &frames).await.unwrap();
    let pages = read_volume_frames(&path).await.unwrap();
    assert_eq!(pages[0].pixels, [1, 7, 1, 0]);
    assert_eq!(pages[1].pixels, [0, 7, 7, 0]);
    assert_eq!(pages[2].pixels, pages[0].pixels);
    assert!(video_frame_to_mask(&[object(255, [1.; 4])], 2, 2).is_err());
}
