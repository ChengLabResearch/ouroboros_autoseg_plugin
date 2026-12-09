use super::*;
use crate::imaging::annotations::AnnotationOrigin;

#[test]
fn radius_uses_the_nearest_of_all_four_edges_and_the_fractional_trace() {
    assert_eq!(outer_radius(160, 160, 80.0, 80.0), Some(78));
    assert_eq!(outer_radius(200, 240, 100.0, 120.0), Some(98));
    for (x, y) in [(5.75, 40.0), (154.25, 40.0), (80.0, 5.75), (80.0, 94.25)] {
        assert_eq!(outer_radius(160, 100, x, y), Some(3));
    }
    assert_eq!(outer_radius(160, 100, 2.99, 20.0), None);
    // A horizontal ramp gives the same outward derivative at each
    // radius along angle zero. The last sample has no outward step.
    let frame = ImageFrame {
        width: 20,
        height: 16,
        channels: 1,
        pixels: (0..320).map(|i| (i % 20) as u8).collect(),
    };
    let cost = radial_cost(&frame, 5.75, 8.0, 3, &[]);
    assert!((cost[0] + 1.0).abs() < 1e-12);
    assert!(cost[2].abs() < 1e-12);
    assert!((cost[90 * 3] - 1.0).abs() < 0.01);
}

#[test]
fn optimal_path_closes_the_seam_and_resolves_ties_in_reference_order() {
    // Cheapest open walk is 1 -> 3 -> 5. Closing it costs one unit.
    let cost = [0., 5., 1., 5., 5., 5., 5., 0., 5., 5., 5., 5., 5., 5., 0.];
    let path = closed_path(&cost, 5, 0, 4);
    assert_eq!(path.cost, 1.);
    assert_eq!(path.radii, [3, 3, 5]);
    // First start and first end win, then the lowest predecessor shift.
    assert_eq!(closed_path(&[0.; 15], 5, 0, 4).radii, [1, 3, 1]);
}

#[test]
fn next_frame_uses_the_previous_radius_as_a_soft_cost() {
    let frame = ImageFrame {
        width: 20,
        height: 20,
        channels: 1,
        pixels: vec![0; 400],
    };
    let uniform_cost = radial_cost(&frame, 10., 10., 8, &[]);
    assert_eq!(closed_path(&uniform_cost, 8, 0, 7).radii[0], 1);
    let mut state = PolarDp {
        previous: vec![6; ANGLES],
        ..PolarDp::default()
    };
    let point = PointPrompt::positive(10., 10., AnnotationOrigin::Metadata);
    state.segment_frame(1, &frame, point).unwrap();
    assert_eq!(state.previous, vec![6; ANGLES]);
    let mask = state
        .segment_frame(2, &frame, PointPrompt { x: 6., ..point })
        .unwrap();
    assert_eq!(state.previous, vec![4; ANGLES]);
    assert_eq!(mask.pixels[10 * 20 + 6], 255);
    // If the window collapses, surface the offending frame to the user.
    assert!(state
        .segment_frame(3, &frame, PointPrompt { x: 1., ..point })
        .unwrap_err()
        .to_string()
        .contains("frame 3"));
}
