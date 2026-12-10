//! Closed polar boundary search for a trace-centred grayscale frame.
use std::f64::consts::TAU;

use serde_json::{json, Value};

use crate::{
    error::AppError,
    imaging::{cleanup::TraceComponentSelector, tiff_io::ImageFrame},
    inference::image::{FrameMask, MaskEncoding, PointPrompt},
};

pub const METHOD: &str = "polar_dp";
const ANGLES: usize = 180;
const SIGMA: f64 = 1.0;
const EDGE_MARGIN: usize = 2;
const STEP: usize = 2;
const PRIOR_WEIGHT: f64 = 0.05;

pub fn settings() -> Value {
    json!({
        "angles": ANGLES, "sigma_px": SIGMA, "radius_min_px": 1,
        "radius_max_rule": "floor(distance from trace point to nearest frame edge) - edge_margin_px",
        "edge_margin_px": EDGE_MARGIN, "max_step_px": STEP, "prior_weight": PRIOR_WEIGHT
    })
}

fn outer_radius(width: usize, height: usize, x: f64, y: f64) -> Option<usize> {
    let distance = x.min(width as f64 - x).min(y).min(height as f64 - y);
    (x.is_finite() && y.is_finite() && distance >= (EDGE_MARGIN + 1) as f64)
        .then(|| distance.floor() as usize - EDGE_MARGIN)
}

// scipy.ndimage.gaussian_filter: half-sample symmetric extension, four sigma,
// double precision, axis 0 followed by axis 1.
fn blur(frame: &ImageFrame) -> Vec<f64> {
    let extent = (4.0 * SIGMA).round() as usize;
    let kernel: Vec<_> = (0..=extent)
        .map(|offset| (-0.5 * (offset as f64 / SIGMA).powi(2)).exp())
        .collect();
    let norm = kernel[0] + 2.0 * kernel[1..].iter().sum::<f64>();
    let weights: Vec<_> = kernel.into_iter().map(|w| w / norm).collect();
    let mut image: Vec<_> = frame.pixels.iter().map(|&p| f64::from(p)).collect();
    let mut out = vec![0.0; image.len()];
    for (length, stride) in [(frame.height, frame.width), (frame.width, 1)] {
        let reflect = |p: isize| {
            let i = p.rem_euclid(2 * length as isize) as usize;
            i.min(2 * length - 1 - i)
        };
        // Border lookup is shared by every scanline along this axis.
        let neighbors: Vec<Vec<_>> = (0..length)
            .map(|p| {
                (1..=extent)
                    .rev()
                    .map(|d| {
                        (
                            reflect(p as isize - d as isize) * stride,
                            reflect((p + d) as isize) * stride,
                            weights[d],
                        )
                    })
                    .collect()
            })
            .collect();
        for (i, pixel) in out.iter_mut().enumerate() {
            let p = i / stride % length;
            let base = i - p * stride;
            *pixel = weights[0] * image[i];
            for &(lo, hi, weight) in &neighbors[p] {
                *pixel += (image[base + lo] + image[base + hi]) * weight;
            }
        }
        std::mem::swap(&mut image, &mut out);
    }
    image
}

fn sample(image: &[f64], width: usize, x: f64, y: f64) -> f64 {
    let col = x.floor() as usize;
    let row = y.floor() as usize;
    let dx = x - col as f64;
    let dy = y - row as f64;
    let i = row * width + col;
    image[i] * (1.0 - dy) * (1.0 - dx)
        + image[i + 1] * (1.0 - dy) * dx
        + image[i + width] * dy * (1.0 - dx)
        + image[i + width + 1] * dy * dx
}

fn radial_cost(frame: &ImageFrame, x: f64, y: f64, count: usize, previous: &[usize]) -> Vec<f64> {
    let image = blur(frame);
    let mut cost = vec![0.0; ANGLES * count];
    for (angle, row) in cost.chunks_exact_mut(count).enumerate() {
        let (sin, cos) = (angle as f64 * (TAU / ANGLES as f64)).sin_cos();
        for (i, value) in row.iter_mut().enumerate() {
            let r = (i + 1) as f64;
            *value = sample(&image, frame.width, x + r * cos, y + r * sin);
        }
        for i in 0..count {
            // The reference repeats the last sample for the final outward step.
            let edge = row[i] - row[(i + 1).min(count - 1)];
            let prior = previous
                .get(angle)
                .map_or(0.0, |&r| PRIOR_WEIGHT * r.abs_diff(i + 1) as f64);
            row[i] = edge + prior;
        }
    }
    cost
}

struct Path {
    cost: f64,
    radii: Vec<usize>,
}

// Solve the shortest path with a range of allowed starts and the corresponding
// possible ends. If its endpoints meet, it is also optimal under closure. If
// they don't, partition the starts and solve both halves. A singleton always
// closes. Equal costs prefer the lowest start, then end, as in the reference.
fn closed_path(cost: &[f64], count: usize, lo: usize, hi: usize) -> Path {
    let angles = cost.len() / count;
    let mut distance = vec![f64::INFINITY; count];
    distance[lo..=hi].copy_from_slice(&cost[lo..=hi]);
    let mut start: Vec<_> = (0..count).collect();
    let mut next = distance.clone();
    let mut next_start = start.clone();
    let mut parent = vec![0i8; cost.len()];
    for angle in 1..angles {
        for r in 0..count {
            // Iterating predecessors downwards visits shifts -2,-1,0,1,2.
            let upper = (r + STEP).min(count - 1);
            let mut best = upper;
            for p in (r.saturating_sub(STEP)..upper).rev() {
                if distance[p] < distance[best]
                    || (distance[p] == distance[best] && start[p] < start[best])
                {
                    best = p;
                }
            }
            let i = angle * count + r;
            next[r] = distance[best] + cost[i];
            next_start[r] = start[best];
            parent[i] = (best as isize - r as isize) as i8;
        }
        std::mem::swap(&mut next, &mut distance);
        std::mem::swap(&mut next_start, &mut start);
    }
    let end = (lo.saturating_sub(STEP)..=(hi + STEP).min(count - 1))
        .min_by(|&a, &b| {
            distance[a]
                .total_cmp(&distance[b])
                .then(start[a].cmp(&start[b]))
                .then(a.cmp(&b))
        })
        .unwrap();
    if start[end].abs_diff(end) > STEP {
        let mid = lo + (hi - lo) / 2;
        let left = closed_path(cost, count, lo, mid);
        let right = closed_path(cost, count, mid + 1, hi);
        return if right.cost < left.cost { right } else { left };
    }
    let mut radii = vec![0; angles];
    let mut r = end;
    for angle in (0..angles).rev() {
        radii[angle] = r + 1;
        r = r.wrapping_add_signed(parent[angle * count + r] as isize);
    }
    Path {
        cost: distance[end],
        radii,
    }
}

#[derive(Default)]
pub(crate) struct PolarDp {
    previous: Vec<usize>,
    selector: TraceComponentSelector,
}

impl PolarDp {
    fn segment_frame(
        &mut self,
        frame_index: usize,
        frame: &ImageFrame,
        point: PointPrompt,
    ) -> Result<FrameMask, AppError> {
        let x = f64::from(point.x);
        let y = f64::from(point.y);
        let n = outer_radius(frame.width, frame.height, x, y).ok_or_else(|| AppError::bad_request(
            format!("Polar DP frame {frame_index}: trace point ({x}, {y}) leaves no radius inside the {EDGE_MARGIN}-pixel frame margin")
        ))?;
        let cost = radial_cost(frame, x, y, n, &self.previous);
        self.previous = closed_path(&cost, n, 0, n - 1).radii;
        let pixels = (0..frame.pixels.len())
            .map(|i| {
                let dx = (i % frame.width) as f64 - x;
                let dy = (i / frame.width) as f64 - y;
                let angle = ((dy.atan2(dx).rem_euclid(TAU) / TAU * ANGLES as f64).round_ties_even()
                    as usize)
                    % ANGLES;
                if dx.hypot(dy) < self.previous[angle] as f64 {
                    255
                } else {
                    0
                }
            })
            .collect();
        let mut mask = FrameMask {
            encoding: MaskEncoding::Foreground,
            width: frame.width,
            height: frame.height,
            pixels,
        };
        self.selector.keep_at_point(&mut mask, point)?;
        Ok(mask)
    }
    pub(crate) async fn segment(
        &mut self,
        index: usize,
        frame: &ImageFrame,
        points: &[PointPrompt],
    ) -> Result<FrameMask, AppError> {
        let [point] = *points else {
            return Err(AppError::bad_request(
                "Polar DP requires one trace point per frame",
            ));
        };
        if frame.channels != 1 {
            return Err(AppError::bad_request(
                "Polar DP requires a single-channel intensity stack",
            ));
        }
        // The ordered image loop awaits this task before using the state again.
        let mut state = std::mem::take(self);
        let frame = frame.clone();
        let (state, mask) = tokio::task::spawn_blocking(move || {
            let mask = state.segment_frame(index, &frame, point);
            (state, mask)
        })
        .await
        .map_err(|e| AppError::internal(e.to_string()))?;
        *self = state;
        mask
    }
}

#[cfg(test)]
mod tests;
