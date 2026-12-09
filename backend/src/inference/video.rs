use std::{path::Path, sync::Arc};

use async_trait::async_trait;

use crate::{
    error::AppError,
    imaging::input_window::{PixelBounds, SharedInputWindow},
    inference::{image::PointPrompt, SegmentationOutput},
};

#[derive(Debug, Clone)]
pub enum VideoFramePrompt {
    Points {
        frame_index: usize,
        points: Vec<PointPrompt>,
    },
    FirstFrameBox(Arc<PixelBounds>),
    TextSeed,
}

impl VideoFramePrompt {
    pub fn frame_index(&self) -> usize {
        match self {
            Self::Points { frame_index, .. } => *frame_index,
            Self::FirstFrameBox(_) | Self::TextSeed => 0,
        }
    }

    pub fn points(&self) -> &[PointPrompt] {
        match self {
            Self::Points { points, .. } => points,
            Self::FirstFrameBox(_) | Self::TextSeed => &[],
        }
    }
}

pub type FrameProgressCallback = Arc<dyn Fn(usize, usize) + Send + Sync>;

/// Segmenter that propagates prompts through a stack of staged frame images.
///
/// `frames_dir` must be a directory of JPEG files as written by
/// `imaging::preprocess::stage_input_frames` with `PreparedFrameEncoding::Jpeg`.
/// The returned masks have one entry per frame in `frames_dir`,
/// in the same order as the files would be sorted by file name.
#[async_trait]
pub trait VideoSegmenter: Send + Sync {
    async fn segment_video(
        &self,
        frames_dir: &Path,
        prompts: Arc<[VideoFramePrompt]>,
        input_window: Option<SharedInputWindow>,
        progress: Option<FrameProgressCallback>,
    ) -> Result<SegmentationOutput, AppError>;
}
