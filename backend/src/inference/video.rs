use std::{path::Path, sync::Arc};

use async_trait::async_trait;

use crate::{
    error::AppError,
    imaging::input_window::{PixelBounds, SharedInputWindow},
    inference::image::{FrameMask, PointPrompt},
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

/// Receives frames in stack order. A successful callback publishes that frame.
pub trait FrameSink: Send {
    fn input_window(&self) -> Option<SharedInputWindow>;
    fn push(&mut self, frame_index: usize, mask: FrameMask) -> Result<(), AppError>;
}

/// Propagate through staged JPEGs. The sink returns to the caller for final
/// repair, sidecars and delivery once the model session has closed.
#[async_trait]
pub trait VideoSegmenter: Send + Sync {
    async fn segment_video<S: FrameSink + 'static>(
        &self,
        frames_dir: &Path,
        prompts: Arc<[VideoFramePrompt]>,
        sink: S,
    ) -> Result<S, AppError>;
}
