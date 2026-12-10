use serde::{Deserialize, Serialize};

use crate::error::AppError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadRequest {
    pub model_type: String,
    pub hf_token: Option<String>,
}

#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct InputWindowOptions {
    pub margin: usize,
    pub max_growth: usize,
    pub window_size: Option<usize>,
}

impl Default for InputWindowOptions {
    fn default() -> Self {
        Self {
            margin: 8,
            max_growth: 5,
            window_size: None,
        }
    }
}

impl InputWindowOptions {
    pub fn validate(&self) -> Result<(), AppError> {
        if self.window_size == Some(0) {
            return Err(AppError::bad_request(
                "input_window.window_size must be positive or null",
            ));
        }
        Ok(())
    }
}

/// The wire format defaults to trace for clients predating box prompts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "PromptFields", into = "PromptFields")]
pub enum PromptSelection {
    #[default]
    Trace,
    Box(std::sync::Arc<crate::imaging::input_window::PixelBounds>),
    Text(std::sync::Arc<str>),
    TextPoints(std::sync::Arc<str>),
}

impl PromptSelection {
    pub fn concept(&self) -> Option<&std::sync::Arc<str>> {
        match self {
            Self::Text(text) | Self::TextPoints(text) => Some(text),
            _ => None,
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PromptMode {
    #[default]
    Trace,
    Box,
    Text,
    TextPoints,
}

#[derive(Serialize, Deserialize)]
struct BoxField {
    frame_index: usize,
    #[serde(flatten)]
    bounds: crate::imaging::input_window::PixelBounds,
}

#[derive(Serialize, Deserialize)]
struct PromptFields {
    #[serde(default)]
    prompt_mode: PromptMode,
    box_prompt: Option<BoxField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_text: Option<std::sync::Arc<str>>,
}

impl TryFrom<PromptFields> for PromptSelection {
    type Error = &'static str;
    fn try_from(fields: PromptFields) -> Result<Self, Self::Error> {
        if matches!(fields.prompt_mode, PromptMode::Trace | PromptMode::Box)
            && fields.prompt_text.is_some()
        {
            return Err("prompt_text requires text or text_points mode");
        }
        match (fields.prompt_mode, fields.box_prompt) {
            (PromptMode::Text | PromptMode::TextPoints, Some(_)) => {
                Err("text modes cannot include a box_prompt")
            }
            (mode @ (PromptMode::Text | PromptMode::TextPoints), None) => {
                let text = fields.prompt_text.ok_or("text modes require prompt_text")?;
                Ok(if matches!(mode, PromptMode::Text) {
                    Self::Text(text)
                } else {
                    Self::TextPoints(text)
                })
            }
            (PromptMode::Trace, None) => Ok(Self::Trace),
            (PromptMode::Trace, Some(_)) => Err("trace mode cannot include a box_prompt"),
            (PromptMode::Box, None) => Err("box mode requires a box_prompt"),
            (PromptMode::Box, Some(rect)) if rect.frame_index != 0 => {
                Err("box_prompt must be on frame 0")
            }
            (PromptMode::Box, Some(rect))
                if rect.bounds.left >= rect.bounds.right
                    || rect.bounds.top >= rect.bounds.bottom =>
            {
                Err("box_prompt must have positive width and height")
            }
            (PromptMode::Box, Some(rect)) => Ok(Self::Box(rect.bounds.into())),
        }
    }
}

impl From<PromptSelection> for PromptFields {
    fn from(selection: PromptSelection) -> Self {
        match selection {
            PromptSelection::Text(text) => Self {
                prompt_mode: PromptMode::Text,
                prompt_text: Some(text),
                box_prompt: None,
            },
            PromptSelection::TextPoints(text) => Self {
                prompt_mode: PromptMode::TextPoints,
                prompt_text: Some(text),
                box_prompt: None,
            },
            PromptSelection::Trace => Self {
                prompt_mode: PromptMode::Trace,
                prompt_text: None,
                box_prompt: None,
            },
            PromptSelection::Box(bounds) => Self {
                prompt_mode: PromptMode::Box,
                prompt_text: None,
                box_prompt: Some(BoxField {
                    frame_index: 0,
                    bounds: *bounds,
                }),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessRequest {
    pub file_path: String,
    pub output_file: String,
    pub model_type: String,
    pub predictor_type: String,
    #[serde(flatten)]
    pub prompt: PromptSelection,
    #[serde(default)]
    pub keep_centerline_component: bool,
    #[serde(default)]
    pub repair_inconsistent_frames: bool,
    #[serde(default)]
    pub keep_unrepaired: bool,
    #[serde(default)]
    pub max_prompt_gap: Option<usize>,
    #[serde(default)]
    pub input_window: Option<InputWindowOptions>,
    #[serde(default)]
    pub overlay_annotation_points: bool,
    #[serde(default = "default_annotation_overlay_intensity")]
    pub annotation_overlay_intensity: u8,
}

impl ProcessRequest {
    pub fn validate(&self) -> Result<(), AppError> {
        if self.file_path.trim().is_empty() {
            return Err(AppError::bad_request("file_path must not be empty"));
        }
        if self.output_file.trim().is_empty() {
            return Err(AppError::bad_request("output_file must not be empty"));
        }
        if self.model_type.trim().is_empty() {
            return Err(AppError::bad_request("model_type must not be empty"));
        }
        if self.model_type == crate::inference::polar_dp::METHOD
            && (self.predictor_type != "ImagePredictor"
                || self.prompt != PromptSelection::Trace
                || self.max_prompt_gap.is_some()
                || self.input_window.is_some())
        {
            return Err(AppError::bad_request("Polar DP uses per-frame trace points and a frame-based radius; select ImagePredictor with trace prompts, no max prompt gap and no adaptive input window"));
        }
        if let Some(concept) = self.prompt.concept() {
            if !matches!(self.model_type.as_str(), "medical_sam3" | "sam3") {
                return Err(AppError::bad_request(
                    "Text prompting requires SAM3 or Medical SAM3",
                ));
            }
            if concept.trim().is_empty() {
                return Err(AppError::bad_request("Enter a nonempty text concept"));
            }
        }
        if let Some(options) = self.input_window {
            options.validate()?;
        }

        if matches!(self.prompt, PromptSelection::Box(_)) && self.predictor_type != "VideoPredictor"
        {
            return Err(AppError::bad_request(
                "Box mode requires VideoPredictor to propagate the frame-0 prompt",
            ));
        }
        match self.predictor_type.as_str() {
            "ImagePredictor" | "VideoPredictor" => Ok(()),
            _ => Err(AppError::bad_request(format!(
                "Unknown predictor type: {}",
                self.predictor_type
            ))),
        }
    }
}

const fn default_annotation_overlay_intensity() -> u8 {
    127
}

#[cfg(test)]
mod tests {
    use super::{InputWindowOptions, ProcessRequest};
    use serde_json::json;

    #[test]
    fn prompt_gap_defaults_off_and_accepts_only_unsigned_integers_or_null() {
        let original = json!({
            "file_path": "/input.tif",
            "output_file": "/output.tif",
            "model_type": "sam3",
            "predictor_type": "VideoPredictor"
        });
        let request: ProcessRequest = serde_json::from_value(original.clone()).unwrap();
        assert_eq!(request.max_prompt_gap, None);
        for (value, expected) in [
            (json!(null), None),
            (json!(0), Some(0)),
            (json!(64), Some(64)),
        ] {
            let mut body = original.clone();
            body["max_prompt_gap"] = value;
            let request: ProcessRequest = serde_json::from_value(body).unwrap();
            request.validate().unwrap();
            assert_eq!(request.max_prompt_gap, expected);
        }
        for value in [json!(-1), json!(1.5), json!("64")] {
            let mut body = original.clone();
            body["max_prompt_gap"] = value;
            assert!(serde_json::from_value::<ProcessRequest>(body).is_err());
        }
    }

    #[test]
    fn frame_repair_booleans_default_off_and_accept_all_combinations() {
        for predictor in ["ImagePredictor", "VideoPredictor"] {
            let original = json!({
                "file_path": "/input.tif",
                "output_file": "/output.tif",
                "model_type": "sam3",
                "predictor_type": predictor
            });
            let request: ProcessRequest = serde_json::from_value(original.clone()).unwrap();
            assert!(!request.repair_inconsistent_frames);
            assert!(!request.keep_unrepaired);
            for repair in [false, true] {
                for keep_unrepaired in [false, true] {
                    let mut body = original.clone();
                    body["repair_inconsistent_frames"] = json!(repair);
                    body["keep_unrepaired"] = json!(keep_unrepaired);
                    let request: ProcessRequest = serde_json::from_value(body).unwrap();
                    request.validate().unwrap();
                    assert_eq!(request.repair_inconsistent_frames, repair);
                    assert_eq!(request.keep_unrepaired, keep_unrepaired);
                }
            }
        }
    }

    #[test]
    fn frame_repair_options_accept_only_booleans() {
        let original = json!({
            "file_path": "/input.tif",
            "output_file": "/output.tif",
            "model_type": "sam3",
            "predictor_type": "ImagePredictor"
        });
        for key in ["repair_inconsistent_frames", "keep_unrepaired"] {
            for value in [json!(null), json!({}), json!(1), json!("true")] {
                let mut body = original.clone();
                body[key] = value;
                assert!(serde_json::from_value::<ProcessRequest>(body).is_err());
            }
        }
    }

    #[test]
    fn input_window_defaults_off_and_an_empty_block_enables_defaults() {
        for predictor in ["ImagePredictor", "VideoPredictor"] {
            let original = json!({
                "file_path": "/input.tif",
                "output_file": "/output.tif",
                "model_type": "sam3",
                "predictor_type": predictor
            });
            let request: ProcessRequest = serde_json::from_value(original.clone()).unwrap();
            assert_eq!(request.input_window, None);
            for (value, expected) in [
                (json!(null), None),
                (json!({}), Some(InputWindowOptions::default())),
                (
                    json!({"margin": 0, "max_growth": 0, "window_size": 1}),
                    Some(InputWindowOptions {
                        margin: 0,
                        max_growth: 0,
                        window_size: Some(1),
                    }),
                ),
                (
                    json!({"margin": 12, "window_size": null}),
                    Some(InputWindowOptions {
                        margin: 12,
                        ..InputWindowOptions::default()
                    }),
                ),
            ] {
                let mut body = original.clone();
                body["input_window"] = value;
                let request: ProcessRequest = serde_json::from_value(body).unwrap();
                request.validate().unwrap();
                assert_eq!(request.input_window, expected);
            }
            let mut body = original;
            body["input_window"] = json!({"window_size": 0});
            let request: ProcessRequest = serde_json::from_value(body).unwrap();
            assert!(request.validate().is_err());
        }
    }

    #[test]
    fn input_window_dimensions_accept_only_unsigned_integers() {
        for key in ["margin", "max_growth", "window_size"] {
            for value in [json!(-1), json!(1.5), json!("8"), json!(false)] {
                let mut options = json!({});
                options[key] = value;
                assert!(serde_json::from_value::<InputWindowOptions>(options).is_err());
            }
        }
        for key in ["margin", "max_growth"] {
            let mut options = json!({});
            options[key] = json!(null);
            assert!(serde_json::from_value::<InputWindowOptions>(options).is_err());
        }
        InputWindowOptions {
            margin: usize::MAX,
            max_growth: usize::MAX,
            window_size: Some(usize::MAX),
        }
        .validate()
        .unwrap();
    }
}

#[cfg(test)]
mod box_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn box_mode_requires_one_nonempty_rectangle_on_frame_zero_and_video() {
        let fields = json!({"prompt_mode":"box","box_prompt":{"frame_index":0,"left":0,"top":0,"right":400,"bottom":200}});
        let base = json!({"file_path":"in.tif","output_file":"out.tif","model_type":"sam3","predictor_type":"VideoPredictor"});
        let parse = |fields: serde_json::Value| {
            let mut body = base.clone();
            body.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            serde_json::from_value::<ProcessRequest>(body)
        };
        let mut request = parse(fields.clone()).unwrap();
        request.validate().unwrap();
        request.predictor_type = "ImagePredictor".into();
        assert!(request
            .validate()
            .unwrap_err()
            .to_string()
            .contains("VideoPredictor"));
        assert!(parse(json!({"prompt_mode":"box"})).is_err());
        let mut later = fields.clone();
        later["box_prompt"]["frame_index"] = 1.into();
        assert!(parse(later).is_err());
        let mut empty = fields.clone();
        empty["box_prompt"]["right"] = 0.into();
        assert!(parse(empty).is_err());
        let mut mixed = fields;
        mixed["prompt_mode"] = "trace".into();
        assert!(parse(mixed).is_err());
        assert_eq!(parse(json!({})).unwrap().prompt, PromptSelection::Trace);
    }

    #[test]
    fn polar_accepts_cleanup_and_repair_and_rejects_conflicting_prompt_settings() {
        let request = json!({
            "file_path":"in.tif","output_file":"out.tif","model_type":"polar_dp",
            "predictor_type":"ImagePredictor","keep_centerline_component":true,
            "repair_inconsistent_frames":true,"keep_unrepaired":true,"overlay_annotation_points":true,
        });
        let parse = |wire| {
            serde_json::from_value::<ProcessRequest>(wire)
                .unwrap()
                .validate()
        };
        assert!(parse(request.clone()).is_ok());
        for change in [
            json!({"predictor_type":"VideoPredictor"}),
            json!({"max_prompt_gap":3}),
            json!({"input_window":{"margin":4}}),
            json!({"prompt_mode":"box","box_prompt":{"left":1,"top":1,"right":5,"bottom":5,"frame_index":0}}),
        ] {
            let mut conflicting = request.clone();
            conflicting
                .as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            assert!(parse(conflicting).is_err());
        }
    }
}
