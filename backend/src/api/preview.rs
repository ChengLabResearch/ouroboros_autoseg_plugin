use axum::{extract::State, http::header, response::IntoResponse, Json};
use serde::Deserialize;

use crate::{
    app_state::AppState,
    config::{bundled_tokenizer_path, require_box_tokenizer},
    domain::paths::parse_mixed_path,
    error::AppError,
    imaging::{preprocess::encode_video_jpeg, tiff_io::read_first_volume_frame},
    services::volume::{copy_first_frame_to_volume, VolumeFileMapping},
};

#[derive(Deserialize)]
pub struct PreviewRequest {
    pub file_path: String,
}

pub async fn box_preview(
    State(state): State<AppState>,
    Json(request): Json<PreviewRequest>,
) -> Result<impl IntoResponse, AppError> {
    require_box_tokenizer(&bundled_tokenizer_path())?;
    let input = parse_mixed_path(&request.file_path)?;
    if input.file_name == "." || input.file_name == ".." {
        return Err(AppError::bad_request(
            "Select a named volume file or directory",
        ));
    }
    // Let the transfer and its private scratch directory finish together even
    // if the user selects a different input while the host is copying.
    let jpeg = tokio::spawn(async move {
        let root = state.config().plugin_root();
        tokio::fs::create_dir_all(&root).await?;
        let scratch = tempfile::Builder::new()
            .prefix("box-preview-")
            .tempdir_in(root)?;
        let folder = scratch.path().file_name().unwrap().to_str().unwrap();
        copy_first_frame_to_volume(
            state.http_client(),
            state.config(),
            &[VolumeFileMapping::new(input.raw, folder)],
        )
        .await?;
        tokio::task::spawn_blocking(move || {
            let frame = read_first_volume_frame(&scratch.path().join(input.file_name))?;
            let mut jpeg = Vec::new();
            encode_video_jpeg(&frame, &mut jpeg)?;
            Ok::<_, AppError>(jpeg)
        })
        .await
        .map_err(|e| AppError::internal(e.to_string()))?
    })
    .await
    .map_err(|e| AppError::internal(e.to_string()))??;
    Ok(([(header::CONTENT_TYPE, "image/jpeg")], jpeg))
}
