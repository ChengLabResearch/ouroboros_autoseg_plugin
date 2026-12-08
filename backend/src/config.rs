use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
};

use crate::error::AppError;

/// Candle opens the bundled asset only for visual-prompt sessions.
pub fn bundled_tokenizer_path() -> PathBuf {
    PathBuf::from(option_env!("BUNDLED_SAM3_TOKENIZER").unwrap_or(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/assets/tokenizer.json"
    )))
}

pub fn require_box_tokenizer(path: &Path) -> Result<(), AppError> {
    std::fs::File::open(path)
        .and_then(|file| {
            if file.metadata()?.is_file() {
                Ok(())
            } else {
                Err(std::io::Error::other("expected a file"))
            }
        })
        .map_err(|err| {
            AppError::internal(format!(
                "Box prompting requires the bundled CLIP tokenizer at {}: {err}",
                path.display()
            ))
        })
}

#[derive(Debug, Clone, Copy)]
pub enum DownloadSource {
    PublicUrl(&'static str),
    HuggingFace {
        repo: &'static str,
        revision: &'static str,
        filename: &'static str,
        requires_token: bool,
    },
}

impl DownloadSource {
    pub fn url(&self, huggingface_base_url: &str) -> String {
        match self {
            Self::PublicUrl(url) => (*url).to_string(),
            Self::HuggingFace {
                repo,
                revision,
                filename,
                ..
            } => {
                let base = huggingface_base_url.trim_end_matches('/');
                format!("{base}/{repo}/resolve/{revision}/{filename}")
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ModelDescriptor {
    pub model_name: &'static str,
    pub checkpoint_file: &'static str,
    pub download_source: DownloadSource,
}

const MODEL_CATALOG: &[ModelDescriptor] = &[
    ModelDescriptor {
        model_name: "sam2_hiera_tiny",
        checkpoint_file: "sam2_hiera_tiny.pt",
        download_source: DownloadSource::PublicUrl(
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt",
        ),
    },
    ModelDescriptor {
        model_name: "sam2_hiera_small",
        checkpoint_file: "sam2_hiera_small.pt",
        download_source: DownloadSource::PublicUrl(
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
        ),
    },
    ModelDescriptor {
        model_name: "sam2_hiera_base_plus",
        checkpoint_file: "sam2_hiera_base_plus.pt",
        download_source: DownloadSource::PublicUrl(
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
        ),
    },
    ModelDescriptor {
        model_name: "sam2_hiera_large",
        checkpoint_file: "sam2_hiera_large.pt",
        download_source: DownloadSource::PublicUrl(
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
        ),
    },
    ModelDescriptor {
        model_name: "sam3",
        checkpoint_file: "sam3.pt",
        download_source: DownloadSource::HuggingFace {
            repo: "facebook/sam3",
            revision: "main",
            filename: "sam3.pt",
            requires_token: true,
        },
    },
    ModelDescriptor {
        model_name: "medical_sam3",
        checkpoint_file: "medical_sam3.pt",
        download_source: DownloadSource::HuggingFace {
            repo: "ChongCong/Medical-SAM3",
            // Preserve the point-prompted checkpoint-5 baseline. Upstream removed
            // this file from main; checkpoint 8 and LoRA require separate validation.
            revision: "716c9e1fb70edbdbbe65526b781e3a60f382d6cc",
            filename: "checkpoint_3D.pt",
            requires_token: false,
        },
    },
];

const TRACKED_MODEL_STATUS: &[&str] = &["sam3", "medical_sam3"];

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub plugin_name: String,
    pub volume_name: String,
    pub volume_server_url: String,
    pub huggingface_base_url: String,
    pub internal_volume_path: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub fallback_annotation_interval: usize,
    pub bind_address: SocketAddr,
}

impl AppConfig {
    pub fn from_env() -> Result<Self, AppError> {
        let plugin_name = "sam3-segmentation".to_string();
        let volume_name = "ouroboros-volume".to_string();
        let volume_server_url = std::env::var("VOLUME_SERVER_URL")
            .unwrap_or_else(|_| "http://host.docker.internal:3001".to_string());
        let huggingface_base_url = std::env::var("HUGGINGFACE_BASE_URL")
            .unwrap_or_else(|_| "https://huggingface.co".to_string());
        let internal_volume_path = if running_in_docker() {
            PathBuf::from("/ouroboros-volume")
        } else {
            PathBuf::from(
                std::env::var("VOLUME_MOUNT_PATH")
                    .unwrap_or_else(|_| "/tmp/ouroboros-volume".to_string()),
            )
        };
        let checkpoint_dir = internal_volume_path
            .join("persist")
            // The manifest plugin ID owns persistent storage; plugin_name is
            // the existing scratch namespace used by volume transfers.
            .join("auto-segmentation")
            .join("chkpts");
        let fallback_annotation_interval = std::env::var("FALLBACK_ANNOTATION_INTERVAL")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(200);
        let bind_address = SocketAddr::new(
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            std::env::var("PORT")
                .ok()
                .and_then(|value| value.parse::<u16>().ok())
                .unwrap_or(8686),
        );

        Ok(Self {
            plugin_name,
            volume_name,
            volume_server_url,
            huggingface_base_url,
            internal_volume_path,
            checkpoint_dir,
            fallback_annotation_interval,
            bind_address,
        })
    }

    pub fn model_descriptor(&self, model_name: &str) -> Option<&'static ModelDescriptor> {
        MODEL_CATALOG
            .iter()
            .find(|descriptor| descriptor.model_name == model_name)
    }

    pub fn tracked_model_status(&self) -> &'static [&'static str] {
        TRACKED_MODEL_STATUS
    }

    pub fn plugin_root(&self) -> PathBuf {
        self.internal_volume_path.join(&self.plugin_name)
    }

    pub fn checkpoint_path(&self, model_name: &str) -> PathBuf {
        match self.model_descriptor(model_name) {
            Some(descriptor) => self.checkpoint_dir.join(descriptor.checkpoint_file),
            None => self.checkpoint_dir.join(format!("{model_name}.pt")),
        }
    }

    pub fn ensure_checkpoint_dir(&self) -> Result<(), AppError> {
        std::fs::create_dir_all(&self.checkpoint_dir)?;
        Ok(())
    }

    /// Import completed checkpoints before any request or download can start.
    /// The legacy directory is a migration source, never a runtime fallback.
    pub(crate) fn migrate_legacy_checkpoints(&self) -> Result<(), AppError> {
        let legacy_dir = self.plugin_root().join("chkpts");
        let migration_error = |error| {
            AppError::internal(format!(
                "Failed to migrate checkpoints from {} to {}: {error}",
                legacy_dir.display(),
                self.checkpoint_dir.display()
            ))
        };
        let entries = match std::fs::read_dir(&legacy_dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(migration_error(error)),
        };

        for entry in entries {
            let entry = entry.map_err(&migration_error)?;
            let source = entry.path();
            if !entry.file_type().map_err(&migration_error)?.is_file()
                || source.extension().is_none_or(|extension| extension != "pt")
            {
                continue;
            }
            let destination = self.checkpoint_dir.join(entry.file_name());
            // Preserve any existing destination, including a symlink. Startup
            // precedes the checkpoint service, so no owned download can race us.
            match destination.symlink_metadata() {
                Ok(_) => continue,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(migration_error(error)),
            }
            self.ensure_checkpoint_dir()
                .and_then(|()| std::fs::rename(&source, &destination).map_err(AppError::from))
                .map_err(|error| {
                    AppError::internal(format!(
                        "Failed to migrate checkpoint {} to {}: {error}",
                        source.display(),
                        destination.display()
                    ))
                })?;
        }
        Ok(())
    }

    pub fn volume_server_endpoint(&self, path: &str) -> String {
        let base = self.volume_server_url.trim_end_matches('/');
        let path = path.trim_start_matches('/');
        format!("{base}/{path}")
    }
}

fn running_in_docker() -> bool {
    Path::new("/.dockerenv").exists() || std::env::var("RUNNING_IN_DOCKER").as_deref() == Ok("1")
}

#[cfg(test)]
mod tests;
