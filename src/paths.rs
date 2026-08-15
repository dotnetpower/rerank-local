use std::fs;
use std::path::{Path, PathBuf};

use crate::errors::{RerankError, Result};

pub const CONFIG_FILE: &str = "config.json";
pub const TOKENIZER_FILE: &str = "tokenizer.json";
pub const WEIGHTS_FILE: &str = "model.safetensors";

const MAX_CONFIG_BYTES: u64 = 2 * 1024 * 1024;
const MAX_TOKENIZER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_WEIGHTS_BYTES: u64 = 4 * 1024 * 1024 * 1024;

pub struct ModelFiles {
    pub root: PathBuf,
    pub config: PathBuf,
    pub tokenizer: PathBuf,
}

impl ModelFiles {
    pub fn revalidate_weights(&self) -> Result<PathBuf> {
        checked_file(&self.root, WEIGHTS_FILE, MAX_WEIGHTS_BYTES)
    }
}

impl ModelFiles {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let root = fs::canonicalize(model_dir.as_ref()).map_err(|error| {
            RerankError::ModelDirectory(format!("{}: {error}", model_dir.as_ref().display()))
        })?;
        if !root.is_dir() {
            return Err(RerankError::ModelDirectory(format!(
                "{} is not a directory",
                root.display()
            )));
        }
        checked_file(&root, WEIGHTS_FILE, MAX_WEIGHTS_BYTES)?;
        Ok(Self {
            config: checked_file(&root, CONFIG_FILE, MAX_CONFIG_BYTES)?,
            tokenizer: checked_file(&root, TOKENIZER_FILE, MAX_TOKENIZER_BYTES)?,
            root,
        })
    }
}

fn checked_file(root: &Path, name: &str, max_bytes: u64) -> Result<PathBuf> {
    let candidate = root.join(name);
    let symlink_meta = fs::symlink_metadata(&candidate)
        .map_err(|error| RerankError::ModelFile(format!("{}: {error}", candidate.display())))?;
    if symlink_meta.file_type().is_symlink() {
        return Err(RerankError::ModelFile(format!(
            "{} must not be a symlink",
            candidate.display()
        )));
    }
    let metadata = fs::metadata(&candidate)
        .map_err(|error| RerankError::ModelFile(format!("{}: {error}", candidate.display())))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > max_bytes {
        return Err(RerankError::ModelFile(format!(
            "{} must be a non-empty regular file no larger than {max_bytes} bytes",
            candidate.display()
        )));
    }
    Ok(candidate)
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn rejects_symlinked_model_files() {
        let root =
            std::env::temp_dir().join(format!("rerank-local-symlink-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("target"), b"weights").unwrap();
        symlink(root.join("target"), root.join(WEIGHTS_FILE)).unwrap();
        let error = checked_file(&root, WEIGHTS_FILE, MAX_WEIGHTS_BYTES).unwrap_err();
        assert!(matches!(error, RerankError::ModelFile(_)));
        fs::remove_dir_all(root).unwrap();
    }
}
