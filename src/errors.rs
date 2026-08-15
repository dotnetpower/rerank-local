use thiserror::Error;

pub type Result<T> = std::result::Result<T, RerankError>;

#[derive(Debug, Error)]
pub enum RerankError {
    #[error("invalid model directory: {0}")]
    ModelDirectory(String),
    #[error("missing or invalid model file: {0}")]
    ModelFile(String),
    #[error("invalid model config: {0}")]
    Config(String),
    #[error("unsupported model: {0}")]
    UnsupportedModel(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("invalid device: {0}")]
    InvalidDevice(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("weights error: {0}")]
    Weights(String),
    #[error("inference error: {0}")]
    Inference(String),
}
