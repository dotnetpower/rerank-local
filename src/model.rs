use std::cmp::Ordering;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::bert::BertModel;

use crate::config::{self, PROFILE};
use crate::errors::{RerankError, Result};
use crate::paths::ModelFiles;
use crate::tokenizer::PairTokenizer;

pub const DEFAULT_BATCH_CAP: usize = 64;
pub const ABSOLUTE_BATCH_CAP: usize = 256;
const MAX_TEXT_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRequest {
    Auto,
    Cpu,
    Cuda,
}

impl DeviceRequest {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            other => Err(RerankError::InvalidDevice(format!(
                "expected auto, cpu, or cuda; received {other:?}"
            ))),
        }
    }
}

pub struct RerankRuntime {
    files: ModelFiles,
    tokenizer: PairTokenizer,
    model: BertModel,
    pooler: candle_nn::Linear,
    classifier: candle_nn::Linear,
    device: Device,
    device_name: &'static str,
}

impl RerankRuntime {
    pub fn load(model_dir: &str, request: DeviceRequest) -> Result<Self> {
        let files = ModelFiles::load(model_dir)?;
        let validated = config::load(&files.config)?;
        let tokenizer = PairTokenizer::load(
            &files.tokenizer,
            validated.bert.max_position_embeddings,
            validated.bert.pad_token_id,
        )?;
        let (device, device_name) = select_device(request)?;
        let weights = files.revalidate_weights()?;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(std::slice::from_ref(&weights), DType::F32, &device)
                .map_err(|error| RerankError::Weights(error.to_string()))?
        };
        let model = BertModel::load(vb.clone(), &validated.bert)
            .map_err(|error| RerankError::Weights(format!("BERT weights: {error}")))?;
        let pooler = candle_nn::linear(
            validated.bert.hidden_size,
            validated.bert.hidden_size,
            vb.pp("bert.pooler.dense"),
        )
        .map_err(|error| RerankError::Weights(format!("pooler weights: {error}")))?;
        let classifier = candle_nn::linear(
            validated.bert.hidden_size,
            validated.num_labels,
            vb.pp("classifier"),
        )
        .map_err(|error| RerankError::Weights(format!("classifier weights: {error}")))?;
        Ok(Self {
            files,
            tokenizer,
            model,
            pooler,
            classifier,
            device,
            device_name,
        })
    }

    pub fn score(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        validate_inputs(query, documents)?;
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let encoded = self.tokenizer.encode(query, documents)?;
        let input_ids = rows_to_tensor(&encoded.input_ids, &self.device)?;
        let type_ids = rows_to_tensor(&encoded.type_ids, &self.device)?;
        let mask = rows_to_tensor(&encoded.attention_mask, &self.device)?;
        let hidden = self
            .model
            .forward(&input_ids, &type_ids, Some(&mask))
            .map_err(|error| RerankError::Inference(format!("BERT forward: {error}")))?;
        let cls = hidden
            .i((.., 0, ..))
            .map_err(|error| RerankError::Inference(format!("CLS pooling: {error}")))?;
        let logits = self
            .pooler
            .forward(&cls)
            .and_then(|value| value.tanh())
            .and_then(|value| self.classifier.forward(&value))
            .map_err(|error| RerankError::Inference(format!("classifier forward: {error}")))?;
        logits
            .flatten_all()
            .and_then(|value| value.to_vec1::<f32>())
            .map_err(|error| RerankError::Inference(format!("read scores: {error}")))
    }

    pub fn rank(&self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>> {
        let scores = self.score(query, documents)?;
        let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        ranked.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });
        Ok(ranked)
    }

    pub fn model_dir(&self) -> String {
        self.files.root.to_string_lossy().into_owned()
    }

    pub fn device_name(&self) -> &'static str {
        self.device_name
    }

    pub fn profile(&self) -> &'static str {
        PROFILE
    }
}

fn validate_inputs(query: &str, documents: &[String]) -> Result<()> {
    if query.trim().is_empty() || query.len() > MAX_TEXT_BYTES {
        return Err(RerankError::InvalidInput(format!(
            "query must contain 1..={MAX_TEXT_BYTES} UTF-8 bytes"
        )));
    }
    if documents.len() > ABSOLUTE_BATCH_CAP {
        return Err(RerankError::InvalidInput(format!(
            "document batch exceeds {ABSOLUTE_BATCH_CAP}"
        )));
    }
    for (index, document) in documents.iter().enumerate() {
        if document.trim().is_empty() || document.len() > MAX_TEXT_BYTES {
            return Err(RerankError::InvalidInput(format!(
                "documents[{index}] must contain 1..={MAX_TEXT_BYTES} UTF-8 bytes"
            )));
        }
    }
    Ok(())
}

fn rows_to_tensor(rows: &[Vec<u32>], device: &Device) -> Result<Tensor> {
    let width = rows.first().map(Vec::len).unwrap_or(0);
    if rows.iter().any(|row| row.len() != width) {
        return Err(RerankError::Tokenizer(
            "tokenizer returned ragged padded rows".to_owned(),
        ));
    }
    Tensor::from_vec(
        rows.iter().flatten().copied().collect::<Vec<_>>(),
        (rows.len(), width),
        device,
    )
    .map_err(|error| RerankError::Inference(format!("build input tensor: {error}")))
}

fn select_device(request: DeviceRequest) -> Result<(Device, &'static str)> {
    match request {
        DeviceRequest::Cpu => Ok((Device::Cpu, "cpu")),
        DeviceRequest::Auto => Ok(try_cuda().unwrap_or((Device::Cpu, "cpu"))),
        DeviceRequest::Cuda => try_cuda().ok_or_else(|| {
            RerankError::InvalidDevice(
                "CUDA requested but this build has no usable CUDA device".to_owned(),
            )
        }),
    }
}

#[cfg(feature = "cuda")]
fn try_cuda() -> Option<(Device, &'static str)> {
    Device::new_cuda(0).ok().map(|device| (device, "cuda"))
}

#[cfg(not(feature = "cuda"))]
fn try_cuda() -> Option<(Device, &'static str)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_parser_is_strict() {
        assert_eq!(DeviceRequest::parse("cpu").unwrap(), DeviceRequest::Cpu);
        assert!(DeviceRequest::parse("cuda:0").is_err());
    }

    #[test]
    fn input_validation_rejects_empty_values_and_oversized_batches() {
        assert!(validate_inputs("", &["document".to_owned()]).is_err());
        assert!(validate_inputs("query", &["".to_owned()]).is_err());
        assert!(validate_inputs("query", &vec!["x".to_owned(); 257]).is_err());
    }

    #[test]
    fn cpu_is_always_available() {
        let (device, label) = select_device(DeviceRequest::Cpu).unwrap();
        assert!(device.is_cpu());
        assert_eq!(label, "cpu");
    }
}
