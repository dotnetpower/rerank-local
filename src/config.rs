use std::collections::HashMap;
use std::fs;
use std::path::Path;

use candle_transformers::models::bert::Config as BertConfig;
use serde::Deserialize;

use crate::errors::{RerankError, Result};

pub const PROFILE: &str = "cross-encoder/ms-marco-MiniLM-L-6-v2";
const ARCHITECTURE: &str = "BertForSequenceClassification";
const MODEL_TYPE: &str = "bert";
const VOCAB_SIZE: usize = 30_522;
const HIDDEN_SIZE: usize = 384;
const LAYERS: usize = 6;
const HEADS: usize = 12;
const INTERMEDIATE_SIZE: usize = 1_536;
const MAX_POSITIONS: usize = 512;
const TYPE_VOCAB_SIZE: usize = 2;
const NUM_LABELS: usize = 1;
const SCORE_ACTIVATION: &str = "torch.nn.modules.linear.Identity";

#[derive(Debug, Deserialize)]
struct RawConfig {
    architectures: Option<Vec<String>>,
    model_type: Option<String>,
    vocab_size: Option<usize>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    intermediate_size: Option<usize>,
    max_position_embeddings: Option<usize>,
    type_vocab_size: Option<usize>,
    num_labels: Option<usize>,
    id2label: Option<HashMap<String, String>>,
    pad_token_id: Option<usize>,
    sbert_ce_default_activation_function: Option<String>,
}

pub struct ValidatedConfig {
    pub bert: BertConfig,
    pub num_labels: usize,
}

pub fn load(path: &Path) -> Result<ValidatedConfig> {
    let text = fs::read_to_string(path)
        .map_err(|error| RerankError::Config(format!("{}: {error}", path.display())))?;
    let raw: RawConfig = serde_json::from_str(&text)
        .map_err(|error| RerankError::Config(format!("{}: {error}", path.display())))?;
    check_str(
        "architectures[0]",
        raw.architectures
            .as_deref()
            .and_then(|values| values.first())
            .map(String::as_str),
        ARCHITECTURE,
    )?;
    check_str("model_type", raw.model_type.as_deref(), MODEL_TYPE)?;
    check_usize("vocab_size", raw.vocab_size, VOCAB_SIZE)?;
    check_usize("hidden_size", raw.hidden_size, HIDDEN_SIZE)?;
    check_usize("num_hidden_layers", raw.num_hidden_layers, LAYERS)?;
    check_usize("num_attention_heads", raw.num_attention_heads, HEADS)?;
    check_usize(
        "intermediate_size",
        raw.intermediate_size,
        INTERMEDIATE_SIZE,
    )?;
    check_usize(
        "max_position_embeddings",
        raw.max_position_embeddings,
        MAX_POSITIONS,
    )?;
    check_usize("type_vocab_size", raw.type_vocab_size, TYPE_VOCAB_SIZE)?;
    let num_labels = raw
        .num_labels
        .or_else(|| raw.id2label.as_ref().map(HashMap::len));
    check_usize("num_labels/id2label", num_labels, NUM_LABELS)?;
    check_str(
        "sbert_ce_default_activation_function",
        raw.sbert_ce_default_activation_function.as_deref(),
        SCORE_ACTIVATION,
    )?;
    if raw.pad_token_id.is_none() {
        return Err(RerankError::UnsupportedModel(
            "pad_token_id is missing".to_owned(),
        ));
    }
    let bert = serde_json::from_str(&text).map_err(|error| {
        RerankError::Config(format!("cannot map config to Candle BERT config: {error}"))
    })?;
    Ok(ValidatedConfig {
        bert,
        num_labels: NUM_LABELS,
    })
}

fn check_str(name: &str, actual: Option<&str>, expected: &str) -> Result<()> {
    if actual == Some(expected) {
        Ok(())
    } else {
        Err(RerankError::UnsupportedModel(format!(
            "{name}={actual:?}; expected {expected:?} for {PROFILE}"
        )))
    }
}

fn check_usize(name: &str, actual: Option<usize>, expected: usize) -> Result<()> {
    if actual == Some(expected) {
        Ok(())
    } else {
        Err(RerankError::UnsupportedModel(format!(
            "{name}={actual:?}; expected {expected} for {PROFILE}"
        )))
    }
}
