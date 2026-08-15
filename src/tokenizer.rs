use std::path::Path;

use tokenizers::{
    EncodeInput, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams, TruncationStrategy,
};

use crate::errors::{RerankError, Result};

pub struct EncodedBatch {
    pub input_ids: Vec<Vec<u32>>,
    pub type_ids: Vec<Vec<u32>>,
    pub attention_mask: Vec<Vec<u32>>,
}

pub struct PairTokenizer {
    inner: Tokenizer,
}

impl PairTokenizer {
    pub fn load(path: &Path, max_length: usize, pad_token_id: usize) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(path)
            .map_err(|error| RerankError::Tokenizer(error.to_string()))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_length.min(512),
                strategy: TruncationStrategy::LongestFirst,
                ..Default::default()
            }))
            .map_err(|error| RerankError::Tokenizer(error.to_string()))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_id: pad_token_id as u32,
            ..Default::default()
        }));
        Ok(Self { inner: tokenizer })
    }

    pub fn encode(&self, query: &str, documents: &[String]) -> Result<EncodedBatch> {
        let pairs: Vec<EncodeInput> = documents
            .iter()
            .map(|document| EncodeInput::Dual(query.to_owned().into(), document.clone().into()))
            .collect();
        let encodings = self
            .inner
            .encode_batch(pairs, true)
            .map_err(|error| RerankError::Tokenizer(error.to_string()))?;
        Ok(EncodedBatch {
            input_ids: encodings
                .iter()
                .map(|value| value.get_ids().to_vec())
                .collect(),
            type_ids: encodings
                .iter()
                .map(|value| value.get_type_ids().to_vec())
                .collect(),
            attention_mask: encodings
                .iter()
                .map(|value| value.get_attention_mask().to_vec())
                .collect(),
        })
    }
}
