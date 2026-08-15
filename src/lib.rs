//! Local FP32 CrossEncoder reranking via Candle and PyO3.
//! No PyTorch, LibTorch, tch-rs, ONNX, downloads, or network access.

mod config;
mod errors;
mod model;
mod paths;
mod py_api;
mod tokenizer;

pub use errors::{RerankError, Result};
pub use model::{DeviceRequest, RerankRuntime};

use py_api::Reranker;
use pyo3::prelude::*;
use pyo3::types::PyModule;

#[pymodule]
fn rerank_local(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Reranker>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("CUDA_COMPILED", cfg!(feature = "cuda"))?;
    Ok(())
}
