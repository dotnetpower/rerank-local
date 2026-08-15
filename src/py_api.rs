use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::RerankError;
use crate::model::{DeviceRequest, RerankRuntime, ABSOLUTE_BATCH_CAP, DEFAULT_BATCH_CAP};

#[pyclass(module = "rerank_local")]
pub struct Reranker {
    runtime: Arc<RerankRuntime>,
}

#[pymethods]
impl Reranker {
    #[new]
    #[pyo3(signature = (model_dir, device="auto"))]
    fn new(py: Python<'_>, model_dir: String, device: &str) -> PyResult<Self> {
        let request = DeviceRequest::parse(device).map_err(py_error)?;
        // Loading and inference own no Python references, so other Python
        // threads can continue while Candle performs native work.
        let runtime = py
            .allow_threads(move || RerankRuntime::load(&model_dir, request))
            .map_err(py_error)?;
        Ok(Self {
            runtime: Arc::new(runtime),
        })
    }

    fn score(&self, py: Python<'_>, query: String, document: String) -> PyResult<f32> {
        let runtime = Arc::clone(&self.runtime);
        let mut values = py
            .allow_threads(move || runtime.score(&query, &[document]))
            .map_err(py_error)?;
        values
            .pop()
            .ok_or_else(|| PyRuntimeError::new_err("reranker produced no score"))
    }

    #[pyo3(signature = (query, documents, max_batch_size=None))]
    fn score_batch(
        &self,
        py: Python<'_>,
        query: String,
        documents: Vec<String>,
        max_batch_size: Option<usize>,
    ) -> PyResult<Vec<f32>> {
        enforce_cap(documents.len(), max_batch_size)?;
        let runtime = Arc::clone(&self.runtime);
        // All Python-owned values were copied into Rust before releasing the GIL.
        py.allow_threads(move || runtime.score(&query, &documents))
            .map_err(py_error)
    }

    #[pyo3(signature = (query, documents, max_batch_size=None))]
    fn rank(
        &self,
        py: Python<'_>,
        query: String,
        documents: Vec<String>,
        max_batch_size: Option<usize>,
    ) -> PyResult<Vec<(usize, String, f32)>> {
        enforce_cap(documents.len(), max_batch_size)?;
        let docs_for_output = documents.clone();
        let runtime = Arc::clone(&self.runtime);
        let ranked = py
            .allow_threads(move || runtime.rank(&query, &documents))
            .map_err(py_error)?;
        Ok(ranked
            .into_iter()
            .map(|(index, score)| (index, docs_for_output[index].clone(), score))
            .collect())
    }

    #[getter]
    fn profile(&self) -> &'static str {
        self.runtime.profile()
    }

    #[getter]
    fn device(&self) -> &'static str {
        self.runtime.device_name()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        "float32"
    }

    #[getter]
    fn model_dir(&self) -> String {
        self.runtime.model_dir()
    }
}

fn enforce_cap(length: usize, requested: Option<usize>) -> PyResult<()> {
    let cap = requested
        .unwrap_or(DEFAULT_BATCH_CAP)
        .clamp(1, ABSOLUTE_BATCH_CAP);
    if length > cap {
        Err(PyValueError::new_err(format!(
            "document batch of {length} exceeds effective cap {cap}"
        )))
    } else {
        Ok(())
    }
}

fn py_error(error: RerankError) -> PyErr {
    match error {
        RerankError::InvalidInput(_)
        | RerankError::InvalidDevice(_)
        | RerankError::UnsupportedModel(_)
        | RerankError::Config(_)
        | RerankError::ModelDirectory(_)
        | RerankError::ModelFile(_) => PyValueError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}
