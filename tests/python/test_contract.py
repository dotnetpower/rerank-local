from __future__ import annotations

import importlib

import pytest


def test_module_metadata() -> None:
    module = importlib.import_module("rerank_local")
    assert module.__version__ == "0.1.0"
    assert isinstance(module.CUDA_COMPILED, bool)
    assert hasattr(module, "Reranker")


def test_constructor_rejects_missing_model_directory() -> None:
    module = importlib.import_module("rerank_local")
    with pytest.raises(ValueError, match="invalid model directory"):
        module.Reranker("/definitely/missing/rerank-local-model", device="cpu")
