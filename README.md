# rerank-local

Narrow FP32 CrossEncoder reranking runtime implemented in Rust with Candle and
exposed to Python through PyO3.

## Contract

- Local model directories only; no network or automatic downloads.
- CPU is mandatory. CUDA is an optional Cargo feature.
- FP32 only. No PyTorch, LibTorch, `tch-rs`, ONNX, or ONNX Runtime fallback.
- Input is one query plus an ordered list of documents.
- Output is an order-preserving list of raw relevance logits, matching the
  model's declared SentenceTransformers `Identity` activation.
- The first supported profile is `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Unknown architectures and incompatible dimensions fail before inference.

```python
from rerank_local import Reranker

model = Reranker("/models/ms-marco-MiniLM-L-6-v2", device="cpu")
single = model.score("best pet clinic", "veterinary hospital")
scores = model.score_batch("best pet clinic", ["veterinary hospital", "pizza shop"])
ranked = model.rank(
    "best pet clinic",
    ["veterinary hospital", "pizza shop"],
    max_batch_size=64,
)
```

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
python -m venv .venv
.venv/bin/pip install maturin pytest
.venv/bin/maturin develop
.venv/bin/pytest
```

Real-model and development-only Torch parity checks are explicit and never run
as silent CI skips:

```bash
RERANK_LOCAL_MODEL_DIR=/models/ms-marco-MiniLM-L-6-v2 \
    cargo test --test model_integration -- --ignored
python scripts/parity_oracle.py /models/ms-marco-MiniLM-L-6-v2
```

Model weights and caches are intentionally not part of the repository.
