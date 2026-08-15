# Scope

`rerank-local` owns local pair tokenization, FP32 BERT sequence-classification
inference, model-declared score activation, and deterministic ranking.

It does not own document retrieval, embedding search, model downloads, business
thresholds, training, or benchmark-specific labels. Dense text embeddings stay
in `e5-local`; retrieval and fallback policy stay in the consumer.

Supported in 0.1.0:

- `cross-encoder/ms-marco-MiniLM-L-6-v2`

Out of scope until a measured consumer requires them:

- generative reranking
- sparse retrieval
- training or fine-tuning
- non-BERT model families
