#!/usr/bin/env python3
"""Compare rerank-local logits with a development-only Transformers oracle."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rerank_local import Reranker


QUERY = "best pet clinic"
DOCUMENTS = [
    "veterinary hospital for dogs and cats",
    "pizza restaurant",
    "pet vaccination clinic",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("--max-delta", type=float, default=1e-4)
    args = parser.parse_args()

    native = Reranker(args.model_dir, device="cpu")
    actual = native.score_batch(QUERY, DOCUMENTS)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    oracle = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True
    ).eval()
    inputs = tokenizer(
        [QUERY] * len(DOCUMENTS),
        DOCUMENTS,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.inference_mode():
        expected = oracle(**inputs).logits.flatten().tolist()

    deltas = [abs(left - right) for left, right in zip(actual, expected)]
    report = {
        "actual": actual,
        "expected": expected,
        "max_abs_delta": max(deltas, default=0.0),
        "ranked_indices": [item[0] for item in native.rank(QUERY, DOCUMENTS)],
    }
    print(json.dumps(report, indent=2))
    return 0 if report["max_abs_delta"] <= args.max_delta else 1


if __name__ == "__main__":
    raise SystemExit(main())
