#!/usr/bin/env python3
"""Download and smoke-test the configured CPU text embedding model."""
import json
import numpy as np
from rag_compass.embeddings import FastEmbedder


def main() -> None:
    model_name = "BAAI/bge-small-en-v1.5"
    vectors = FastEmbedder(model_name).embed([
        "A transformer encoder produces contextual text representations.",
        "Predictive maintenance estimates equipment failure risk.",
    ])
    if vectors.shape != (2, 384):
        raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise RuntimeError("Embedding model returned non-finite values.")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 0):
        raise RuntimeError("Embedding model returned a zero vector.")
    print(json.dumps({
        "model": model_name,
        "shape": list(vectors.shape),
        "norms": norms.tolist(),
        "status": "passed",
    }, indent=2))


if __name__ == "__main__":
    main()
