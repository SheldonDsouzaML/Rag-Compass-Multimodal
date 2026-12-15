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
    if not np.allclose(norms, 1.0, atol=0.02):
        raise RuntimeError(f"Expected normalized embeddings; got norms {norms.tolist()}")
    print(json.dumps({
        "model": model_name,
        "shape": list(vectors.shape),
        "norms": norms.tolist(),
        "status": "passed",
    }, indent=2))


if __name__ == "__main__":
    main()
