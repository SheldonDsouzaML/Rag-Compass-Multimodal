"""Embedding interfaces and a lazy FastEmbed implementation."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class EmbeddingUnavailable(RuntimeError):
    """Raised when the configured embedding provider cannot be loaded."""


class FastEmbedder:
    """CPU-friendly ONNX embeddings; model weights download on first use."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise EmbeddingUnavailable(
                    'Install local embedding support with: pip install -e ".[local]"'
                ) from exc
            try:
                self._model = TextEmbedding(model_name=self.model_name)
            except Exception as exc:
                raise EmbeddingUnavailable(
                    f"Could not load embedding model {self.model_name!r}: {exc}"
                ) from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = list(self._load().embed(list(texts)))
        return np.asarray(vectors, dtype=np.float32)


class FakeEmbedder:
    """Deterministic test embedder; not suitable for production retrieval."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            vector = np.zeros(64, dtype=np.float32)
            for token in text.lower().split():
                vector[sum(token.encode("utf-8")) % len(vector)] += 1.0
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.vstack(vectors) if vectors else np.empty((0, 64), dtype=np.float32)
