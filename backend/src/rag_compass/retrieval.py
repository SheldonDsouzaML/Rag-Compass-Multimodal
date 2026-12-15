"""Hybrid BM25 and dense cosine retrieval with rank fusion."""

import re
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from rag_compass.embeddings import Embedder


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> dict[str, float]:
    """Return RRF scores keyed by item ID."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self, embedder: Embedder, rrf_k: int = 60) -> None:
        self.embedder = embedder
        self.rrf_k = rrf_k

    def search(
        self,
        question: str,
        chunks: list[dict],
        top_k: int = 5,
        candidate_limit: int = 100,
    ) -> tuple[list[dict], dict[str, int | float]]:
        if not chunks:
            return [], {"lexical_candidates": 0, "dense_candidates": 0}
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be at least one")

        # Score the full corpus, then cap each ranked candidate list. Slicing the
        # corpus before scoring would systematically ignore later-indexed documents.
        tokenized = [tokenize(item["text"]) for item in chunks]
        bm25 = BM25Okapi(tokenized)
        lexical_scores = bm25.get_scores(tokenize(question))
        lexical_order = np.argsort(lexical_scores)[::-1]
        lexical_ids = [
            chunks[int(index)]["chunk_id"]
            for index in lexical_order
            if lexical_scores[index] > 0
        ][:candidate_limit]

        query_vector = self.embedder.embed([question])[0]
        stored_vectors = np.asarray([item["embedding"] for item in chunks], dtype=np.float32)
        if stored_vectors.ndim != 2 or stored_vectors.shape[1] != query_vector.shape[0]:
            raise ValueError("Stored and query embedding dimensions do not match.")
        query_norm = np.linalg.norm(query_vector)
        vector_norms = np.linalg.norm(stored_vectors, axis=1)
        denominators = vector_norms * query_norm
        similarities = np.divide(
            stored_vectors @ query_vector,
            denominators,
            out=np.zeros_like(vector_norms),
            where=denominators > 0,
        )
        dense_order = np.argsort(similarities)[::-1]
        dense_ids = [
            chunks[int(index)]["chunk_id"] for index in dense_order[:candidate_limit]
        ]

        fused = reciprocal_rank_fusion([lexical_ids, dense_ids], k=self.rrf_k)
        by_id = {item["chunk_id"]: item for item in chunks}
        ordered_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]
        lexical_rank = {value: index + 1 for index, value in enumerate(lexical_ids)}
        dense_rank = {value: index + 1 for index, value in enumerate(dense_ids)}

        results = []
        for chunk_id in ordered_ids:
            item = by_id[chunk_id].copy()
            item["score"] = float(fused[chunk_id])
            item["lexical_rank"] = lexical_rank.get(chunk_id)
            item["dense_rank"] = dense_rank.get(chunk_id)
            results.append(item)
        return results, {
            "lexical_candidates": len(lexical_ids),
            "dense_candidates": len(dense_ids),
        }
