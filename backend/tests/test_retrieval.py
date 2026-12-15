from rag_compass.embeddings import FakeEmbedder
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion


def test_rrf_combines_ranked_lists():
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]


def test_hybrid_retrieval_returns_grounded_chunks():
    chunks = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "filename": "ml.pdf",
            "page_number": 1,
            "text": "Gradient descent updates model parameters using gradients.",
            "embedding": FakeEmbedder().embed(["gradient descent updates model parameters"])[0].tolist(),
        },
        {
            "chunk_id": "c2",
            "document_id": "d1",
            "filename": "ml.pdf",
            "page_number": 2,
            "text": "Convolutional neural networks use convolutional filters.",
            "embedding": FakeEmbedder().embed(["convolutional neural networks filters"])[0].tolist(),
        },
    ]
    results, stats = HybridRetriever(FakeEmbedder()).search("gradient descent", chunks, top_k=1)
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["page_number"] == 1
    assert stats["dense_candidates"] == 2


def test_empty_retrieval_is_safe():
    results, stats = HybridRetriever(FakeEmbedder()).search("question", [], top_k=3)
    assert results == []
    assert stats["lexical_candidates"] == 0
