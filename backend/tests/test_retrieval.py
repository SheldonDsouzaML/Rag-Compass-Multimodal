from rag_compass.embeddings import FakeEmbedder
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion


def make_chunk(chunk_id: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": "d1",
        "filename": "ml.pdf",
        "page_number": 1,
        "text": text,
        "embedding": FakeEmbedder().embed([text])[0].tolist(),
    }


def test_rrf_combines_ranked_lists():
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]


def test_hybrid_retrieval_returns_grounded_chunks():
    chunks = [
        make_chunk(
            "c1",
            "Gradient descent updates model parameters using gradients.",
        ),
        make_chunk(
            "c2",
            "Convolutional neural networks use convolutional filters.",
        ),
    ]
    results, stats = HybridRetriever(FakeEmbedder()).search("gradient descent", chunks, top_k=1)
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["page_number"] == 1
    assert stats["dense_candidates"] == 2


def test_candidate_limit_ranks_the_whole_corpus_not_only_first_chunks():
    chunks = [
        make_chunk("c1", "unrelated information about astronomy"),
        make_chunk("c2", "unrelated information about cooking"),
        make_chunk("c3", "quartz is a crystalline mineral"),
    ]
    results, stats = HybridRetriever(FakeEmbedder()).search(
        "quartz",
        chunks,
        top_k=1,
        candidate_limit=1,
    )
    assert results[0]["chunk_id"] == "c3"
    assert stats["lexical_candidates"] == 1
    assert stats["dense_candidates"] == 1


def test_empty_retrieval_is_safe():
    results, stats = HybridRetriever(FakeEmbedder()).search("question", [], top_k=3)
    assert results == []
    assert stats["lexical_candidates"] == 0
