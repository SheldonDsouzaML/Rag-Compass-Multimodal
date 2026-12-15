import numpy as np

from rag_compass.embeddings import FakeEmbedder
from rag_compass.experiment import evaluate_paired_query, summarize_paired_results
from rag_compass.query_planning import AdaptiveQueryPlanner
from rag_compass.retrieval import HybridRetriever
from rag_compass.storage import SQLiteStore


def add_chunk(store, embedder, document_id, chunk_id, text):
    vector = embedder.embed([text])[0].astype(float).tolist()
    store.add_document(
        document_id=document_id,
        filename=f"{document_id}.pdf",
        page_count=1,
        chunks=[{
            "chunk_id": chunk_id,
            "page_number": 1,
            "chunk_index": 0,
            "text": text,
            "embedding": vector,
        }],
    )


def test_paired_experiment_uses_same_gold_labels_and_reports_deltas(tmp_path):
    store = SQLiteStore(tmp_path / "paired.sqlite3")
    embedder = FakeEmbedder()
    add_chunk(store, embedder, "doc1", "c1", "Gradient descent optimizes model parameters.")
    add_chunk(store, embedder, "doc2", "c2", "Training data quality impacts model accuracy.")

    record = {
        "question": "Compare gradient descent and training data impact",
        "relevant_chunk_ids": ["c1", "c2"],
        "gold_scope": "multi_document",
        "gold_complexity": "multi_hop",
    }
    result = evaluate_paired_query(
        record, store, HybridRetriever(embedder), AdaptiveQueryPlanner(),
        top_k=2, candidate_limit=10,
    )

    assert result["baseline"]["retrieved_chunk_ids"]
    assert result["adaptive"]["retrieved_chunk_ids"]
    assert set(result["metric_delta"]) == set(result["baseline"]["metrics"])
    summary = summarize_paired_results([result])
    assert summary["queries_evaluated"] == 1
    assert summary["scope_classification_accuracy"] == 1.0
    assert summary["complexity_classification_accuracy"] == 1.0


def test_paired_experiment_handles_empty_selected_document_scope(tmp_path):
    store = SQLiteStore(tmp_path / "empty.sqlite3")
    embedder = FakeEmbedder()
    record = {
        "question": "What is retrieval augmented generation?",
        "document_ids": [],
        "relevant_chunk_ids": ["gold"],
    }
    result = evaluate_paired_query(
        record, store, HybridRetriever(embedder), AdaptiveQueryPlanner(),
        top_k=3, candidate_limit=10,
    )
    assert result["baseline"]["retrieved_chunk_ids"] == []
    assert result["adaptive"]["retrieved_chunk_ids"] == []
    assert result["baseline"]["metrics"]["recall@3"] == 0.0
