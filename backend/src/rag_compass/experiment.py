"""Paired M1-vs-M2 retrieval experiments on identical labelled queries."""

from time import perf_counter
from typing import Any

from rag_compass.evaluation import mean_metrics, retrieval_metrics
from rag_compass.query_planning import AdaptiveQueryPlanner
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion
from rag_compass.storage import SQLiteStore


def evaluate_paired_query(
    record: dict[str, Any],
    store: SQLiteStore,
    retriever: HybridRetriever,
    planner: AdaptiveQueryPlanner,
    top_k: int = 5,
    candidate_limit: int = 100,
) -> dict[str, Any]:
    """Evaluate baseline and adaptive retrieval on the same query/corpus."""
    chunks = store.get_chunks(record.get("document_ids"))
    relevant_ids = record["relevant_chunk_ids"]
    question = record["question"]

    started = perf_counter()
    baseline_results, baseline_stats = retriever.search(
        question, chunks, top_k=candidate_limit, candidate_limit=candidate_limit
    )
    baseline_seconds = perf_counter() - started
    baseline_metrics = retrieval_metrics(
        [item["chunk_id"] for item in baseline_results], relevant_ids, k=top_k
    )

    plan = planner.plan(question, len({item["document_id"] for item in chunks}))
    started = perf_counter()
    ranked_lists = []
    adaptive_stats = []
    for planned_query in plan.queries:
        results, stats = retriever.search(
            planned_query, chunks, top_k=candidate_limit, candidate_limit=candidate_limit
        )
        ranked_lists.append([item["chunk_id"] for item in results])
        adaptive_stats.append(stats)
    fused_scores = reciprocal_rank_fusion(ranked_lists)
    adaptive_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
    adaptive_seconds = perf_counter() - started
    adaptive_metrics = retrieval_metrics(adaptive_ids, relevant_ids, k=top_k)

    return {
        "question": question,
        "document_ids": record.get("document_ids"),
        "gold_scope": record.get("gold_scope"),
        "gold_complexity": record.get("gold_complexity"),
        "plan": plan.as_trace(),
        "baseline": {
            "metrics": baseline_metrics,
            "latency_seconds": baseline_seconds,
            "retrieval_calls": 1 if chunks else 0,
            "retrieved_chunk_ids": [item["chunk_id"] for item in baseline_results],
            "retrieval_stats": baseline_stats,
        },
        "adaptive": {
            "metrics": adaptive_metrics,
            "latency_seconds": adaptive_seconds,
            "retrieval_calls": len(plan.queries) if chunks else 0,
            "retrieved_chunk_ids": adaptive_ids,
            "retrieval_stats": {
                "lexical_candidates": max(
                    (item["lexical_candidates"] for item in adaptive_stats), default=0
                ),
                "dense_candidates": max(
                    (item["dense_candidates"] for item in adaptive_stats), default=0
                ),
            },
        },
        "metric_delta": {
            key: adaptive_metrics[key] - baseline_metrics[key]
            for key in baseline_metrics
        },
    }


def summarize_paired_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("At least one paired result is required.")
    baseline = mean_metrics([row["baseline"]["metrics"] for row in rows])
    adaptive = mean_metrics([row["adaptive"]["metrics"] for row in rows])
    deltas = mean_metrics([row["metric_delta"] for row in rows])
    summary: dict[str, Any] = {
        "queries_evaluated": len(rows),
        "baseline_macro_metrics": baseline,
        "adaptive_macro_metrics": adaptive,
        "mean_metric_delta": deltas,
        "mean_baseline_latency_seconds": sum(
            row["baseline"]["latency_seconds"] for row in rows
        ) / len(rows),
        "mean_adaptive_latency_seconds": sum(
            row["adaptive"]["latency_seconds"] for row in rows
        ) / len(rows),
        "mean_baseline_retrieval_calls": sum(
            row["baseline"]["retrieval_calls"] for row in rows
        ) / len(rows),
        "mean_adaptive_retrieval_calls": sum(
            row["adaptive"]["retrieval_calls"] for row in rows
        ) / len(rows),
    }
    for label, field in (("scope", "gold_scope"), ("complexity", "gold_complexity")):
        allowed = (
            {"single_document", "multi_document"}
            if label == "scope"
            else {"single_hop", "multi_hop"}
        )
        labelled = [row for row in rows if row[field] in allowed]
        if labelled:
            key = "query_scope" if label == "scope" else "query_complexity"
            summary[f"{label}_classification_accuracy"] = sum(
                row["plan"][key] == row[field] for row in labelled
            ) / len(labelled)
            summary[f"{label}_labelled_queries"] = len(labelled)
    return summary
