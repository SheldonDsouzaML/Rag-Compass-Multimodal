#!/usr/bin/env python3
"""Evaluate hybrid retrieval against a JSONL set of labelled chunk IDs.

Run from the backend directory:
    python scripts/evaluate_retrieval.py --dataset evaluation/my_queries.jsonl
"""

import argparse
import json
from pathlib import Path

from rag_compass.embeddings import FastEmbedder
from rag_compass.evaluation import mean_metrics, retrieval_metrics
from rag_compass.retrieval import HybridRetriever
from rag_compass.storage import SQLiteStore


def load_records(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(record.get("question"), str) or not record["question"].strip():
            raise ValueError(f"Line {line_number} must contain a non-empty question.")
        relevant_ids = record.get("relevant_chunk_ids")
        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(f"Line {line_number} must contain relevant_chunk_ids.")
        records.append(record)
    if not records:
        raise ValueError("The evaluation dataset contains no records.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--database", type=Path, default=Path("data/rag_compass.sqlite3"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least one")

    records = load_records(args.dataset)
    store = SQLiteStore(args.database)
    retriever = HybridRetriever(FastEmbedder(args.embedding_model))
    metric_rows = []
    for record in records:
        chunks = store.get_chunks(record.get("document_ids"))
        results, _ = retriever.search(
            record["question"],
            chunks,
            top_k=args.top_k,
            candidate_limit=max(100, args.top_k),
        )
        metric_rows.append(
            retrieval_metrics(
                [item["chunk_id"] for item in results],
                record["relevant_chunk_ids"],
                k=args.top_k,
            )
        )

    report = {
        "dataset": str(args.dataset),
        "database": str(args.database),
        "queries_evaluated": len(metric_rows),
        "top_k": args.top_k,
        "metrics": mean_metrics(metric_rows),
        "per_query": metric_rows,
        "note": (
            "Results are local measurements; record corpus, model, "
            "and commit with this report."
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
