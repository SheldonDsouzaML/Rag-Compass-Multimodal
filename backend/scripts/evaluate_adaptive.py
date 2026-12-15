#!/usr/bin/env python3
"""Run a paired M1 baseline vs M2 adaptive retrieval experiment.

Run from the backend directory:
    python scripts/evaluate_adaptive.py --dataset evaluation/my_queries.jsonl
"""

import argparse
import json
from pathlib import Path

from rag_compass.config import get_settings
from rag_compass.embeddings import FastEmbedder
from rag_compass.main import build_generator
from rag_compass.experiment import evaluate_paired_query, summarize_paired_results
from rag_compass.query_planning import AdaptiveQueryPlanner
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
        if (
            not isinstance(record.get("relevant_chunk_ids"), list)
            or not record["relevant_chunk_ids"]
            or not all(isinstance(item, str) and item for item in record["relevant_chunk_ids"])
        ):
            raise ValueError(f"Line {line_number} must contain non-empty relevant_chunk_ids.")
        for field, allowed in (
            ("gold_scope", {"single_document", "multi_document"}),
            ("gold_complexity", {"single_hop", "multi_hop"}),
        ):
            if field in record and record[field] not in allowed:
                raise ValueError(f"Line {line_number} has invalid {field}: {record[field]!r}")
        records.append(record)
    if not records:
        raise ValueError("The evaluation dataset contains no records.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--database", type=Path, default=Path("data/rag_compass.sqlite3"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-limit", type=int, default=100)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()
    if args.top_k < 1 or args.candidate_limit < 1:
        parser.error("--top-k and --candidate-limit must be at least one")

    records = load_records(args.dataset)
    store = SQLiteStore(args.database)
    retriever = HybridRetriever(FastEmbedder(args.embedding_model))
    generator = build_generator(get_settings())
    planner = AdaptiveQueryPlanner(
        rewriter=getattr(generator, "rewrite_queries", None),
        classifier=getattr(generator, "classify_scope", None),
    )
    rows = [
        evaluate_paired_query(
            record, store, retriever, planner,
            top_k=args.top_k, candidate_limit=args.candidate_limit,
        )
        for record in records
    ]
    print(json.dumps({
        "dataset": str(args.dataset),
        "database": str(args.database),
        "embedding_model": args.embedding_model,
        "top_k": args.top_k,
        "candidate_limit": args.candidate_limit,
        "planning_provider": generator.__class__.__name__,
        "summary": summarize_paired_results(rows),
        "per_query": rows,
        "interpretation": (
            "Paired local measurements, not benchmark claims. Review labels, inspect per-query "
            "failures, and repeat runs before drawing conclusions."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
