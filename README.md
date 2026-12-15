# RAG-Compass Multimodal

**Adaptive Multimodal Retrieval, Reasoning & Evidence Intelligence**

A research-oriented, general-purpose knowledge assistant designed to retrieve and reason over text, figures, images, tables, and charts in documents. The project supports a planned local/cloud model-provider abstraction.

> **Current status: M1 baseline implemented; M2 adaptive text retrieval initial slice committed.** Multimodal capabilities and research contributions remain proposed hypotheses, not experimentally validated claims. No performance improvements are claimed.

## Why this project?

Text-centric RAG can underuse information encoded in document layout, diagrams, tables, charts, and relationships between page elements. Fixed retrieval plans can be inefficient for questions requiring different types or amounts of evidence.

RAG-Compass investigates whether question-conditioned modality routing, adaptive query planning, relationship-preserving evidence retrieval, and evidence-sufficiency-driven iterative retrieval can improve cross-modal evidence coverage and grounded answers at an acceptable cost.

Inspired by Martinez, Riano, and Fang (2025), *PreQRAG – Classify and Rewrite for Enhanced RAG* (SIGIR 2025 LiveRAG Challenge). This project does not claim to reproduce the original competition system or its reported results.

## Current implementation

M1 provides a FastAPI service, page-aware PDF text extraction, overlapping page-bounded chunks, SQLite persistence, hybrid BM25 + dense cosine retrieval with Reciprocal Rank Fusion, optional Ollama/OpenAI-compatible generation, evidence-only fallback, retrieval metrics, and a JSONL evaluation CLI.

The first M2 slice adds deterministic query planning: single/multi-document scope, single-/multi-hop heuristics, bounded keyword/sub-query variants, multi-query retrieval, and RRF fusion. The plan and retrieval-call count are exposed in the API's `retrieval_trace`.

See [backend setup and API instructions](backend/README.md), [retrieval evaluation format](backend/evaluation/README.md), and [development roadmap](docs/ROADMAP.md).

## What is not implemented yet

The system remains text-only. Scanned-PDF OCR, image/figure retrieval, tables, charts, learned or LLM-based routing, reranking, claim-level citation validation, multimodal fusion, front-end UI, and deployment hardening remain future work. No measured evidence currently demonstrates that M2 improves retrieval quality over M1.

## Research questions

- **RQ1:** Does question-aware modality routing improve retrieval efficiency without sacrificing answer quality?
- **RQ2:** Does dynamic decomposition improve retrieval for multi-page and cross-modal questions?
- **RQ3:** Does text, image, table, and chart retrieval improve answer completeness and correctness?
- **RQ4:** Can evidence sufficiency checks and iterative retrieval reduce unsupported or incomplete answers?
- **RQ5:** What trade-offs exist between quality, latency, and inference cost?
- **RQ6:** Does preserving layout and relationships between page elements improve multimodal QA?

## Proposed contributions (to be validated)

- Question-conditioned modality routing.
- Adaptive query planning: rewrite, decompose, parallel retrieve, or iterate.
- Relationship-preserving evidence representation linking prose, figures, tables, and charts.
- Evidence-sufficiency-driven retrieval with bounded retries and abstention.
- Claim-to-evidence provenance with document, page, element, and location references.

These are proposed system contributions, not assertions of global novelty. A current related-work review is required before making novelty claims.

## Evaluation

Retrieval metrics include Recall@K, Precision@K, MRR, and nDCG@K. The current evaluation CLI measures the M1 single-query retriever. M2 needs a paired evaluation harness and manually reviewed question/evidence labels before any quality comparison is claimed. Candidate public datasets include DocVQA, ChartQA, TAT-QA, ViDoRe, MMDocRAG, and UniDoc-Bench; verify official versions, licences, terms, splits, annotations, and compute requirements before use.

## Development principles

- Evidence and provenance are first-class data.
- Retrieval plans must be inspectable and reproducible.
- Bound iterative retrieval to prevent runaway cost and latency.
- Never invent page numbers, figure IDs, or evidence locations.
- Never claim improvements before measuring them.
- Keep local and cloud providers behind stable interfaces.
- Treat uploaded documents as untrusted input; defend against prompt injection.
- Do not log secrets or raw sensitive content by default.
- Test each module and integration before expanding scope.

## Research foundation

Martinez, D., Riano, C., & Fang, H. (2025). *PreQRAG – Classify and Rewrite for Enhanced RAG*. SIGIR 2025 LiveRAG Challenge paper. arXiv:2506.17493.

## License

A project licence will be selected before the first public software release. Until then, repository contents are not expressly granted an open-source licence.
