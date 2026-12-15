# RAG-Compass Multimodal

**Adaptive Multimodal Retrieval, Reasoning & Evidence Intelligence**

A research-oriented, general-purpose knowledge assistant designed to retrieve and reason over text, figures, images, tables, and charts in documents. The project supports a planned local/cloud model-provider abstraction.

> **Current status: M1 — text RAG baseline implementation.** The multimodal architecture and research contributions remain proposed hypotheses, not experimentally validated claims. No performance improvements are claimed.

## Why this project?

Text-centric RAG can underuse information encoded in document layout, diagrams, tables, charts, and relationships between page elements. Fixed retrieval plans can be inefficient for questions requiring different types or amounts of evidence.

RAG-Compass investigates whether question-conditioned modality routing, adaptive query planning, relationship-preserving evidence retrieval, and evidence-sufficiency-driven iterative retrieval can improve cross-modal evidence coverage and grounded answers at an acceptable cost.

Inspired by Martinez, Riano, and Fang (2025), *PreQRAG – Classify and Rewrite for Enhanced RAG* (SIGIR 2025 LiveRAG Challenge). This project does not claim to reproduce the original competition system or its reported results.

## Current implementation: M1

The first executable milestone provides:
- FastAPI service with health, document upload/list/delete, and question-answering endpoints.
- Page-aware PDF text extraction using pypdf.
- Overlapping word-window chunking that does not cross page boundaries.
- Local SQLite persistence for document metadata, chunks, and embedding vectors.
- Hybrid BM25 + dense cosine retrieval with Reciprocal Rank Fusion.
- Optional local answer generation through Ollama or an OpenAI-compatible endpoint.
- An explicit evidence-only fallback when no generation provider is configured.
- Retrieval metric functions and a JSONL evaluation CLI for Recall@K, Precision@K, MRR, and nDCG@K.
- Unit/API tests and GitHub Actions CI.

M1 is deliberately text-only. Scanned PDFs, OCR, figures, tables, charts, Qdrant, PostgreSQL, adaptive routing, and claim-level citation verification are not implemented yet.

See [backend setup and API instructions](backend/README.md) and the [retrieval evaluation format](backend/evaluation/README.md).

## Initial multimodal scope

- Text and document structure
- Images and diagrams
- Tables
- Charts and plots

Audio and video are deferred until initial modalities have measurable, tested support.

## Planned research capabilities

1. Layout-aware ingestion with page and element provenance.
2. Question classification and modality-aware retrieval planning.
3. Query rewriting and dynamic sub-question decomposition.
4. Hybrid sparse, dense, and modality-specific retrieval.
5. Relationship-preserving evidence fusion.
6. Evidence sufficiency checks and bounded iterative retrieval.
7. Claim-level citations, verification, and abstention when evidence is insufficient.
8. Local and cloud inference through provider adapters.
9. Reproducible evaluation against conventional RAG and PreQRAG-inspired baselines.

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

## High-level target architecture

```text
React / TypeScript client
          |
      FastAPI API
          |
   Document ingestion
 text | images | tables | charts
          |
 elements + page provenance
          |
  Indexing and knowledge layer
 BM25 | text vectors | visual vectors
 metadata | element relationships
          |
     Adaptive query planner
 classification | modality routing
 rewriting | decomposition | plan
          |
     Multimodal retrieval
 fusion | deduplication | reranking
          |
      Evidence evaluation
 coverage | support | conflict
     bounded retrieval loop
          |
   Generation and verification
 claims | citations | abstention
          |
 Answer + evidence explorer
```

## Candidate technology stack

| Layer | Candidate |
|---|---|
| Runtime | Python 3.11/3.12 |
| API | FastAPI |
| Document parsing | Docling (future multimodal ingestion spike) |
| M1 PDF extraction | pypdf |
| OCR | PaddleOCR when needed |
| Text embeddings | BGE/E5 via FastEmbed |
| Visual retrieval | ColPali and/or SigLIP experiments |
| Sparse retrieval | BM25 |
| M1 persistence | SQLite |
| Future vector store | Qdrant |
| Future metadata store | PostgreSQL |
| Reranking | BGE reranker / modality-appropriate reranking |
| Frontend | React, TypeScript, Tailwind |
| Document viewer | PDF.js |
| Charts | Plotly |
| Evaluation | Custom metrics, RAGAS where applicable, human review |
| Tracking | MLflow |
| Packaging | Docker / Docker Compose |
| CI | GitHub Actions |

These are candidates, not irrevocable choices. Validate components through small technical spikes. Avoid adding tools without a concrete responsibility and test.

## Evaluation

### Baselines
- **E0:** Conventional text-only RAG.
- **E1:** PreQRAG-inspired text RAG (classification, rewrite/decomposition, hybrid retrieval, reranking).
- **E2:** Conventional multimodal RAG.
- **E3:** Adaptive multimodal retrieval without evidence verification.
- **E4:** Full RAG-Compass.

### Metrics
- Retrieval: Recall@K, Precision@K, MRR, nDCG@K.
- Evidence: required-evidence recall, modality coverage, sub-question coverage.
- Generation: correctness, completeness, faithfulness, citation precision/recall.
- Abstention: correct abstention on insufficient-evidence questions.
- Systems: ingestion time, retrieval and end-to-end latency, throughput, memory, token usage, cost.

Use controlled corpora, splits, models, prompts, and retrieval budgets where feasible. Prevent document-level train/test leakage. Use human-reviewed samples; an LLM judge alone is not ground truth.

### Candidate benchmarks
DocVQA, ChartQA, TAT-QA, ViDoRe, MMDocRAG, and UniDoc-Bench. Verify official versions, licences, terms, splits, annotations, and compute requirements before use. Do not commit benchmark contents or copyrighted source documents without permission.

### Project-specific evaluation set
Planning target: 300–500 questions over 50–100 documents. Include text-only, image-, table-, chart-dependent, cross-modal, multi-document, conflicting-evidence, and insufficient-evidence questions. Store gold answers, evidence element IDs, source pages, required modalities, and abstention expectations. This is a target, not a completed dataset.

## Milestones

| Milestone | Deliverable | Status |
|---|---|---|
| M0 | Research foundation, specification, related-work plan, architecture decisions | Initialized |
| M1 | Conventional text RAG baseline and reproducible evaluation | In progress |
| M2 | PreQRAG-inspired adaptive text retrieval baseline | Planned |
| M3 | Multimodal ingestion, extraction, metadata, indexing | Planned |
| M4 | Adaptive multimodal routing, retrieval, evidence fusion | Planned |
| M5 | Evidence sufficiency, iterative retrieval, provenance, abstention | Planned |
| M6 | Benchmarks, ablations, latency/cost analysis | Planned |
| M7 | Product UI, local/cloud deployment, CI, documentation | Planned |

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
