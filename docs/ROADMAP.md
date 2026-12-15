# Development Roadmap

## M0 — Research foundation and specification
**Status:** Initialized.

Deliverables: scope, research questions, hypotheses, proposed contributions, architecture, dataset/evaluation plan, related-work plan, ADRs.

Exit criteria: assumptions documented, candidate datasets/licences reviewed, first implementation spike selected.

## M1 — Conventional text RAG baseline
**Status:** In progress — initial implementation committed.

Implemented:
- FastAPI application and health endpoint.
- PDF text extraction with page references.
- Page-aware overlapping chunking.
- SQLite persistence for documents, chunks, and embeddings.
- Hybrid BM25 + dense cosine retrieval with Reciprocal Rank Fusion.
- Evidence response and optional Ollama/OpenAI-compatible generation adapters.
- Unit/API tests and CI workflow.

Remaining:
- Run and record local installation and end-to-end PDF smoke test.
- Add a small, redistributable evaluation fixture or documented user-supplied sample procedure.
- Add retrieval metric scripts and a reproducible baseline report.
- Review parser failure modes and operational limits.

Exit criteria: end-to-end flow on a sample PDF, tests pass, baseline metrics reproducible from a documented command, limitations documented.

## M2 — PreQRAG-inspired adaptive text baseline
- Single/multi-document routing.
- Sparse/dense rewrite variants.
- Decomposition experiments.
- Hybrid retrieval and reranking.
- Comparison against M1.

Exit: inspectable plans, routing/retrieval metrics, documented errors.

## M3 — Multimodal ingestion
- Layout-aware PDF parsing.
- Image/figure extraction.
- Table extraction.
- Chart region extraction and representation.
- Element IDs, page coordinates, relationship metadata.
- Multimodal asset storage.

Exit: supported samples parsed, provenance traceable, extraction quality manually audited.

## M4 — Adaptive multimodal retrieval
- Visual retrieval.
- Table/chart retrieval.
- Query-conditioned modality routing.
- Cross-modal candidate fusion.
- Relationship-aware evidence expansion.

Exit: initial modalities retrievable, cross-modal evidence recall measurable, fixed/adaptive plans comparable.

## M5 — Evidence intelligence
- Evidence coverage/sufficiency evaluator.
- Bounded iterative retrieval.
- Contradiction detection.
- Claim-level citations and verification.
- Abstention.

Exit: missing evidence triggers bounded retry, invalid citations rejected, insufficient-evidence cases evaluated.

## M6 — Evaluation and research experiments
- Public benchmark experiments.
- RC-CMES creation and annotation.
- Baselines and ablations.
- Local/cloud quality-cost comparison.
- Error analysis and reproducibility.

Exit: results reproducible; limitations and negative findings documented.

## M7 — Productization
- React application.
- Document viewer and evidence explorer.
- Provider configuration and secure settings.
- Authentication and workspace isolation.
- Docker deployment.
- CI/CD, observability, user/developer docs.

Exit: end-to-end product works; automated checks pass; local/cloud modes documented; release checklist complete.

## Working rule

A milestone is complete only when implementation, tests, documentation, and relevant evaluation are present. UI appearance alone is not completion.
