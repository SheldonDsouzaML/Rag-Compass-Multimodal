# Development Roadmap

## M0 — Research foundation and specification
**Status:** Documentation initialized.

Deliverables: scope, research questions, hypotheses, proposed contributions, architecture, dataset/evaluation plan, related-work plan, ADRs.

Exit criteria: assumptions documented, candidate datasets/licences reviewed, first implementation spike selected.

## M1 — Conventional text RAG baseline
- PDF ingestion and text extraction.
- Chunking and metadata.
- Lexical and dense retrieval.
- Basic reranking.
- Grounded answer generation with page citations.
- Reproducible evaluation harness.

Exit: end-to-end flow on a small sample, tests pass, baseline metrics reproducible from a documented command.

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
