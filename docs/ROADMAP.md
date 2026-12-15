# Development Roadmap

## M0 — Research foundation and specification
**Status:** Initialized.

Deliverables: scope, research questions, hypotheses, architecture, dataset/evaluation plan, related-work plan, ADRs.

## M1 — Conventional text RAG baseline
**Status:** Implemented in code; local model-backed smoke test and labelled evaluation still pending.

Implemented: FastAPI API, page-aware PDF text extraction, page-bounded chunking, SQLite persistence, BM25 + dense retrieval, RRF, optional generation adapters, evidence-only fallback, retrieval metric functions, JSONL evaluation CLI, unit/API tests, and CI.

Remaining: run a local FastEmbed-backed PDF upload/query smoke test; create and manually verify a labelled evaluation set; record baseline metrics and parser limitations.

## M2 — Adaptive text retrieval
**Status:** Initial rule-based planning and paired evaluation harness implemented; empirical evaluation pending.

Implemented:
- Deterministic single-/multi-document scope classification from the selected corpus.
- Conservative single-/multi-hop cue heuristic.
- Original question plus bounded keyword and conjunction-derived query variants.
- Multi-query hybrid retrieval with RRF fusion.
- Inspectable plan metadata in the API retrieval trace.
- Paired M1-vs-M2 evaluation on identical labelled queries, corpus scope, embedding model, and top-K metrics.
- Optional human-labelled scope/complexity accuracy and per-query error inspection.

Remaining:
- Run the paired experiment on a manually labelled corpus and report results with environment/commit metadata.
- Inspect planner false positives/negatives and retrieval regressions.
- Add reranking only after establishing measured baselines and selecting a reproducible model.
- Compare rewrite/decomposition ablations and latency/cost over repeated trials.

Exit criteria: inspectable plans, routing labels reviewed against a gold set, retrieval metrics compared to M1, and failure analysis documented.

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
- Project-specific dataset creation and annotation.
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

A milestone is complete only when implementation, tests, documentation, and relevant evaluation are present.
