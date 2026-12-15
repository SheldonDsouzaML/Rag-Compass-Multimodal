# RAG-Compass Multimodal

**Adaptive Retrieval, Reasoning & Evidence Intelligence**

RAG-Compass is a research assistant for querying PDF research libraries with traceable source passages. The current runnable product includes a FastAPI backend, a React workspace, PDF text indexing, hybrid BM25 + dense retrieval, Reciprocal Rank Fusion, optional local/cloud-compatible generation, and Docker Compose deployment.

## Research foundation: PreQRAG

The adaptive query-preprocessing stage is inspired by Martinez, Riano & Fang (2025), *PreQRAG – Classify and Rewrite for Enhanced RAG* (arXiv:2506.17493; SIGIR 2025 LiveRAG Challenge). It follows the paper's central pattern: classify a question by single- versus multi-document scope, rewrite single-document questions for retrieval, and decompose multi-document questions into focused sub-questions. The original question is retained, query count is bounded, retrieval is performed for each variant, and results are fused with RRF. If no LLM provider is configured or rewriting fails, a deterministic fallback keeps retrieval available.

This is a focused implementation inspired by the paper, not a claim to reproduce its full system or results. No performance improvement is claimed until a controlled evaluation is run on a reviewed benchmark.

## Run the application

Requirements: Docker with Compose, or Python 3.11+ and Node 20+ for local development.

\`\`\`bash
docker compose up --build
\`\`\`

- Web app: http://localhost:3000
- API: http://localhost:8000
- API docs: http://localhost:8000/docs

For local development, install \`backend[local,dev]\` and \`frontend\` dependencies, then run the FastAPI and Vite development servers. See [backend setup](backend/README.md).

## Current capabilities

- Upload, index, list, select and delete PDF documents.
- Page-aware text extraction and overlapping chunking.
- CPU-friendly FastEmbed embeddings with hybrid lexical/dense retrieval.
- PreQRAG-inspired model-assisted rewrite/decomposition with deterministic fallback.
- Reciprocal Rank Fusion across planned queries.
- Evidence cards, page references and inspectable retrieval trace in the React UI.
- Evidence-only fallback when no answer-generation model is configured.
- Docker Compose deployment and CI checks for backend tests/lint and frontend build.

## Known limitations — not yet a full multimodal system

The current ingestion pipeline indexes PDF text only. OCR for scanned pages, visual/figure retrieval, table/chart extraction, multimodal embeddings, relationship-preserving evidence fusion, claim-level citation verification, evidence sufficiency checks and iterative retrieval are not implemented yet. The UI currently supports PDF documents and text evidence. SQLite and in-memory retrieval target small local libraries. Authentication and multi-user isolation are not included.

## Evaluation policy

Retrieval evaluation scripts and unit tests are provided. A measured claim about model or retrieval performance requires a representative, manually labelled dataset and paired baseline-versus-adaptive runs under documented compute budgets. CI passing does not imply model quality or benchmark performance.

## Research citation

Martinez, D., Riano, C., & Fang, H. (2025). *PreQRAG – Classify and Rewrite for Enhanced RAG*. SIGIR 2025 LiveRAG Challenge. https://arxiv.org/abs/2506.17493
