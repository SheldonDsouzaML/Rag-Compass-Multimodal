# RAG-Compass Multimodal

**Adaptive Retrieval, Reasoning & Evidence Intelligence**

RAG-Compass is a local-first research assistant for querying PDF libraries. It combines a FastAPI backend, React workspace, layout-aware PDF ingestion, hybrid retrieval, adaptive query planning, source-linked evidence and optional local/cloud generation.

## Research foundation: PreQRAG

The adaptive query-preprocessing stage is inspired by Martinez, Riano & Fang (2025), *PreQRAG – Classify and Rewrite for Enhanced RAG* (arXiv:2506.17493; SIGIR 2025 LiveRAG Challenge). It classifies the information need as single-document or multi-document (using the configured model, with a deterministic heuristic fallback), rewrites single-document questions and decomposes multi-document questions into focused sub-questions. The original question is retained, query count is bounded, retrieval is run per query and results are fused with Reciprocal Rank Fusion (RRF). Deterministic planning is the fallback when a model provider is absent or fails.

This is a focused implementation inspired by the paper, not a reproduction of its full system or reported results. No performance improvement is claimed without controlled evaluation on a manually reviewed benchmark.

## Run the application

Requirements: Docker with Compose, or Python 3.11+ and Node 20+ for local development.

    docker compose up --build

- Web app: http://localhost:3000
- API: http://localhost:8000
- API docs: http://localhost:8000/docs

For local development, install backend and frontend dependencies as described in backend/README.md.

## Current capabilities

- Upload, list, select and delete PDF documents.
- Page-aware text extraction, table extraction and embedded raster figure extraction.
- Optional vision-model descriptions for figures through an OpenAI-compatible vision endpoint.
- Optional Tesseract OCR for embedded figure text.
- Figure assets persisted locally and previewed in the web interface.
- CPU-friendly FastEmbed text embeddings and hybrid BM25 + dense retrieval.
- PreQRAG-inspired model-assisted query rewrite/decomposition and deterministic fallback.
- RRF across planned queries, page-linked evidence and retrieval trace.
- Optional Ollama or OpenAI-compatible answer generation; evidence-only fallback by default.
- Docker Compose deployment, CI backend tests/lint, frontend production build, container builds and a real CPU embedding-model smoke test.

## Multimodal scope and honest limitations

The ingestion pipeline indexes text, extracted tables and raster figures. Figure evidence is represented by a model-generated description when a compatible vision model is configured, otherwise OCR text where available, plus the original stored image asset. If neither is available, the figure remains visible as an image evidence item but has only a generic retrieval description.

This version uses text embeddings over extracted text, table content and figure descriptions. It does not yet implement a native shared image-text embedding space such as CLIP, full page-layout graph reasoning, vector-graphic chart reconstruction, robust OCR for all scanned PDFs, or automated claim-level citation entailment. Evidence sufficiency is not yet calibrated. SQLite and in-memory retrieval target small local libraries. Authentication and multi-user isolation are not included; do not expose the service publicly.

## Vision configuration

Set an OpenAI-compatible vision endpoint and model in the local .env file:

    OPENAI_COMPATIBLE_BASE_URL=https://your-provider.example/v1
    OPENAI_COMPATIBLE_API_KEY=your-secret
    VISION_MODEL=your-vision-capable-model

The model must accept image input in chat-completions requests. For OCR fallback, install the optional Python OCR extra and the Tesseract system binary.

## Evaluation policy

Unit tests and CI establish software correctness only. Retrieval quality claims require a representative, manually labelled dataset and paired baseline-versus-adaptive runs with documented model versions and compute budgets.

## Research citation

Martinez, D., Riano, C., & Fang, H. (2025). *PreQRAG – Classify and Rewrite for Enhanced RAG*. SIGIR 2025 LiveRAG Challenge. https://arxiv.org/abs/2506.17493
