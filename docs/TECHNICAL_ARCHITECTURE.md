# Technical Architecture

**Status:** Proposed architecture, subject to validation through implementation spikes.

## 1. System components

### 1.1 Client
React + TypeScript application:
- Upload and manage documents.
- Submit questions and display streamed responses.
- Show retrieved evidence, source references, and page locations.
- Display relevant images, tables, and charts.
- Provide local/cloud provider settings without exposing credentials.

### 1.2 API/application layer
FastAPI:
- Request validation and authentication.
- Document and workspace APIs.
- Query orchestration.
- Job state and error reporting.
- Provider configuration and health checks.

### 1.3 Ingestion pipeline
Candidate: Docling for layout-aware parsing, with OCR fallback for scanned content. Extract document metadata, text blocks/headings, image/figure regions, tables, chart/plot regions, page number, bounding box, reading order, and parent/child relationships.

Preserve original assets and extraction provenance. A generated caption must never replace the source image.

### 1.4 Canonical element model

Each element should have:
- element_id (stable within document version);
- document_id and document_version;
- page_number (1-based);
- modality (text, image, table, chart);
- content or asset reference;
- bounding_box (coordinate convention documented);
- extraction_method and extraction_version;
- text/visual embedding references;
- relationships to other elements;
- optional structured content.

Every displayed evidence item must resolve to an original document and location.

### 1.5 Indexing
Maintain specialized retrieval representations:
- lexical index for text and extracted captions/metadata;
- dense text vector index;
- visual/page vector index;
- structured table representation;
- chart description and extracted data representation;
- metadata and relationship store.

Candidates: Qdrant for vectors, PostgreSQL for metadata, object storage for originals and extracted assets. Begin with a lightweight BM25 implementation before deciding whether a separate search service is warranted.

### 1.6 Query planner
Inputs: question, permitted conversation context, workspace/document scope, available modalities.

Outputs: validated retrieval plan:
- question type;
- sub-questions;
- required modalities;
- query variants;
- retrieval channels;
- per-channel candidate limits;
- fusion/reranking strategy;
- stopping and retry budget.

Start with rules and structured LLM outputs. Plans must be inspectable and versioned. Explore a learned classifier only after labelled data exists.

### 1.7 Retrieval and fusion
- lexical retrieval (BM25);
- dense text retrieval;
- image/page retrieval (evaluate ColPali and SigLIP-like options);
- table retrieval;
- chart retrieval;
- candidate deduplication;
- reciprocal rank fusion baseline;
- reranking;
- bounded relationship expansion.

Do not assume scores from different embedding spaces are directly comparable. Use rank fusion unless calibrated score fusion is justified experimentally.

### 1.8 Evidence evaluator
Evaluate required sub-question coverage, modality coverage, relevance, provenance, redundancy, contradictions, and support for proposed answer claims.

If evidence is insufficient, allow a bounded retrieval retry. Configure maximum retries and candidate budgets. If support remains insufficient, abstain or provide a qualified partial answer.

### 1.9 Generation and verification
Use an LLM/VLM adapter to produce structured output:
- answer text;
- claims;
- evidence references per claim;
- uncertainty/limitations;
- abstention status.

Validate references against retrieved evidence IDs. Reject references that do not resolve to retrieved elements. Distinguish direct support, partial support, contradiction, and unsupported claims.

### 1.10 Model provider interfaces
Stable interfaces for text generation, vision-language generation, text embeddings, visual embeddings, reranking, and optional OCR.

Local/cloud implementations must be swappable through configuration. Never store API keys in source control.

## 2. Query lifecycle

1. Validate request and document scope.
2. Retrieve indexed document inventory and available modalities.
3. Classify question and predict required modalities.
4. Rewrite and/or decompose if beneficial.
5. Generate an inspectable retrieval plan.
6. Execute channel-specific retrieval.
7. Fuse, deduplicate, and rerank candidates.
8. Expand related evidence elements within a budget.
9. Evaluate evidence sufficiency and conflicts.
10. Retry within a configured budget when needed.
11. Generate structured answer using evidence.
12. Verify claim citations and abstain where appropriate.
13. Return answer and provenance.
14. Record metrics and a redacted trace.

## 3. Suggested API surface (not implemented yet)

- POST /api/v1/documents
- GET /api/v1/documents
- GET /api/v1/documents/{document_id}
- DELETE /api/v1/documents/{document_id}
- POST /api/v1/documents/{document_id}/ingest
- GET /api/v1/jobs/{job_id}
- POST /api/v1/query
- POST /api/v1/query/stream
- GET /api/v1/query/{query_id}/trace
- GET /api/v1/evidence/{element_id}
- GET /api/v1/health
- GET /api/v1/providers

Exact schemas and authentication will be specified before M1 implementation.

## 4. Initial data entities

Workspace, Document, DocumentVersion, DocumentElement, ElementRelationship, IngestionJob, Query, QueryPlan, RetrievalRun, RetrievedEvidence, Answer, AnswerClaim, ClaimEvidence, EvaluationRun, ModelConfiguration.

Use explicit document versioning so re-ingestion does not silently invalidate provenance.

## 5. Operational requirements

- Bound file size, page count, and processing time.
- Treat uploaded documents as untrusted; defend against prompt injection embedded in document text.
- Keep secrets in environment variables or secret manager.
- Do not log raw document contents by default.
- Validate file types and archive contents.
- Add timeouts and bounded retries to model calls.
- Support cancellation and idempotent ingestion jobs.
- Record model, prompt, parser, index, and dataset versions.
- Isolate user workspaces and document access.
- Ensure deletion removes originals, derived assets, and index entries according to retention policy.

## 6. Initial implementation spikes

1. Docling extraction on born-digital and scanned PDFs.
2. Table and chart extraction quality.
3. Qdrant metadata and multimodal indexing pattern.
4. ColPali versus SigLIP/page-image retrieval on a small labelled set.
5. Local model feasibility under constrained VRAM.
6. Cloud provider adapter and cost/latency measurement.

Record material decisions as ADRs in `docs/decisions/`.
