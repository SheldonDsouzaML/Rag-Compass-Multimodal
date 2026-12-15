# Backend — Adaptive RAG API

## Requirements and installation

- Python 3.11 or 3.12.
- CPU-capable machine for local embeddings; model weights download on first use.
- Optional Ollama model or OpenAI-compatible endpoint for answer generation and model-assisted query preprocessing.

From the repository root:

\`\`\`bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -e "./backend[local,dev]"
\`\`\`

The default embedding model is \`BAAI/bge-small-en-v1.5\` via FastEmbed/ONNX Runtime.

## Run locally

\`\`\`bash
uvicorn rag_compass.main:app --app-dir backend/src --reload
\`\`\`

API docs: http://127.0.0.1:8000/docs

## Model providers

With \`GENERATION_PROVIDER=none\`, the service uses an evidence-only fallback. No generated synthesis is claimed.

Ollama:

\`\`\`env
GENERATION_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=<your-installed-model>
\`\`\`

OpenAI-compatible:

\`\`\`env
GENERATION_PROVIDER=openai-compatible
OPENAI_COMPATIBLE_BASE_URL=<endpoint-base-url>
OPENAI_COMPATIBLE_API_KEY=<secret-if-required>
GENERATION_MODEL=<model-name>
\`\`\`

Place secrets in an untracked local \`.env\` file.

## PreQRAG-inspired query preprocessing

The query service classifies the selected corpus as single-document or multi-document. When an LLM provider is configured, it then:
- Rewrites a single-document question into a standalone retrieval-oriented query.
- Decomposes a multi-document question into up to three focused sub-questions.
- Preserves the original question, deduplicates variants, and caps the plan at four retrieval queries.
- Runs hybrid BM25 + dense retrieval for each query and fuses rankings with Reciprocal Rank Fusion.

The rewrite prompt requests structured JSON and explicitly forbids answering the question or inventing facts. Invalid provider output or provider errors fall back to deterministic query variants. The API exposes the selected strategy and planning reason in \`retrieval_trace\`. This is an implementation inspired by the method described in PreQRAG, not a reproduction of its full competition system.

## API quick start

\`\`\`bash
curl -X POST http://127.0.0.1:8000/api/v1/documents -F "file=@./sample.pdf"
curl http://127.0.0.1:8000/api/v1/documents
curl -X POST http://127.0.0.1:8000/api/v1/query \\
  -H "Content-Type: application/json" \\
  -d '{"question":"Compare the methods used across two papers","top_k":5}'
\`\`\`

## Docker

From the repository root:

\`\`\`bash
docker compose up --build
\`\`\`

Open the frontend at http://localhost:3000 and API docs at http://localhost:8000/docs. The first embedding request downloads the configured FastEmbed model. Docker currently starts the API with evidence-only generation; configure a model provider in the compose environment to enable generated answers and model-assisted preprocessing.

## Evaluation

Create a JSONL dataset with manually reviewed \`question\`, \`relevant_chunk_ids\`, and optional \`document_ids\`. See [evaluation data format](evaluation/README.md). The existing scripts report retrieval metrics, but meaningful performance claims require a representative, labelled corpus and paired runs. CI unit tests are software checks, not a model benchmark.

## Current limitations

- PDF text extraction only. OCR, figure/image extraction, table/chart parsing and multimodal embeddings are not implemented.
- No claim-level citation verification or automated evidence-sufficiency loop.
- SQLite and in-memory candidate retrieval are intended for a local/small-corpus prototype.
- No authentication or tenant isolation; do not expose this service publicly.
