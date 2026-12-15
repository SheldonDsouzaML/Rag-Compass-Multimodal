# Backend — M1 Text RAG Baseline

## Requirements
- Python 3.11 or 3.12
- For local semantic embeddings: CPU-capable machine; model weights download on first use.
- Optional Ollama installation/model for local answer generation.

## Install

From the repository root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e "./backend[local,dev]"
```

The default embedding model is `BAAI/bge-small-en-v1.5` via FastEmbed (ONNX Runtime). The first ingestion/query may download model weights. Set `EMBEDDING_MODEL` to change it.

## Run

```bash
uvicorn rag_compass.main:app --app-dir backend/src --reload
```

API docs: http://127.0.0.1:8000/docs

## Configure answer generation

Without a generation provider, the API returns retrieved evidence and explicitly says that no synthesized answer was generated. This avoids pretending that retrieval alone is a generated answer.

For Ollama, set:

```env
GENERATION_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=<your-installed-model>
```

For an OpenAI-compatible endpoint:

```env
GENERATION_PROVIDER=openai-compatible
OPENAI_COMPATIBLE_BASE_URL=<endpoint-base-url>
OPENAI_COMPATIBLE_API_KEY=<secret-if-required>
GENERATION_MODEL=<model-name>
```

Put settings in a local `.env` file (never commit it). The provider adapters send evidence as untrusted context and request exact evidence IDs in citations. Citation validation and claim-level verification are later milestones; do not treat generated citations as independently verified yet.

## Example API flow

Upload a PDF:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents \
  -F "file=@./sample.pdf"
```

List indexed documents:

```bash
curl http://127.0.0.1:8000/api/v1/documents
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What methodology does the paper describe?","top_k":5}'
```

## Retrieval evaluation

Prepare a JSONL file with manually verified `question`, `relevant_chunk_ids`, and optional `document_ids` fields. See [evaluation data format](evaluation/README.md).

From `backend/`, run:

```bash
python scripts/evaluate_retrieval.py --dataset evaluation/my_queries.jsonl --top-k 5
```

The script uses the configured FastEmbed model and reports Recall@K, Precision@K, MRR, and nDCG@K. These are not benchmark results until a representative, reviewed dataset has been labelled and evaluated.

## Current M1 limitations

- PDF text extraction only; scanned/image-only PDFs are rejected with a clear message.
- No OCR, visual retrieval, table extraction, or chart understanding yet.
- Local SQLite persistence; no Qdrant/PostgreSQL yet.
- Candidate retrieval currently loads indexed chunks into memory; suitable only for a small baseline corpus.
- Page citations identify the source page for a retrieved chunk; claim-level citation validation is not yet implemented.
- No authentication or multi-user isolation; do not expose this development server publicly.
