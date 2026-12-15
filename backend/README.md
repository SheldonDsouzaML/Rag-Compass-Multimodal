# Backend — Adaptive Multimodal RAG API

## Installation

Python 3.11 or 3.12 is required. Install from the repository root:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -e "./backend[local,dev]"

The default text embedding model is BAAI/bge-small-en-v1.5 via FastEmbed and ONNX Runtime. The first embedding call downloads model weights. Optional OCR support: install the OCR extra and the Tesseract system binary.

    pip install -e "./backend[local,dev,ocr]"

## Run locally

    uvicorn rag_compass.main:app --app-dir backend/src --reload

API docs: http://127.0.0.1:8000/docs

## Provider configuration

Generation and query preprocessing can use Ollama or an OpenAI-compatible chat endpoint. Figure descriptions can use an OpenAI-compatible vision model.

    GENERATION_PROVIDER=openai-compatible
    OPENAI_COMPATIBLE_BASE_URL=https://your-provider.example/v1
    OPENAI_COMPATIBLE_API_KEY=your-secret
    GENERATION_MODEL=your-chat-model
    VISION_MODEL=your-vision-capable-model

The vision model must accept image inputs in chat-completions requests. Keep secrets in a local untracked .env file. Without a vision model, embedded images are OCR'd when Tesseract is installed; otherwise the image remains stored and inspectable but its retrieval description is generic.

## Ingestion and retrieval

PyMuPDF extracts page text and embedded raster images. pdfplumber extracts tables as row-preserving text. Figure assets are persisted under the configured data directory. A configured vision model describes figures; otherwise Tesseract OCR is attempted. Text, tables and descriptions are embedded with the text embedder and retrieved with hybrid BM25 plus dense similarity.

The PreQRAG-inspired planner first classifies the question's information need as single- versus multi-document using the configured model. A deterministic heuristic fallback is used when no classifier is configured or the provider fails. It then rewrites or decomposes queries, retains the original question, bounds query variants and fuses results with Reciprocal Rank Fusion. This is an implementation inspired by the paper, not a reproduction of the complete competition system.

## API quick start

    curl -X POST http://127.0.0.1:8000/api/v1/documents -F "file=@./sample.pdf"
    curl http://127.0.0.1:8000/api/v1/documents
    curl -X POST http://127.0.0.1:8000/api/v1/query -H "Content-Type: application/json" -d '{"question":"Compare the methods used across two papers","top_k":5}'

## Docker

From the repository root run docker compose up --build. Open the UI at http://localhost:3000 and API docs at http://localhost:8000/docs. Compose defaults to evidence-only generation and no vision model. Set provider environment variables to enable generated answers, query rewriting and figure descriptions.

## Evaluation and limitations

CI tests establish software correctness, not model quality. Retrieval quality claims require manually labelled relevance data and paired baseline-versus-adaptive runs. This version uses text embeddings for figure descriptions rather than native shared image-text embeddings. Scanned-page OCR, vector-graphic reconstruction, graph-based layout reasoning, calibrated evidence sufficiency and claim-level citation entailment remain future work. SQLite and in-memory retrieval target small local corpora. Authentication and tenant isolation are not included.
