"""FastAPI application factory."""

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from rag_compass import __version__
from rag_compass.config import Settings, get_settings
from rag_compass.embeddings import Embedder, FastEmbedder
from rag_compass.generation import (
    EvidenceOnlyGenerator,
    OllamaGenerator,
    OpenAICompatibleGenerator,
)
from rag_compass.schemas import (
    DocumentResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from rag_compass.services import DocumentService, QueryService
from rag_compass.storage import SQLiteStore

logger = logging.getLogger(__name__)


def build_generator(settings: Settings):
    provider = settings.generation_provider.lower()
    if provider == "ollama":
        return OllamaGenerator(settings.ollama_base_url, settings.ollama_model)
    if provider in {"openai", "openai-compatible"}:
        return OpenAICompatibleGenerator(
            settings.openai_compatible_base_url,
            settings.generation_model,
            settings.openai_compatible_api_key,
        )
    return EvidenceOnlyGenerator()


def create_app(
    settings: Settings | None = None,
    store: SQLiteStore | None = None,
    embedder: Embedder | None = None,
    generator=None,
) -> FastAPI:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    store = store or SQLiteStore(settings.database_path)
    embedder = embedder or FastEmbedder(settings.embedding_model)
    generator = generator or build_generator(settings)
    document_service = DocumentService(settings, store, embedder)
    query_service = QueryService(
        store,
        embedder,
        generator,
        default_top_k=settings.retrieval_top_k,
        candidate_limit=settings.max_retrieval_candidates,
    )

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="M1 text RAG baseline with page-aware PDF ingestion and hybrid retrieval.",
    )
    app.state.store = store

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health():
        return HealthResponse(status="ok", service=settings.app_name, version=__version__)

    @app.post(
        "/api/v1/documents",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_document(file: UploadFile = File(...)):
        filename = Path(file.filename or "upload.pdf").name
        if Path(filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=415, detail="Only PDF uploads are supported in M1.")
        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded PDF exceeds the size limit.")
        try:
            result = await run_in_threadpool(document_service.ingest_pdf, filename, data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.exception("Document indexing failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return DocumentResponse(**result)

    @app.get("/api/v1/documents")
    def list_documents():
        return {"documents": store.list_documents()}

    @app.delete("/api/v1/documents/{document_id}")
    def delete_document(document_id: str):
        deleted = store.delete_document(document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "document_id": document_id}

    @app.post("/api/v1/query", response_model=QueryResponse)
    def query_documents(request: QueryRequest):
        try:
            result = query_service.answer(
                request.question,
                request.document_ids,
                request.top_k,
            )
            return QueryResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Query failed")
            raise HTTPException(status_code=503, detail="Retrieval or generation failed.") from exc

    return app


app = create_app()
