"""Application services for document ingestion and question answering."""

import uuid
from pathlib import Path

from rag_compass.chunking import chunk_pages
from rag_compass.config import Settings
from rag_compass.embeddings import Embedder
from rag_compass.pdf_ingestion import extract_pdf
from rag_compass.retrieval import HybridRetriever
from rag_compass.storage import SQLiteStore


class DocumentService:
    def __init__(self, settings: Settings, store: SQLiteStore, embedder: Embedder) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder

    def ingest_pdf(self, filename: str, data: bytes) -> dict:
        extracted = extract_pdf(data, max_pages=self.settings.max_pdf_pages)
        chunks = chunk_pages(
            extracted.pages,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("No searchable text chunks were extracted from the PDF.")

        vectors = self.embedder.embed([item.text for item in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding provider returned an unexpected number of vectors.")

        document_id = str(uuid.uuid4())
        stored_chunks = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            stored_chunks.append(
                {
                    "chunk_id": str(uuid.uuid4()),
                    "page_number": chunk.page_number,
                    "chunk_index": index,
                    "text": chunk.text,
                    "embedding": vector.astype(float).tolist(),
                }
            )

        self.store.add_document(
            document_id=document_id,
            filename=Path(filename).name,
            page_count=extracted.page_count,
            chunks=stored_chunks,
        )
        return {
            "document_id": document_id,
            "filename": Path(filename).name,
            "page_count": extracted.page_count,
            "chunk_count": len(stored_chunks),
            "status": "indexed",
        }


class QueryService:
    def __init__(
        self,
        store: SQLiteStore,
        embedder: Embedder,
        generator,
        default_top_k: int = 5,
        candidate_limit: int = 100,
    ) -> None:
        self.store = store
        self.retriever = HybridRetriever(embedder)
        self.generator = generator
        self.default_top_k = default_top_k
        self.candidate_limit = candidate_limit

    def answer(self, question: str, document_ids: list[str] | None, top_k: int) -> dict:
        chunks = self.store.get_chunks(document_ids)
        results, retrieval_stats = self.retriever.search(
            question,
            chunks,
            top_k=top_k or self.default_top_k,
            candidate_limit=self.candidate_limit,
        )
        answer = self.generator.generate(question, results)
        evidence = [
            {
                "chunk_id": item["chunk_id"],
                "document_id": item["document_id"],
                "filename": item["filename"],
                "page_number": item["page_number"],
                "text": item["text"],
                "score": item["score"],
                "lexical_rank": item["lexical_rank"],
                "dense_rank": item["dense_rank"],
            }
            for item in results
        ]
        return {
            "answer": answer,
            "generation_mode": self.generator.__class__.__name__,
            "evidence": evidence,
            "retrieval_trace": {
                **retrieval_stats,
                "indexed_chunks": len(chunks),
                "returned_evidence": len(evidence),
                "fusion": "reciprocal_rank_fusion",
            },
        }
