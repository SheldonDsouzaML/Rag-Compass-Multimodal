"""Application services for document ingestion and question answering."""

import uuid
from pathlib import Path

from rag_compass.chunking import chunk_pages
from rag_compass.config import Settings
from rag_compass.embeddings import Embedder
from rag_compass.pdf_ingestion import extract_pdf
from rag_compass.query_planning import AdaptiveQueryPlanner
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion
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
        self.planner = AdaptiveQueryPlanner()
        self.generator = generator
        self.default_top_k = default_top_k
        self.candidate_limit = candidate_limit

    def answer(self, question: str, document_ids: list[str] | None, top_k: int) -> dict:
        chunks = self.store.get_chunks(document_ids)
        # Use only the selected corpus to determine whether this is a cross-document query.
        selected_document_count = len({item["document_id"] for item in chunks})
        plan = self.planner.plan(question, selected_document_count)
        ranked_lists = []
        retrieval_stats = []
        candidates_by_id = {}
        for planned_query in plan.queries:
            results, stats = self.retriever.search(
                planned_query,
                chunks,
                top_k=max(top_k or self.default_top_k, self.candidate_limit),
                candidate_limit=self.candidate_limit,
            )
            ranked_lists.append([item["chunk_id"] for item in results])
            retrieval_stats.append(stats)
            candidates_by_id.update({item["chunk_id"]: item for item in results})

        fused = reciprocal_rank_fusion(ranked_lists)
        ordered_ids = sorted(fused, key=fused.get, reverse=True)[: top_k or self.default_top_k]
        results = []
        for chunk_id in ordered_ids:
            item = candidates_by_id[chunk_id].copy()
            item["score"] = float(fused[chunk_id])
            results.append(item)

        answer = self.generator.generate(question, results)
        evidence = [
            {
                "chunk_id": item["chunk_id"],
                "document_id": item["document_id"],
                "filename": item["filename"],
                "page_number": item["page_number"],
                "text": item["text"],
                "score": item["score"],
                "lexical_rank": item.get("lexical_rank"),
                "dense_rank": item.get("dense_rank"),
            }
            for item in results
        ]
        return {
            "answer": answer,
            "generation_mode": self.generator.__class__.__name__,
            "evidence": evidence,
            "retrieval_trace": {
                **plan.as_trace(),
                "indexed_chunks": len(chunks),
                "returned_evidence": len(evidence),
                "retrieval_calls": len(plan.queries) if chunks else 0,
                "lexical_candidates": max(
                    (s["lexical_candidates"] for s in retrieval_stats), default=0
                ),
                "dense_candidates": max(
                    (s["dense_candidates"] for s in retrieval_stats), default=0
                ),
                "fusion": "reciprocal_rank_fusion",
            },
        }
