"""Application services for multimodal ingestion and evidence retrieval."""
import uuid
from pathlib import Path
from rag_compass.chunking import chunk_pages
from rag_compass.config import Settings
from rag_compass.embeddings import Embedder
from rag_compass.evidence import assess_evidence_sufficiency, validate_citation_references
from rag_compass.multimodal_ingestion import VisionDescriber, extract_multimodal_pdf
from rag_compass.query_planning import AdaptiveQueryPlanner
from rag_compass.retrieval import HybridRetriever, reciprocal_rank_fusion
from rag_compass.storage import SQLiteStore


class DocumentService:
    def __init__(self, settings: Settings, store: SQLiteStore, embedder: Embedder) -> None:
        self.settings, self.store, self.embedder = settings, store, embedder
        self.vision = (
            VisionDescriber(settings.openai_compatible_base_url, settings.vision_model,
                            settings.openai_compatible_api_key)
            if settings.vision_model and settings.openai_compatible_base_url else None
        )

    def ingest_pdf(self, filename: str, data: bytes | Path) -> dict:
        page_count, elements = extract_multimodal_pdf(
            data, self.settings.asset_dir, self.settings.max_pdf_pages, self.vision
        )
        pages = [(e.page_number, e.text) for e in elements if e.modality == "text"]
        chunks = chunk_pages(
            pages, chunk_size=self.settings.chunk_size, overlap=self.settings.chunk_overlap
        )
        prepared = [{
            "text": c.text, "page_number": c.page_number, "modality": "text",
            "metadata": {"chunk_index": c.chunk_index}, "asset_path": None,
        } for c in chunks]
        prepared.extend({
            "text": e.text, "page_number": e.page_number, "modality": e.modality,
            "metadata": e.metadata, "asset_path": e.asset_path,
        } for e in elements if e.modality in {"table", "image"})
        if not prepared:
            raise ValueError("No searchable evidence was extracted from the PDF.")
        # Bound peak embedding-model memory instead of encoding every chunk in one call.
        batch_size = max(1, self.settings.embedding_batch_size)
        vector_batches = []
        for start in range(0, len(prepared), batch_size):
            batch_texts = [item["text"] for item in prepared[start:start + batch_size]]
            batch_vectors = self.embedder.embed(batch_texts)
            if len(batch_vectors) != len(batch_texts):
                raise RuntimeError("Embedding provider returned an unexpected number of vectors.")
            vector_batches.extend(batch_vectors)
        vectors = vector_batches
        document_id = str(uuid.uuid4())
        stored = [{
            "chunk_id": str(uuid.uuid4()), "page_number": item["page_number"],
            "chunk_index": index, "text": item["text"],
            "embedding": vector.astype(float).tolist(), "modality": item["modality"],
            "metadata": item["metadata"], "asset_path": item["asset_path"],
        } for index, (item, vector) in enumerate(zip(prepared, vectors, strict=True))]
        self.store.add_document(document_id, Path(filename).name, page_count, stored)
        return {
            "document_id": document_id, "filename": Path(filename).name,
            "page_count": page_count, "chunk_count": len(stored), "status": "indexed",
            "modality_counts": {
                kind: sum(item["modality"] == kind for item in stored)
                for kind in ("text", "table", "image")
            },
        }


class QueryService:
    def __init__(
        self, store: SQLiteStore, embedder: Embedder, generator,
        default_top_k: int = 5, candidate_limit: int = 100,
    ) -> None:
        self.store, self.retriever, self.generator = store, HybridRetriever(embedder), generator
        self.planner = AdaptiveQueryPlanner(
            rewriter=getattr(generator, "rewrite_queries", None),
            classifier=getattr(generator, "classify_scope", None),
        )
        self.default_top_k, self.candidate_limit = default_top_k, candidate_limit

    def answer(self, question: str, document_ids: list[str] | None, top_k: int) -> dict:
        chunks = self.store.get_chunks(document_ids)
        count = len({item["document_id"] for item in chunks})
        plan = self.planner.plan(question, count)
        ranked, stats_list, candidates = [], [], {}
        for query in plan.queries:
            results, stats = self.retriever.search(
                query, chunks, top_k=max(top_k or self.default_top_k, self.candidate_limit),
                candidate_limit=self.candidate_limit,
            )
            ranked.append([item["chunk_id"] for item in results])
            stats_list.append(stats)
            candidates.update({item["chunk_id"]: item for item in results})
        fused = reciprocal_rank_fusion(ranked)
        ids = sorted(fused, key=fused.get, reverse=True)[:top_k or self.default_top_k]
        results = []
        for chunk_id in ids:
            item = candidates[chunk_id].copy()
            item["score"] = float(fused[chunk_id])
            results.append(item)
        lexical_total = max((s["lexical_candidates"] for s in stats_list), default=0)
        sufficiency, sufficiency_reason = assess_evidence_sufficiency(
            results, plan.complexity, lexical_total
        )
        answer = (
            self.generator.generate(question, results)
            if results else "I could not find supporting evidence in the indexed documents."
        )
        answer, citation_stats = validate_citation_references(
            answer, {item["chunk_id"] for item in results}
        )
        if sufficiency == "partial":
            answer = (
                "The retrieved evidence is incomplete for this multi-document question. "
                + answer
            )
        evidence = [{
            "chunk_id": item["chunk_id"], "document_id": item["document_id"],
            "filename": item["filename"], "page_number": item["page_number"],
            "text": item["text"], "score": item["score"],
            "lexical_rank": item.get("lexical_rank"), "dense_rank": item.get("dense_rank"),
            "modality": item.get("modality", "text"), "metadata": item.get("metadata", {}),
            "asset_url": f"/api/v1/assets/{item['asset_path']}" if item.get("asset_path") else None,
        } for item in results]
        return {
            "answer": answer, "generation_mode": self.generator.__class__.__name__,
            "evidence": evidence,
            "retrieval_trace": {
                **plan.as_trace(), "indexed_chunks": len(chunks),
                "returned_evidence": len(evidence),
                "retrieval_calls": len(plan.queries) if chunks else 0,
                "lexical_candidates": lexical_total,
                "dense_candidates": max(
                    (s["dense_candidates"] for s in stats_list), default=0
                ),
                "modalities_retrieved": ",".join(sorted({e["modality"] for e in evidence})),
                "evidence_sufficiency": sufficiency,
                "evidence_sufficiency_reason": sufficiency_reason,
                **citation_stats,
                "fusion": "reciprocal_rank_fusion",
            },
        }
