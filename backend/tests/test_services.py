from rag_compass.embeddings import FakeEmbedder
from rag_compass.pdf_ingestion import ExtractedPDF
from rag_compass.services import DocumentService
from rag_compass.storage import SQLiteStore


def test_document_service_indexes_page_aware_chunks(tmp_path, monkeypatch, test_settings):
    monkeypatch.setattr(
        "rag_compass.services.extract_pdf",
        lambda data, max_pages: ExtractedPDF(
            page_count=2,
            pages=[
                (1, "The first page describes gradient descent and optimization."),
                (2, "The second page describes evaluation metrics and results."),
            ],
        ),
    )
    store = SQLiteStore(tmp_path / "service.sqlite3")
    service = DocumentService(test_settings, store, FakeEmbedder())
    result = service.ingest_pdf("research.pdf", b"test pdf bytes")

    assert result["status"] == "indexed"
    assert result["page_count"] == 2
    chunks = store.get_chunks([result["document_id"]])
    assert {chunk["page_number"] for chunk in chunks} == {1, 2}
    assert all(chunk["embedding"] for chunk in chunks)
