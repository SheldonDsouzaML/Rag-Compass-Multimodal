import fitz
from rag_compass.multimodal_ingestion import extract_multimodal_pdf
from rag_compass.storage import SQLiteStore


def _pdf_with_text_and_image() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "A chart reports model accuracy across experiments.")
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8, 8), False)
    pixmap.clear_with(220)
    image = pixmap.tobytes("png")
    page.insert_image(fitz.Rect(72, 100, 100, 128), stream=image)
    result = document.tobytes()
    document.close()
    return result


def test_multimodal_extractor_persists_figure_asset(tmp_path):
    page_count, elements = extract_multimodal_pdf(
        _pdf_with_text_and_image(), tmp_path / "assets"
    )
    assert page_count == 1
    assert any(item.modality == "text" for item in elements)
    figures = [item for item in elements if item.modality == "image"]
    assert figures
    assert (tmp_path / "assets" / figures[0].asset_path).is_file()
    assert "Figure" in figures[0].text


def test_multimodal_storage_round_trip_and_legacy_migration(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    import sqlite3

    connection = sqlite3.connect(database)
    connection.executescript("""
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY, filename TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(document_id),
            page_number INTEGER NOT NULL, chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL, embedding_json TEXT NOT NULL
        );
    """)
    connection.close()
    store = SQLiteStore(database)
    store.add_document("d1", "paper.pdf", 1, [{
        "chunk_id": "c1", "page_number": 1, "chunk_index": 0,
        "text": "Table: accuracy 95 percent", "embedding": [0.1, 0.2],
        "modality": "table", "metadata": {"rows": 2},
    }])
    chunks = store.get_chunks(["d1"])
    assert chunks[0]["modality"] == "table"
    assert chunks[0]["metadata"] == {"rows": 2}
    assert chunks[0]["asset_path"] is None



def test_table_text_keeps_row_and_column_boundaries():
    from rag_compass.multimodal_ingestion import _table_to_text

    rendered = _table_to_text([
        ["Model", "Accuracy", "Latency"],
        ["Baseline", "91%", "120 ms"],
        ["Adaptive", "94%", "135 ms"],
    ])
    assert "Model | Accuracy | Latency" in rendered
    assert "Adaptive | 94% | 135 ms" in rendered


def test_multimodal_extractor_can_disable_page_cap(tmp_path):
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Page cap disabled test content.")
    pdf_bytes = document.tobytes()
    document.close()

    page_count, elements = extract_multimodal_pdf(
        pdf_bytes, tmp_path / "assets", max_pages=0
    )
    assert page_count == 1
