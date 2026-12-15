from rag_compass.storage import SQLiteStore


def test_document_and_chunk_persistence(tmp_path):
    store = SQLiteStore(tmp_path / "store.sqlite3")
    store.add_document(
        "doc-1",
        "example.pdf",
        1,
        [{
            "chunk_id": "chunk-1",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Example evidence",
            "embedding": [0.1, 0.2],
        }],
    )
    assert store.list_documents()[0]["chunk_count"] == 1
    chunks = store.get_chunks()
    assert chunks[0]["text"] == "Example evidence"
    assert chunks[0]["embedding"] == [0.1, 0.2]
    assert store.delete_document("doc-1") is True
    assert store.get_chunks() == []
