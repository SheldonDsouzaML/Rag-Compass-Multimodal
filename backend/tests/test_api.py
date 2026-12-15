from fastapi.testclient import TestClient


def test_health_endpoint(app):
    response = TestClient(app).get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_without_documents_returns_explicit_no_evidence(app):
    response = TestClient(app).post(
        "/api/v1/query",
        json={"question": "What is gradient descent?", "top_k": 3},
    )
    assert response.status_code == 200
    assert response.json()["evidence"] == []
    assert "could not find supporting evidence" in response.json()["answer"].lower()


def test_non_pdf_upload_is_rejected(app):
    response = TestClient(app).post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415
