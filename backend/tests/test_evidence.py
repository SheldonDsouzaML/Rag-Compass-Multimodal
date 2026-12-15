from rag_compass.evidence import assess_evidence_sufficiency, validate_citation_references


def test_invalid_citation_references_are_flagged():
    valid_id = "12345678-1234-1234-1234-123456789012"
    invalid_id = "87654321-4321-4321-4321-210987654321"
    answer = f"Supported claim [{valid_id}]. Unsupported claim [{invalid_id}]."
    checked, counts = validate_citation_references(answer, {valid_id})
    assert "[unverified citation]" in checked
    assert counts == {"valid_citations": 1, "invalid_citations": 1}


def test_multi_hop_evidence_requires_multiple_documents():
    evidence = [{"document_id": "doc-a", "chunk_id": "chunk-a"}]
    status, reason = assess_evidence_sufficiency(evidence, "multi_hop", 2)
    assert status == "partial"
    assert "fewer than two documents" in reason


def test_no_evidence_is_insufficient():
    status, _ = assess_evidence_sufficiency([], "single_hop", 0)
    assert status == "insufficient"
