import json

import pytest

from rag_compass.generation import _parse_query_list, _query_prompt


def test_single_document_prompt_requests_one_rewrite():
    prompt = _query_prompt("What is PCA?", "single_document")
    assert "rewritten_queries" in prompt
    assert "Do not answer" in prompt


def test_multi_document_prompt_requests_decomposition():
    prompt = _query_prompt("Compare two methods", "multi_document")
    assert "sub_questions" in prompt
    assert "2-3 independent" in prompt


def test_query_parser_rejects_invalid_and_bounds_output():
    assert _parse_query_list('{"rewritten_queries":["  useful query  "]}', "single_document") == [
        "useful query"
    ]
    assert _parse_query_list('{"rewritten_queries":"not a list"}', "single_document") == []
    with pytest.raises(json.JSONDecodeError):
        _parse_query_list("not json", "single_document")
