import json

import pytest

from rag_compass.generation import (
    _parse_query_list,
    _parse_scope,
    _query_prompt,
    _scope_prompt,
)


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



def test_scope_prompt_classifies_the_information_need():
    prompt = _scope_prompt("According to this paper, what is the result?")
    assert "single_document" in prompt
    assert "multi_document" in prompt
    assert "not the number of files" in prompt


def test_scope_parser_accepts_only_supported_labels():
    assert _parse_scope('{"scope":"single_document"}') == "single_document"
    assert _parse_scope('{"scope":"multi_document"}') == "multi_document"
    with pytest.raises(ValueError):
        _parse_scope('{"scope":"unknown"}')
