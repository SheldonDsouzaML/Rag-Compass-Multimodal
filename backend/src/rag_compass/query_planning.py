"""Question-aware query planning inspired by PreQRAG."""
from collections.abc import Callable
from dataclasses import dataclass
import re

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "compare",
    "describe", "did", "do", "does", "explain", "for", "from", "how", "in",
    "into", "is", "it", "of", "on", "or", "the", "their", "them", "these",
    "this", "to", "use", "used", "using", "was", "what", "when", "where",
    "which", "who", "why", "with",
}
_MULTI_HOP_MARKERS = (
    "compare", "comparison", "relationship", "difference", "impact", "across",
    "both", "and then", "how does", "why does", "between the papers",
    "across the papers", "each paper", "multiple studies",
)
_MULTI_SCOPE_MARKERS = (
    "compare", "comparison", "between", "across", "both papers",
    "these papers", "multiple documents", "across studies", "each paper",
)
_SINGLE_SCOPE_MARKERS = (
    "this paper", "the paper", "this document", "the document",
    "according to the paper", "in this study", "in the paper",
)
QueryRewriter = Callable[[str, str], list[str]]
ScopeClassifier = Callable[[str], str]


@dataclass(frozen=True)
class QueryPlan:
    scope: str
    complexity: str
    strategy: str
    queries: list[str]
    reason: str

    def as_trace(self) -> dict[str, str | int]:
        return {
            "query_scope": self.scope,
            "query_complexity": self.complexity,
            "retrieval_strategy": self.strategy,
            "planned_query_count": len(self.queries),
            "planning_reason": self.reason,
        }


class AdaptiveQueryPlanner:
    """Classify the question, then rewrite or decompose it for retrieval."""

    def __init__(
        self,
        rewriter: QueryRewriter | None = None,
        classifier: ScopeClassifier | None = None,
        max_queries: int = 4,
    ):
        self.rewriter = rewriter
        self.classifier = classifier
        self.max_queries = max(1, min(max_queries, 4))

    def _fallback_scope(self, question: str, document_count: int) -> str:
        lowered = question.lower()
        if any(marker in lowered for marker in _MULTI_SCOPE_MARKERS):
            return "multi_document"
        if any(marker in lowered for marker in _SINGLE_SCOPE_MARKERS):
            return "single_document"
        return "multi_document" if document_count > 1 else "single_document"

    def _fallback_queries(self, question: str, complexity: str) -> list[str]:
        terms = [
            token for token in _TOKEN.findall(question.lower())
            if token not in _STOPWORDS and len(token) > 2
        ]
        keyword_query = " ".join(dict.fromkeys(terms))
        queries = [question]
        if len(terms) >= 3 and keyword_query.lower() != question.lower():
            queries.append(keyword_query)
        if complexity == "multi_hop":
            parts = re.split(r"\b(?:and then|and)\b", question, flags=re.IGNORECASE)
            for part in parts:
                part_terms = [
                    token for token in _TOKEN.findall(part.lower())
                    if token not in _STOPWORDS and len(token) > 2
                ]
                if len(part_terms) >= 2:
                    queries.append(" ".join(part_terms))
        return list(dict.fromkeys(queries))[: self.max_queries]

    def plan(self, question: str, document_count: int) -> QueryPlan:
        normalized = " ".join(question.split())
        lowered = normalized.lower()
        markers = [marker for marker in _MULTI_HOP_MARKERS if marker in lowered]
        scope = self._fallback_scope(normalized, document_count)
        strategy = "deterministic_fallback"
        if self.classifier is not None:
            try:
                classified = self.classifier(normalized)
                if classified in {"single_document", "multi_document"}:
                    scope = classified
                    strategy = "model_classified"
            except Exception:
                strategy = "deterministic_fallback_after_classification_error"

        complexity = "multi_hop" if markers or scope == "multi_document" else "single_hop"
        queries = self._fallback_queries(normalized, complexity)
        if self.rewriter is not None:
            try:
                transformed = self.rewriter(normalized, scope)
                cleaned = [
                    " ".join(query.split())
                    for query in transformed
                    if isinstance(query, str) and query.strip()
                ]
                if cleaned:
                    queries = list(dict.fromkeys([normalized, *cleaned]))[: self.max_queries]
                    strategy = (
                        "preqrag_decompose" if scope == "multi_document"
                        else "preqrag_rewrite"
                    )
            except Exception:
                strategy = "deterministic_fallback_after_rewrite_error"

        preprocessing = (
            "model-assisted targeted preprocessing"
            if strategy.startswith("preqrag")
            else "classified with fallback query variants"
        )
        reason = f"{scope} question; {complexity}; {preprocessing}"
        if markers:
            reason += f"; question cues: {', '.join(markers)}"
        return QueryPlan(scope, complexity, strategy, queries, reason)
