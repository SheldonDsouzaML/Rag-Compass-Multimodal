"""Question-aware query planning inspired by the PreQRAG approach.

The planner classifies corpus scope, then rewrites single-document questions or
decomposes multi-document questions. A deterministic fallback keeps the service
usable without an LLM provider and makes planning reproducible in tests.
"""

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
    "both", "and then", "how does", "why does",
)
QueryRewriter = Callable[[str, str], list[str]]


@dataclass(frozen=True)
class QueryPlan:
    """Inspectable preprocessing and retrieval plan."""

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
    """PreQRAG-style classifier and targeted query transformer."""

    def __init__(self, rewriter: QueryRewriter | None = None, max_queries: int = 4):
        self.rewriter = rewriter
        self.max_queries = max(1, min(max_queries, 4))

    def _fallback_queries(self, question: str, complexity: str) -> list[str]:
        lowered = question.lower()
        terms = [
            token for token in _TOKEN.findall(lowered)
            if token not in _STOPWORDS and len(token) > 2
        ]
        keyword_query = " ".join(dict.fromkeys(terms))
        queries = [question]
        if len(terms) >= 3 and keyword_query.lower() != lowered:
            queries.append(keyword_query)
        if complexity == "multi_hop":
            parts = re.split(r"\\b(?:and then|and)\\b", question, flags=re.IGNORECASE)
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
        scope = "multi_document" if document_count > 1 else "single_document"
        markers = [marker for marker in _MULTI_HOP_MARKERS if marker in lowered]
        complexity = "multi_hop" if markers else "single_hop"
        queries = self._fallback_queries(normalized, complexity)
        strategy = "deterministic_fallback"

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
                # Query preprocessing is an optimization, not a single point of failure.
                strategy = "deterministic_fallback_after_rewrite_error"

        if scope == "multi_document" and len(queries) > 1:
            complexity = "multi_hop"
        reason = (
            f"{scope} corpus; {complexity}; "
            f"{'model-assisted targeted preprocessing' if strategy.startswith('preqrag') else 'rule-based fallback'}"
        )
        if markers:
            reason += f"; question cues: {', '.join(markers)}"
        return QueryPlan(scope, complexity, strategy, queries, reason)
