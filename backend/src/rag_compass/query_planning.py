"""Deterministic, inspectable query planning for the adaptive text baseline."""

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


@dataclass(frozen=True)
class QueryPlan:
    """A small rule-based plan; deliberately avoids opaque model decisions."""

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
    """Build conservative query variants from question text and corpus scope."""

    def plan(self, question: str, document_count: int) -> QueryPlan:
        normalized = " ".join(question.split())
        lowered = normalized.lower()
        scope = "multi_document" if document_count > 1 else "single_document"
        markers = [marker for marker in _MULTI_HOP_MARKERS if marker in lowered]
        complexity = "multi_hop" if markers else "single_hop"

        queries = [normalized]
        terms = [
            token for token in _TOKEN.findall(lowered)
            if token not in _STOPWORDS and len(token) > 2
        ]
        keyword_query = " ".join(dict.fromkeys(terms))
        # A keyword-focused variant is only useful when it materially differs.
        if len(terms) >= 3 and keyword_query.lower() != lowered:
            queries.append(keyword_query)

        if complexity == "multi_hop" and len(terms) >= 4:
            # Split on explicit conjunctions only; never fabricate sub-questions.
            parts = re.split(r"\b(?:and then|and)\b", normalized, flags=re.IGNORECASE)
            for part in parts:
                part = part.strip(" ,.?")
                part_terms = [
                    token for token in _TOKEN.findall(part.lower())
                    if token not in _STOPWORDS and len(token) > 2
                ]
                if len(part_terms) >= 2:
                    candidate = " ".join(part_terms)
                    if candidate not in queries:
                        queries.append(candidate)

        # Bound work and preserve deterministic order.
        queries = list(dict.fromkeys(queries))[:4]
        reason = (
            f"{scope} corpus; {complexity} cues: "
            + (", ".join(markers) if markers else "no multi-hop marker")
        )
        strategy = "multi_query_rrf" if len(queries) > 1 else "single_pass"
        return QueryPlan(scope, complexity, strategy, queries, reason)
