"""Bounded evidence checks and citation-reference integrity validation."""
import re


_CITATION = re.compile(r"\[([0-9a-fA-F-]{8,})\]")


def validate_citation_references(answer: str, evidence_ids: set[str]) -> tuple[str, dict[str, int]]:
    """Remove citation IDs that do not exist in the retrieved evidence set."""
    invalid = 0
    valid = 0

    def replace(match: re.Match) -> str:
        nonlocal invalid, valid
        if match.group(1) in evidence_ids:
            valid += 1
            return match.group(0)
        invalid += 1
        return "[unverified citation]"

    checked = _CITATION.sub(replace, answer)
    return checked, {"valid_citations": valid, "invalid_citations": invalid}


def assess_evidence_sufficiency(
    evidence: list[dict], complexity: str, lexical_candidates: int
) -> tuple[str, str]:
    """Conservative rule-based sufficiency label; not a calibrated confidence score."""
    if not evidence:
        return "insufficient", "No evidence passages were retrieved."
    if complexity == "multi_hop":
        document_count = len({item["document_id"] for item in evidence})
        if document_count < 2:
            return "partial", "Multi-document question has evidence from fewer than two documents."
    if lexical_candidates == 0:
        return (
            "provisional",
            "Evidence is semantic-only; inspect source passages before relying on it.",
        )
    return "retrieved", "Evidence passages were retrieved; semantic claim support is not verified."
