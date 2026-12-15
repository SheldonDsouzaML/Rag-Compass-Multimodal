"""Page-aware text chunking with deterministic boundaries."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int
    chunk_index: int


def _split_words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[TextChunk]:
    """Split extracted page text into overlapping word windows.

    A chunk never crosses a page boundary, so page-level citations remain exact.
    chunk_size and overlap are measured in whitespace-delimited words.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    for page_number, text in pages:
        words = _split_words(text or "")
        if not words:
            continue
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if not window:
                break
            chunks.append(
                TextChunk(
                    text=" ".join(window),
                    page_number=page_number,
                    chunk_index=len(chunks),
                )
            )
            if start + chunk_size >= len(words):
                break
    return chunks
