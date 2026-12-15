"""Safe, page-aware PDF text extraction for the M1 baseline."""

from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader


@dataclass(frozen=True)
class ExtractedPDF:
    page_count: int
    pages: list[tuple[int, str]]


class PDFIngestionError(ValueError):
    """Raised when an uploaded PDF cannot be safely processed."""


def extract_pdf(data: bytes, max_pages: int = 500) -> ExtractedPDF:
    if not data:
        raise PDFIngestionError("The uploaded file is empty.")
    try:
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise PDFIngestionError("Password-protected PDFs are not supported.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise PDFIngestionError("The PDF contains no pages.")
        if page_count > max_pages:
            raise PDFIngestionError(f"PDF exceeds the {max_pages}-page limit.")

        pages: list[tuple[int, str]] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # parser errors should become a safe client error
                raise PDFIngestionError(f"Could not extract text from page {index}.") from exc
            cleaned = " ".join(text.split())
            if cleaned:
                pages.append((index, cleaned))
        if not pages:
            raise PDFIngestionError(
                "No extractable text was found. Scanned/image-only PDF OCR is planned for M3."
            )
        return ExtractedPDF(page_count=page_count, pages=pages)
    except PDFIngestionError:
        raise
    except Exception as exc:
        raise PDFIngestionError("The uploaded file is not a valid readable PDF.") from exc
