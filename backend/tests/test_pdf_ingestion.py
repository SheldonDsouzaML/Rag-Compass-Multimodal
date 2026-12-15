from io import BytesIO

import pytest
from pypdf import PdfWriter

from rag_compass.pdf_ingestion import PDFIngestionError, extract_pdf


def make_blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_invalid_pdf_is_rejected():
    with pytest.raises(PDFIngestionError):
        extract_pdf(b"this is not a PDF")


def test_blank_pdf_reports_missing_extractable_text():
    with pytest.raises(PDFIngestionError, match="No extractable text"):
        extract_pdf(make_blank_pdf())


def test_page_limit_is_enforced():
    with pytest.raises(PDFIngestionError, match="page limit"):
        extract_pdf(make_blank_pdf(), max_pages=0)
