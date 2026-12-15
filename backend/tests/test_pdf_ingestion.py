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


def test_zero_page_limit_disables_page_count_cap():
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Page cap disabled test content.")
    pdf_bytes = document.tobytes()
    document.close()

    extracted = extract_pdf(pdf_bytes, max_pages=0)
    assert extracted.page_count == 1
