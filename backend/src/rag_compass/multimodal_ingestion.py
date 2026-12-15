"""Layout-aware PDF extraction for text, tables and embedded figures.

An optional OpenAI-compatible vision endpoint can describe figures. When absent,
OCR is attempted if Tesseract is installed; original figure assets are retained.
"""
from __future__ import annotations
import base64
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re
import uuid
import fitz
import httpx
import pdfplumber


@dataclass(frozen=True)
class EvidenceElement:
    text: str
    page_number: int
    modality: str
    metadata: dict
    asset_path: str | None = None


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _table_to_text(table: list[list[str | None]]) -> str:
    rows = [[_clean(cell or "") for cell in row] for row in table]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    return "\n".join(
        [" | ".join(rows[0]), " | ".join(["---"] * width),
         *(" | ".join(row) for row in rows[1:])]
    )


class VisionDescriber:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 90):
        self.base_url, self.model, self.api_key, self.timeout = (
            base_url.rstrip("/"), model, api_key, timeout
        )

    def describe(self, image_bytes: bytes, mime_type: str) -> str:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = httpx.post(
            f"{self.base_url}/chat/completions", headers=headers, timeout=self.timeout,
            json={
                "model": self.model, "temperature": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": (
                        "Describe this research figure for retrieval. Identify chart type, "
                        "axes, labels, legend, trends and readable text. Do not infer "
                        "unreadable values. Return a concise factual description."
                    )},
                    {"type": "image_url", "image_url": {
                        "url": f"data:{mime_type};base64,{encoded}", "detail": "high"
                    }},
                ]}],
            },
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Vision provider returned an empty description.")
        return content.strip()


def _ocr_image(image_bytes: bytes) -> str:
    try:
        import pytesseract
        from PIL import Image
        return _clean(pytesseract.image_to_string(Image.open(BytesIO(image_bytes))))
    except (ImportError, OSError, RuntimeError):
        return ""


def extract_multimodal_pdf(
    data: bytes | Path, asset_dir: Path, max_pages: int = 0,
    vision_describer: VisionDescriber | None = None,
) -> tuple[int, list[EvidenceElement]]:
    """Extract page text, table structures and embedded images from a PDF."""
    if not data:
        raise ValueError("The uploaded file is empty.")
    try:
        if isinstance(data, Path):
            document = fitz.open(str(data))
        else:
            document = fitz.open(stream=data, filetype="pdf")
        if document.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")
        if document.page_count == 0:
            raise ValueError("The PDF contains no pages.")
        if max_pages > 0 and document.page_count > max_pages:
            raise ValueError(f"PDF exceeds the configured {max_pages}-page limit.")
        asset_dir.mkdir(parents=True, exist_ok=True)
        elements: list[EvidenceElement] = []
        for page_index, page in enumerate(document, start=1):
            text = _clean(page.get_text("text"))
            if text:
                elements.append(EvidenceElement(
                    text, page_index, "text", {"extractor": "pymupdf"}
                ))
            for image_index, image_info in enumerate(page.get_images(full=True), start=1):
                extracted = document.extract_image(image_info[0])
                image_bytes = extracted["image"]
                extension = extracted.get("ext", "png")
                digest = hashlib.sha256(image_bytes).hexdigest()[:12]
                asset_name = f"{uuid.uuid4().hex}-{digest}.{extension}"
                (asset_dir / asset_name).write_bytes(image_bytes)
                mime = "image/jpeg" if extension in {"jpg", "jpeg"} else f"image/{extension}"
                description = ""
                if vision_describer:
                    try:
                        description = vision_describer.describe(image_bytes, mime)
                    except (httpx.HTTPError, KeyError, ValueError, RuntimeError):
                        description = ""
                ocr_text = _ocr_image(image_bytes) if not description else ""
                source = "vision_model" if description else "ocr" if ocr_text else "none"
                summary = description or ocr_text or "Visual description unavailable."
                elements.append(EvidenceElement(
                    f"Figure {image_index} on page {page_index}. {summary}",
                    page_index, "image",
                    {"image_index": image_index, "mime_type": mime,
                     "description_source": source, "description": description,
                     "ocr_text": ocr_text},
                    asset_name,
                ))
            # Some scientific plots are drawn as PDF vectors rather than embedded
            # raster images. Preserve a page visual when it contains substantial
            # vector drawing content and no raster figure was found.
            if not page.get_images(full=True) and len(page.get_drawings()) >= 8:
                rendered = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                image_bytes = rendered.tobytes("png")
                asset_name = f"{uuid.uuid4().hex}-page-{page_index}.png"
                (asset_dir / asset_name).write_bytes(image_bytes)
                description = ""
                if vision_describer:
                    try:
                        description = vision_describer.describe(image_bytes, "image/png")
                    except (httpx.HTTPError, KeyError, ValueError, RuntimeError):
                        description = ""
                ocr_text = _ocr_image(image_bytes) if not description else ""
                source = "vision_model" if description else "ocr" if ocr_text else "none"
                summary = description or ocr_text or "Vector graphics on this PDF page."
                elements.append(EvidenceElement(
                    f"Visual page {page_index}. {summary}", page_index, "image",
                    {"visual_page_render": True, "description_source": source,
                     "description": description, "ocr_text": ocr_text},
                    asset_name,
                ))
        with pdfplumber.open(str(data) if isinstance(data, Path) else BytesIO(data)) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                for table_index, table in enumerate(page.extract_tables() or [], start=1):
                    table_text = _table_to_text(table)
                    if table_text:
                        elements.append(EvidenceElement(
                            f"Table {table_index} on page {page_index}:\n{table_text}",
                            page_index, "table",
                            {"table_index": table_index, "rows": len(table)},
                        ))
        if not elements:
            raise ValueError(
                "No extractable text, tables or figures were found in this PDF."
            )
        return document.page_count, elements
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The uploaded file is not a valid readable PDF.") from exc
