"""
PDF document parser with optional per-page OCR for scan pages.
"""
from __future__ import annotations

import logging
import os
import re
from typing import List, Optional, Tuple

from .base import BaseParser, ParsedDocument

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return default


class PDFParser(BaseParser):
    """Parser for PDF documents (pypdf + optional Tesseract OCR)."""

    SUPPORTED_EXTENSIONS = [".pdf"]

    def __init__(self):
        self._pypdf_available = False
        self.pypdf = None
        try:
            import pypdf

            self.pypdf = pypdf
            self._pypdf_available = True
        except ImportError:
            logger.warning("pypdf not installed. PDF parsing will be limited.")

    def parse(self, file_path: str) -> ParsedDocument:
        try:
            text, ocr_pages = self.extract_text_with_meta(file_path)
            return ParsedDocument(
                content=text,
                metadata={
                    "source": file_path,
                    "type": "pdf",
                    "ocr_pages": ocr_pages,
                },
                pages=self._count_pages(file_path),
            )
        except Exception as e:
            logger.error(f"Error parsing PDF {file_path}: {e}")
            raise

    def extract_text(self, file_path: str) -> str:
        text, _ = self.extract_text_with_meta(file_path)
        return text

    def extract_text_with_meta(self, file_path: str) -> Tuple[str, List[int]]:
        """Extract text page by page; OCR sparse pages when enabled."""
        if not self._pypdf_available:
            raise ImportError("pypdf is required for PDF parsing. Install with: pip install pypdf")

        ocr_enabled = _env_flag("RAG_PDF_OCR", True)
        min_chars = _env_int("RAG_OCR_MIN_CHARS", 40)
        reader = self.pypdf.PdfReader(file_path)
        text_parts: List[str] = []
        ocr_pages: List[int] = []

        for page_num, page in enumerate(reader.pages, 1):
            page_text = ""
            try:
                page_text = page.extract_text() or ""
            except Exception as e:
                logger.warning("pypdf extract failed page=%s: %s", page_num, e)

            compact = re.sub(r"\s+", "", page_text)
            if ocr_enabled and len(compact) < min_chars:
                ocr_text = self._ocr_page(file_path, page_num - 1)
                if ocr_text is not None:
                    page_text = ocr_text
                    ocr_pages.append(page_num)
                elif not compact:
                    logger.warning(
                        "PDF page %s has little text and OCR unavailable/failed",
                        page_num,
                    )

            if page_text and page_text.strip():
                text_parts.append(f"[Page {page_num}]\n{page_text.strip()}")

        return "\n\n".join(text_parts), ocr_pages

    def _ocr_page(self, file_path: str, page_index: int) -> Optional[str]:
        """Render one page and run Tesseract. Returns None if deps missing or OCR fails."""
        try:
            import pypdfium2 as pdfium
            import pytesseract
            from PIL import Image  # noqa: F401 — required by pypdfium2/pytesseract path
        except ImportError as e:
            logger.warning("OCR deps missing (pypdfium2/pytesseract/Pillow): %s", e)
            return None

        try:
            doc = pdfium.PdfDocument(file_path)
            try:
                if page_index < 0 or page_index >= len(doc):
                    return None
                page = doc[page_index]
                bitmap = page.render(scale=2)
                image = bitmap.to_pil()
                text = pytesseract.image_to_string(image, lang="chi_sim+eng")
                return (text or "").strip() or None
            finally:
                doc.close()
        except Exception as e:
            logger.warning("OCR failed page_index=%s: %s", page_index, e)
            return None

    def _count_pages(self, file_path: str) -> int:
        if not self._pypdf_available:
            return 0
        try:
            reader = self.pypdf.PdfReader(file_path)
            return len(reader.pages)
        except Exception:
            return 0
