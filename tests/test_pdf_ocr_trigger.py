"""PDF sparse-page OCR trigger (mocked render/OCR)."""

from services.rag.parsers.pdf_parser import PDFParser


class _FakePage:
    def __init__(self, text: str):
        self._text = text

    def extract_text(self):
        return self._text


class _FakeReader:
    def __init__(self, pages):
        self.pages = pages


def test_sparse_page_triggers_ocr(monkeypatch):
    monkeypatch.setenv("RAG_PDF_OCR", "1")
    monkeypatch.setenv("RAG_OCR_MIN_CHARS", "40")

    parser = PDFParser()
    assert parser._pypdf_available

    dense = "这是一整页足够长的可复制文字，用来保证不会触发 OCR 路径。" * 3
    pages = [_FakePage(""), _FakePage(dense)]
    monkeypatch.setattr(parser.pypdf, "PdfReader", lambda _path: _FakeReader(pages))

    calls = []

    def fake_ocr(_path, page_index):
        calls.append(page_index)
        return "OCR识别结果：扫描页内容"

    monkeypatch.setattr(parser, "_ocr_page", fake_ocr)

    text, ocr_pages = parser.extract_text_with_meta("/tmp/fake.pdf")
    assert calls == [0]
    assert ocr_pages == [1]
    assert "OCR识别结果" in text
    assert "[Page 1]" in text
    assert "[Page 2]" in text
    assert "不会触发 OCR" in text


def test_ocr_disabled_skips(monkeypatch):
    monkeypatch.setenv("RAG_PDF_OCR", "0")
    parser = PDFParser()
    pages = [_FakePage("")]
    monkeypatch.setattr(parser.pypdf, "PdfReader", lambda _path: _FakeReader(pages))

    def boom(*_a, **_k):
        raise AssertionError("OCR should not run")

    monkeypatch.setattr(parser, "_ocr_page", boom)
    text, ocr_pages = parser.extract_text_with_meta("/tmp/fake.pdf")
    assert text == ""
    assert ocr_pages == []


def test_ocr_missing_deps_returns_none(monkeypatch):
    parser = PDFParser()
    # Force import failure inside _ocr_page by shadowing modules is heavy;
    # call with path that fails open after deps present — use MagicMock side_effect.
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("pypdfium2", "pytesseract"):
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert parser._ocr_page("/tmp/x.pdf", 0) is None
