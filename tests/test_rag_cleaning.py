"""Tests for header/footer noise cleaning."""
import os

from services.rag.cleaning.noise import clean_header_footer_noise


def test_clean_cross_page_headers(monkeypatch):
    monkeypatch.setenv("RAG_CLEAN_HEADERS", "1")
    text = "\n\n".join(
        [
            "[Page 1]\n公司内部手册\n正文第一页内容很多。\n1",
            "[Page 2]\n公司内部手册\n正文第二页继续讲。\n2",
            "[Page 3]\n公司内部手册\n正文第三页结束。\n3",
        ]
    )
    out = clean_header_footer_noise(text)
    assert "公司内部手册" not in out
    assert "正文第一页内容很多" in out
    assert "正文第二页继续讲" in out
    assert "[Page 1]" in out


def test_clean_disabled(monkeypatch):
    monkeypatch.setenv("RAG_CLEAN_HEADERS", "0")
    text = "[Page 1]\n页眉\nA\n\n[Page 2]\n页眉\nB"
    out = clean_header_footer_noise(text)
    assert out.count("页眉") == 2


def test_collapse_consecutive_without_page_markers(monkeypatch):
    monkeypatch.setenv("RAG_CLEAN_HEADERS", "1")
    text = "标题\n标题\n正文"
    out = clean_header_footer_noise(text)
    assert out.splitlines().count("标题") == 1
