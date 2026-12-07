"""
Strip repeating header/footer-like lines across pages.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from typing import List, Optional

_PAGE_SPLIT = re.compile(r"(?=^\[Page\s+\d+\]\s*$)", re.MULTILINE)
_PAGE_HEADER = re.compile(r"^\[Page\s+(\d+)\]\s*$", re.MULTILINE)
_PAGE_NUM_LINE = re.compile(
    r"^(?:page\s*)?\d+(?:\s*/\s*\d+)?$|^[ivxlcdm]+$",
    re.IGNORECASE,
)


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def should_clean_headers() -> bool:
    return _env_flag("RAG_CLEAN_HEADERS", True)


def clean_header_footer_noise(text: str, min_page_ratio: float = 0.5) -> str:
    """
    Remove short lines that repeat across many pages (headers/footers/page numbers).

    When `[Page N]` markers exist, score by page frequency.
    Otherwise collapse consecutive duplicate lines lightly.
    """
    if not text or not text.strip():
        return text
    if not should_clean_headers():
        return text

    if _PAGE_HEADER.search(text):
        return _clean_paged(text, min_page_ratio=min_page_ratio)
    return _collapse_consecutive_duplicates(text)


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _is_candidate(line: str) -> bool:
    s = _normalize_line(line)
    if not s:
        return False
    if _PAGE_HEADER.match(s):
        return False
    if len(s) > 80:
        return False
    if _PAGE_NUM_LINE.match(s):
        return True
    # short title-like headers
    return len(s) <= 40


def _split_pages(text: str) -> List[str]:
    parts = _PAGE_SPLIT.split(text)
    return [p for p in parts if p and p.strip()]


def _clean_paged(text: str, min_page_ratio: float) -> str:
    pages = _split_pages(text)
    if len(pages) < 2:
        return text

    # For each page, unique candidate lines appearing in that page
    per_page_sets: List[set] = []
    for page in pages:
        lines = [_normalize_line(l) for l in page.splitlines()]
        cands = {l for l in lines if _is_candidate(l)}
        per_page_sets.append(cands)

    counts: Counter = Counter()
    for s in per_page_sets:
        counts.update(s)

    threshold = max(2, int(len(pages) * min_page_ratio + 0.999))
    noise = {line for line, n in counts.items() if n >= threshold}
    # Always treat bare page-number lines as noise when they appear on 2+ pages
    for line, n in counts.items():
        if n >= 2 and _PAGE_NUM_LINE.match(line):
            noise.add(line)

    if not noise:
        return text

    cleaned_pages: List[str] = []
    for page in pages:
        out_lines: List[str] = []
        for raw in page.splitlines():
            norm = _normalize_line(raw)
            if norm in noise:
                continue
            out_lines.append(raw.rstrip())
        block = "\n".join(out_lines).strip()
        if block:
            cleaned_pages.append(block)
    return "\n\n".join(cleaned_pages)


def _collapse_consecutive_duplicates(text: str) -> str:
    lines = text.splitlines()
    out: List[str] = []
    prev: Optional[str] = None
    for raw in lines:
        norm = _normalize_line(raw)
        if norm and norm == prev and _is_candidate(raw):
            continue
        out.append(raw.rstrip())
        prev = norm if norm else None
    return "\n".join(out)
