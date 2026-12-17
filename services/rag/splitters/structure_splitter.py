"""
Structure-aware splitter: cut by Markdown/HTML headings, then recursive within sections.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .base import BaseSplitter, TextChunk
from .recursive_splitter import RecursiveCharacterSplitter

# ATX: # Title  (1–6)
_ATX = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Leftover HTML heading tags if not normalized upstream
_HTML_H = re.compile(
    r"^<h([1-6])(?:\s[^>]*)?>\s*(.*?)\s*</h\1>\s*$",
    re.IGNORECASE,
)


def _iter_logical_lines(text: str) -> List[Tuple[int, str]]:
    """Return (start_offset, line_without_newline) for each line."""
    out: List[Tuple[int, str]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        raw = line
        if raw.endswith("\r\n"):
            body = raw[:-2]
            advance = len(raw)
        elif raw.endswith("\n") or raw.endswith("\r"):
            body = raw[:-1]
            advance = len(raw)
        else:
            body = raw
            advance = len(raw)
        out.append((pos, body))
        pos += advance
    return out


def _strip_fenced_regions(text: str) -> str:
    """Replace fenced code block interiors with spaces (keep length) so # inside code is ignored."""
    chars = list(text)
    i = 0
    n = len(chars)
    while i < n:
        if chars[i] == "`" and "".join(chars[i : i + 3]) == "```":
            j = i + 3
            while j < n and "".join(chars[j : j + 3]) != "```":
                j += 1
            end = min(j + 3, n)
            for k in range(i, end):
                if chars[k] not in ("\n", "\r"):
                    chars[k] = " "
            i = end
            continue
        i += 1
    return "".join(chars)


def extract_heading_markers(text: str) -> List[Tuple[int, int, str]]:
    """
    Find heading starts: (char_offset, level, title).
    Uses a fenced-code-masked copy for detection; offsets map to original text.
    """
    masked = _strip_fenced_regions(text)
    markers: List[Tuple[int, int, str]] = []
    for offset, line in _iter_logical_lines(masked):
        m = _ATX.match(line)
        if m:
            markers.append((offset, len(m.group(1)), m.group(2).strip()))
            continue
        m = _HTML_H.match(line.strip())
        if m:
            markers.append((offset, int(m.group(1)), re.sub(r"<[^>]+>", "", m.group(2)).strip()))
    return markers


class StructureHeaderSplitter(BaseSplitter):
    """Split by document headings, then recurse inside oversized sections."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        super().__init__(chunk_size, overlap)
        self._inner = RecursiveCharacterSplitter(chunk_size, overlap)

    def split(self, text: str, metadata: dict = None) -> List[TextChunk]:
        if not text:
            return []
        base_meta = dict(metadata or {})
        markers = extract_heading_markers(text)
        if not markers:
            return self._retag(self._inner.split(text, base_meta), base_meta, "", 0)

        sections = self._sections(text, markers)
        chunks: List[TextChunk] = []
        index = 0
        for sec_start, sec_end, path, level, body in sections:
            stripped = body.strip()
            if not stripped:
                continue
            sec_meta = {
                **base_meta,
                "heading_path": path,
                "heading_level": level,
            }
            # map stripped content back into original offsets
            rel = body.find(stripped)
            abs_start = sec_start + (rel if rel >= 0 else 0)
            if len(stripped) <= self.chunk_size:
                chunks.append(
                    self._create_chunk(
                        stripped, index, abs_start, abs_start + len(stripped), sec_meta
                    )
                )
                index += 1
                continue
            sub = self._inner.split(stripped, sec_meta)
            cursor = abs_start
            for sc in sub:
                start = text.find(sc.content, cursor)
                if start < 0:
                    start = cursor
                end = start + len(sc.content)
                meta = {**sec_meta, **(sc.metadata or {})}
                meta["heading_path"] = path
                meta["heading_level"] = level
                chunks.append(self._create_chunk(sc.content, index, start, end, meta))
                index += 1
                cursor = end
        return chunks

    def _sections(
        self, text: str, markers: List[Tuple[int, int, str]]
    ) -> List[Tuple[int, int, str, int, str]]:
        """(start, end, heading_path, level, body_including_heading_line)."""
        stack: List[Tuple[int, str]] = []
        sections: List[Tuple[int, int, str, int, str]] = []
        # preamble before first heading
        first_off = markers[0][0]
        if first_off > 0:
            pre = text[:first_off]
            if pre.strip():
                sections.append((0, first_off, "", 0, pre))

        for i, (offset, level, title) in enumerate(markers):
            end = markers[i + 1][0] if i + 1 < len(markers) else len(text)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = " > ".join(t for _, t in stack)
            body = text[offset:end]
            sections.append((offset, end, path, level, body))
        return sections

    def _retag(
        self, chunks: List[TextChunk], base_meta: dict, path: str, level: int
    ) -> List[TextChunk]:
        out: List[TextChunk] = []
        for i, c in enumerate(chunks):
            meta = {**(c.metadata or {}), **base_meta, "heading_path": path, "heading_level": level}
            out.append(
                TextChunk(
                    content=c.content,
                    index=i,
                    start_char=c.start_char,
                    end_char=c.end_char,
                    metadata=meta,
                )
            )
        return out
