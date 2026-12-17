"""
Rule-based split-mode recommendations (no LLM).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

from .splitters.structure_splitter import extract_heading_markers

_PARA_SPLIT = re.compile(r"\n\s*\n+")


@dataclass
class SplitRecommendation:
    split_mode: str
    chunk_size: int
    chunk_overlap: int
    reason: str
    score: float


@dataclass
class TextFeatures:
    filename: str
    extension: str
    char_count: int
    heading_count: int
    avg_paragraph_len: float
    separator_hits: int
    looks_html: bool
    looks_markdown: bool


def analyze_text_features(
    text: str,
    filename: str = "",
    preferred_separator: str = "\n\n",
) -> TextFeatures:
    name = filename or ""
    ext = Path(name).suffix.lower().lstrip(".") if name else ""
    sample = text[:200_000] if text else ""
    headings = extract_heading_markers(sample)
    paras = [p for p in _PARA_SPLIT.split(sample) if p.strip()]
    avg_para = (sum(len(p) for p in paras) / len(paras)) if paras else float(len(sample))
    sep = preferred_separator if preferred_separator is not None else "\n\n"
    sep_hits = sample.count(sep) if sep else 0
    lower_name = name.lower()
    looks_html = ext in ("html", "htm") or bool(
        re.search(r"</?(?:html|body|div|p|h[1-6])\b", sample[:4000], re.I)
    )
    looks_md = ext in ("md", "markdown") or len(headings) >= 1
    return TextFeatures(
        filename=name,
        extension=ext,
        char_count=len(text or ""),
        heading_count=len(headings),
        avg_paragraph_len=avg_para,
        separator_hits=sep_hits,
        looks_html=looks_html,
        looks_markdown=looks_md,
    )


def recommend_split_modes(
    text: str,
    filename: str = "",
    preferred_separator: str = "\n\n",
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[dict]:
    """Return 2–3 recommendations sorted by score desc."""
    feats = analyze_text_features(text, filename, preferred_separator)
    size = int(chunk_size) if chunk_size else 512
    size = max(64, min(size, 4000))
    overlap = int(chunk_overlap) if chunk_overlap is not None else 50
    overlap = max(0, min(overlap, size - 1))

    reason_size = ""
    if feats.avg_paragraph_len and feats.avg_paragraph_len < 200 and size > 256:
        size = 256
        overlap = min(overlap, 40)
        reason_size = "段落偏短，建议块大小 256。"

    cands: List[SplitRecommendation] = []

    structured = feats.heading_count >= 2 or (
        feats.heading_count >= 1 and (feats.looks_markdown or feats.looks_html)
    )
    if structured:
        why = f"检测到约 {feats.heading_count} 个标题，适合先按结构再递归切。"
        if reason_size:
            why = f"{why}{reason_size}"
        cands.append(
            SplitRecommendation("structure", size, overlap, why, 0.95)
        )
        cands.append(
            SplitRecommendation(
                "recursive",
                size,
                overlap,
                "通用智能递归，作对照或无结构时的兜底。",
                0.75,
            )
        )
        if (
            preferred_separator
            and preferred_separator not in ("\n\n", "\n")
            and feats.separator_hits >= 3
        ):
            cands.append(
                SplitRecommendation(
                    "separator",
                    size,
                    overlap,
                    "正文里自定义分隔符出现较多，可按分隔符打包。",
                    0.55,
                )
            )
        else:
            cands.append(
                SplitRecommendation(
                    "fixed",
                    size,
                    overlap,
                    "固定长度硬切，仅作对照。",
                    0.35,
                )
            )
    elif (
        preferred_separator
        and preferred_separator not in ("\n\n", "\n")
        and feats.separator_hits >= 5
    ):
        # Only prefer separator when user chose a non-default delimiter (e.g. ---)
        why = f"自定义分隔符出现约 {feats.separator_hits} 次，优先按分隔符。"
        if reason_size:
            why = f"{why}{reason_size}"
        cands.append(SplitRecommendation("separator", size, overlap, why, 0.9))
        cands.append(
            SplitRecommendation(
                "recursive", size, overlap, "智能递归，段落边界更稳。", 0.8
            )
        )
        cands.append(
            SplitRecommendation("fixed", size, overlap, "固定长度对照。", 0.4)
        )
    else:
        why = "标题很少或没有，推荐智能递归。"
        if feats.extension in ("pdf",) or not feats.extension:
            why = "偏纯文本/扫描抽取结果，推荐智能递归。"
        if reason_size:
            why = f"{why}{reason_size}"
        cands.append(SplitRecommendation("recursive", size, overlap, why, 0.9))
        cands.append(
            SplitRecommendation(
                "fixed", size, overlap, "固定长度，边界可能生硬。", 0.55
            )
        )
        if feats.heading_count == 1:
            cands.insert(
                1,
                SplitRecommendation(
                    "structure",
                    size,
                    overlap,
                    "仅少量标题，结构切可选。",
                    0.65,
                ),
            )
        elif (
            preferred_separator
            and preferred_separator not in ("\n\n", "\n")
            and feats.separator_hits >= 2
        ):
            cands.append(
                SplitRecommendation(
                    "separator",
                    size,
                    overlap,
                    "自定义分隔符偶发，可按需试用。",
                    0.5,
                )
            )
        else:
            cands.append(
                SplitRecommendation(
                    "structure",
                    size,
                    overlap,
                    "若文档其实有标题层级，可试结构切。",
                    0.35,
                )
            )

    # unique by mode, keep highest score, top 3
    by_mode = {}
    for c in cands:
        prev = by_mode.get(c.split_mode)
        if prev is None or c.score > prev.score:
            by_mode[c.split_mode] = c
    ranked = sorted(by_mode.values(), key=lambda x: x.score, reverse=True)[:3]
    return [asdict(r) for r in ranked]
