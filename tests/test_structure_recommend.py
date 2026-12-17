"""Structure splitter + rule-based recommend + compare preview."""
from services.rag.document_processor import DocumentProcessor
from services.rag.recommend import recommend_split_modes
from services.rag.splitters.factory import create_splitter
from services.rag.splitters.structure_splitter import StructureHeaderSplitter


MD_SAMPLE = """# 简介

这是简介段落，说明产品做什么。

## 安装

请先安装依赖，然后运行服务。这里再写一些填充文字让段落稍微长一点。

## 使用

### 快速开始

第一步打开控制台。第二步创建知识库。

### 进阶

还可以调切分参数。
"""


def test_structure_heading_path():
    sp = StructureHeaderSplitter(chunk_size=80, overlap=10)
    chunks = sp.split(MD_SAMPLE)
    assert chunks
    paths = { (c.metadata or {}).get("heading_path") for c in chunks }
    assert any(p and "安装" in p for p in paths)
    assert any(p and "快速开始" in p for p in paths)
    # nested path
    assert any(p == "使用 > 快速开始" or (p and p.endswith("快速开始")) for p in paths)


def test_structure_no_heading_equals_recursive():
    text = "没有标题的长文。" * 40
    a = create_splitter("structure", 64, 8).split(text)
    b = create_splitter("recursive", 64, 8).split(text)
    assert [c.content for c in a] == [c.content for c in b]
    assert all((c.metadata or {}).get("heading_level") == 0 for c in a)


def test_recommend_md_prefers_structure():
    recs = recommend_split_modes(MD_SAMPLE, filename="guide.md")
    modes = [r["split_mode"] for r in recs]
    assert "structure" in modes[:2]
    assert recs[0]["split_mode"] == "structure"


def test_recommend_plain_prefers_recursive():
    text = ("这是一段很长的没有标题的说明文字，用来模拟纯文本入库。" * 8) + "\n\n"
    text = text * 5
    recs = recommend_split_modes(text, filename="notes.txt")
    assert recs[0]["split_mode"] == "recursive"
    assert "structure" not in [r["split_mode"] for r in recs[:1]]


def test_preview_compare_modes(tmp_path):
    p = tmp_path / "guide.md"
    p.write_text(MD_SAMPLE, encoding="utf-8")
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.chunk_size = 80
    proc.chunk_overlap = 10
    data = DocumentProcessor.preview_compare(
        proc,
        file_path=str(p),
        modes=["structure", "recursive", "fixed"],
        chunk_size=80,
        chunk_overlap=10,
        max_chunks=5,
    )
    assert data["char_count"] > 0
    assert len(data["comparisons"]) == 3
    modes = [c["split_mode"] for c in data["comparisons"]]
    assert modes == ["structure", "recursive", "fixed"]
    for c in data["comparisons"]:
        assert "metrics" in c
        assert c["total_chunks"] >= 1


def test_factory_structure_alias():
    sp = create_splitter("header_recursive", 100, 10)
    assert isinstance(sp, StructureHeaderSplitter)
