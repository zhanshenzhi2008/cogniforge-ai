"""
Document processing service.
"""
import logging
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

from pathlib import Path

from .chunk_metrics import compute_chunk_metrics
from .cleaning import clean_header_footer_noise
from .parsers import registry as parser_registry
from .recommend import recommend_split_modes
from .splitters.factory import create_splitter
from .embedding import create_embedder, BaseEmbedder
from .vector_store import create_vector_store, BaseVectorStore, VectorEntry
from .vector_store.base import SearchResult as VSSearchResult

logger = logging.getLogger(__name__)


def _sse_pair(event: str, data: dict) -> Tuple[str, dict]:
    return event, data


def _content_after_clean(parsed_content: Optional[str]) -> str:
    raw = (parsed_content or "").strip()
    if not raw:
        return ""
    return clean_header_footer_noise(raw).strip()


class _EmbedProviderScope:
    """Temporarily set GoEmbedder.provider_id for one ingest/search."""

    def __init__(self, embedder, provider_id: Optional[str]):
        self.embedder = embedder
        self.provider_id = (provider_id or "").strip() or None
        self._prev = None

    def __enter__(self):
        if hasattr(self.embedder, "provider_id"):
            self._prev = getattr(self.embedder, "provider_id", None)
            self.embedder.provider_id = self.provider_id
        return self

    def __exit__(self, *args):
        if hasattr(self.embedder, "provider_id"):
            self.embedder.provider_id = self._prev


@dataclass
class ChunkResult:
    """Result of chunking a document."""
    chunk_id: str
    content: str
    index: int
    metadata: dict


@dataclass
class ProcessingResult:
    """Result of processing a document."""
    document_id: str
    file_path: str
    chunks: List[ChunkResult]
    success: bool
    error: Optional[str] = None


class DocumentProcessor:
    """Service for processing documents through the RAG pipeline."""

    def __init__(
        self,
        embedder_type: str = "go",
        vector_store_type: str = "pgvector",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        **embedder_kwargs
    ):
        self.embedder: BaseEmbedder = create_embedder(embedder_type, **embedder_kwargs)
        self.vector_store: BaseVectorStore = create_vector_store(vector_store_type)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def connect(self) -> None:
        """Connect to the vector store."""
        self.vector_store.connect()

    def disconnect(self) -> None:
        """Disconnect from the vector store."""
        self.vector_store.disconnect()

    def _build_chunks(
        self,
        content: str,
        document_id: str,
        source: str,
        metadata: Optional[dict] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        split_mode: str = "recursive",
        separator: Optional[str] = None,
    ) -> List[ChunkResult]:
        size = chunk_size if chunk_size is not None else self.chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap
        splitter = create_splitter(split_mode, size, overlap, separator)
        text_chunks = splitter.split(
            content,
            {
                "document_id": document_id,
                "source": source,
                **(metadata or {}),
            },
        )
        chunks: List[ChunkResult] = []
        for i, tc in enumerate(text_chunks):
            chunks.append(
                ChunkResult(
                    chunk_id=f"{document_id}_chunk_{i}",
                    content=tc.content,
                    index=i,
                    metadata=tc.metadata,
                )
            )
        return chunks

    def preview_chunks(
        self,
        file_path: str,
        document_id: str = "preview",
        metadata: dict = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        split_mode: str = "recursive",
        separator: Optional[str] = None,
        max_chunks: int = 20,
    ) -> dict:
        """Parse + split only (no embedding). Used by upload UI preview."""
        parsed = parser_registry.parse(file_path)
        content = _content_after_clean(parsed.content)
        if not content:
            raise ValueError(
                "未能从文件提取文字（扫描版 PDF / 空文件无法预览分块，请换可复制文字的 PDF 或 TXT/MD）"
            )
        chunks = self._build_chunks(
            content=content,
            document_id=document_id,
            source=file_path,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            split_mode=split_mode,
            separator=separator,
        )
        preview = chunks[: max(1, min(max_chunks, 50))]
        metrics = compute_chunk_metrics([c.content for c in chunks])
        return {
            "total_chunks": len(chunks),
            "preview_count": len(preview),
            "char_count": len(content),
            "metrics": metrics,
            "chunks": [self._preview_item(c) for c in preview],
        }

    @staticmethod
    def _preview_item(c: ChunkResult) -> dict:
        item = {
            "index": c.index,
            "content": c.content,
            "char_count": len(c.content),
        }
        meta = c.metadata or {}
        path = meta.get("heading_path")
        if path:
            item["heading_path"] = path
        level = meta.get("heading_level")
        if level is not None and level != "":
            item["heading_level"] = level
        return item

    def _parse_clean(self, file_path: str) -> str:
        parsed = parser_registry.parse(file_path)
        content = _content_after_clean(parsed.content)
        if not content:
            raise ValueError(
                "未能从文件提取文字（扫描版 PDF / 空文件无法预览分块，请换可复制文字的 PDF 或 TXT/MD）"
            )
        return content

    def recommend_splits(
        self,
        file_path: str,
        preferred_separator: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> dict:
        """Rule-based split recommendations for a file."""
        content = self._parse_clean(file_path)
        recs = recommend_split_modes(
            content,
            filename=Path(file_path).name,
            preferred_separator=preferred_separator if preferred_separator is not None else "\n\n",
            chunk_size=chunk_size if chunk_size is not None else self.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.chunk_overlap,
        )
        return {
            "char_count": len(content),
            "recommendations": recs,
            "default_mode": recs[0]["split_mode"] if recs else "recursive",
        }

    def preview_compare(
        self,
        file_path: str,
        modes: Optional[List[str]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separator: Optional[str] = None,
        max_chunks: int = 20,
        document_id: str = "preview",
        metadata: dict = None,
    ) -> dict:
        """Parse once; split with up to 3 modes for side-by-side metrics."""
        content = self._parse_clean(file_path)
        size = chunk_size if chunk_size is not None else self.chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap
        raw_modes = modes or []
        cleaned: List[str] = []
        for m in raw_modes:
            mode = (m or "").strip().lower()
            if not mode:
                continue
            if mode in ("header_recursive", "header"):
                mode = "structure"
            if mode not in cleaned:
                cleaned.append(mode)
            if len(cleaned) >= 3:
                break
        if not cleaned:
            cleaned = ["recursive"]

        limit = max(1, min(max_chunks, 50))
        comparisons = []
        for mode in cleaned:
            chunks = self._build_chunks(
                content=content,
                document_id=document_id,
                source=file_path,
                metadata=metadata,
                chunk_size=size,
                chunk_overlap=overlap,
                split_mode=mode,
                separator=separator,
            )
            metrics = compute_chunk_metrics([c.content for c in chunks])
            preview = chunks[:limit]
            comparisons.append(
                {
                    "split_mode": mode,
                    "total_chunks": len(chunks),
                    "preview_count": len(preview),
                    "metrics": metrics,
                    "chunks": [self._preview_item(c) for c in preview],
                }
            )
        return {
            "char_count": len(content),
            "comparisons": comparisons,
        }

    def preview_chunks_events(
        self,
        file_path: str,
        document_id: str = "preview",
        metadata: dict = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        split_mode: str = "recursive",
        separator: Optional[str] = None,
        max_chunks: int = 20,
    ) -> Iterator[Tuple[str, dict]]:
        """Yield SSE (event, data) for preview: parse → split chunks → metrics → done."""
        try:
            yield _sse_pair("phase", {"phase": "parse"})
            parsed = parser_registry.parse(file_path)
            content = _content_after_clean(parsed.content)
            if not content:
                yield _sse_pair(
                    "error",
                    {
                        "message": "未能从文件提取文字（扫描版 PDF / 空文件无法预览分块，请换可复制文字的 PDF 或 TXT/MD）"
                    },
                )
                return
            yield _sse_pair("phase", {"phase": "split"})
            chunks = self._build_chunks(
                content=content,
                document_id=document_id,
                source=file_path,
                metadata=metadata,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                split_mode=split_mode,
                separator=separator,
            )
            limit = max(1, min(max_chunks, 50))
            for c in chunks[:limit]:
                yield _sse_pair("chunk", self._preview_item(c))
            metrics = compute_chunk_metrics([c.content for c in chunks])
            metrics["char_count"] = len(content)
            metrics["preview_count"] = min(limit, len(chunks))
            yield _sse_pair("metrics", metrics)
            yield _sse_pair("phase", {"phase": "done"})
        except Exception as e:
            logger.error("preview stream error: %s", e)
            yield _sse_pair("error", {"message": str(e)})

    def process_document(
        self,
        file_path: str,
        document_id: str,
        collection_name: str,
        metadata: dict = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        split_mode: str = "recursive",
        separator: Optional[str] = None,
        embedding_provider_id: Optional[str] = None,
    ) -> ProcessingResult:
        """Process a document through the full RAG pipeline."""
        try:
            with _EmbedProviderScope(self.embedder, embedding_provider_id):
                logger.info(f"Parsing document: {file_path}")
                parsed = parser_registry.parse(file_path)
                content = _content_after_clean(parsed.content)
                if not content:
                    raise ValueError(
                        "未能从文件提取文字（扫描版 PDF 若未装 Tesseract 可能抽不出字）"
                    )

                size = chunk_size if chunk_size is not None else self.chunk_size
                overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap
                logger.info(
                    "Splitting into chunks (mode=%s size=%s overlap=%s)",
                    split_mode,
                    size,
                    overlap,
                )
                meta = dict(metadata or {})
                if isinstance(parsed.metadata, dict):
                    if parsed.metadata.get("ocr_pages"):
                        meta["ocr_pages"] = parsed.metadata["ocr_pages"]
                chunks = self._build_chunks(
                    content=content,
                    document_id=document_id,
                    source=file_path,
                    metadata=meta,
                    chunk_size=size,
                    chunk_overlap=overlap,
                    split_mode=split_mode,
                    separator=separator,
                )

                logger.info(f"Generating embeddings for {len(chunks)} chunks")
                texts = [c.content for c in chunks]
                embeddings = self.embedder.embed_batch(texts)

                logger.info(f"Storing {len(chunks)} vectors in collection: {collection_name}")

                dimension = self.embedder.get_dimension()
                self.vector_store.create_collection(collection_name, dimension)

                entries = []
                for chunk, embedding in zip(chunks, embeddings):
                    entry = VectorEntry(
                        id=chunk.chunk_id,
                        vector=embedding,
                        text=chunk.content,
                        metadata={
                            "document_id": document_id,
                            "chunk_index": chunk.index,
                            **chunk.metadata
                        }
                    )
                    entries.append(entry)

                self.vector_store.insert_batch(collection_name, entries)

                logger.info(f"Successfully processed document {document_id}: {len(chunks)} chunks")

                return ProcessingResult(
                    document_id=document_id,
                    file_path=file_path,
                    chunks=chunks,
                    success=True
                )

        except Exception as e:
            logger.error(f"Error processing document {document_id}: {e}")
            return ProcessingResult(
                document_id=document_id,
                file_path=file_path,
                chunks=[],
                success=False,
                error=str(e)
            )

    def process_document_events(
        self,
        file_path: str,
        document_id: str,
        collection_name: str,
        metadata: dict = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        split_mode: str = "recursive",
        separator: Optional[str] = None,
        embedding_provider_id: Optional[str] = None,
    ) -> Iterator[Tuple[str, dict]]:
        """Yield SSE events while processing; same side effects as process_document."""
        try:
            with _EmbedProviderScope(self.embedder, embedding_provider_id):
                yield _sse_pair("phase", {"phase": "parse"})
                parsed = parser_registry.parse(file_path)
                content = _content_after_clean(parsed.content)
                if not content:
                    yield _sse_pair(
                        "error",
                        {"message": "未能从文件提取文字（扫描版 PDF 若未装 Tesseract 可能抽不出字）"},
                    )
                    return

                size = chunk_size if chunk_size is not None else self.chunk_size
                overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap
                yield _sse_pair("phase", {"phase": "split"})
                meta = dict(metadata or {})
                if isinstance(parsed.metadata, dict) and parsed.metadata.get("ocr_pages"):
                    meta["ocr_pages"] = parsed.metadata["ocr_pages"]
                chunks = self._build_chunks(
                    content=content,
                    document_id=document_id,
                    source=file_path,
                    metadata=meta,
                    chunk_size=size,
                    chunk_overlap=overlap,
                    split_mode=split_mode,
                    separator=separator,
                )
                for c in chunks:
                    yield _sse_pair(
                        "chunk",
                        {
                            "index": c.index,
                            "content": c.content[:200],
                            "char_count": len(c.content),
                            "total_hint": len(chunks),
                        },
                    )

                yield _sse_pair("phase", {"phase": "embed", "total": len(chunks)})
                texts = [c.content for c in chunks]
                embeddings = self.embedder.embed_batch(texts)
                for i in range(len(chunks)):
                    yield _sse_pair("embed_progress", {"embedded": i + 1, "total": len(chunks)})

                dimension = self.embedder.get_dimension()
                self.vector_store.create_collection(collection_name, dimension)
                entries = []
                for chunk, embedding in zip(chunks, embeddings):
                    entries.append(
                        VectorEntry(
                            id=chunk.chunk_id,
                            vector=embedding,
                            text=chunk.content,
                            metadata={
                                "document_id": document_id,
                                "chunk_index": chunk.index,
                                **chunk.metadata,
                            },
                        )
                    )
                self.vector_store.insert_batch(collection_name, entries)

                metrics = compute_chunk_metrics([c.content for c in chunks])
                metrics["chunks_created"] = len(chunks)
                yield _sse_pair("metrics", metrics)
                yield _sse_pair("phase", {"phase": "done", "chunks_created": len(chunks)})
        except Exception as e:
            logger.error("process stream error: %s", e)
            yield _sse_pair("error", {"message": str(e)})

    def search(
        self,
        query: str,
        collection_name: str,
        top_k: int = 5,
        min_score: float = 0.0,
        document_ids: Optional[List[str]] = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.5,
        search_mode: str = "semantic",
        hybrid_semantic_weight: float = 0.7,
        embedding_provider_id: Optional[str] = None,
    ) -> List[dict]:
        """Search for relevant document chunks.

        document_ids: when set, only chunks whose metadata.document_id is in the list.
        use_mmr: after vector Top fetch_k, diversify with Maximal Marginal Relevance.
        search_mode: semantic | keyword | hybrid
        """
        if document_ids is not None and len(document_ids) == 0:
            return []

        from .mmr import mmr_fetch_k, mmr_select

        mode = (search_mode or "semantic").lower()
        if mode in ("mix",):
            mode = "hybrid"
        if use_mmr:
            fetch_k = mmr_fetch_k(top_k)
        elif mode == "hybrid":
            fetch_k = max(top_k * 2, top_k)
        else:
            fetch_k = top_k

        query_embedding = None
        semantic_results = []
        keyword_results = []

        with _EmbedProviderScope(self.embedder, embedding_provider_id):
            if mode in ("semantic", "hybrid"):
                query_embedding = self.embedder.embed(query)
                semantic_results = self.vector_store.search(
                    collection_name=collection_name,
                    query_vector=query_embedding,
                    top_k=fetch_k,
                    document_ids=document_ids,
                    include_vectors=use_mmr,
                )
        if mode in ("keyword", "hybrid") and hasattr(self.vector_store, "keyword_search"):
            keyword_results = self.vector_store.keyword_search(
                collection_name=collection_name,
                query=query,
                top_k=fetch_k,
                document_ids=document_ids,
            )

        if mode == "keyword":
            results = keyword_results
        elif mode == "hybrid":
            w = hybrid_semantic_weight
            if w < 0:
                w = 0.0
            if w > 1:
                w = 1.0
            by_id = {}
            for r in semantic_results:
                by_id[r.id] = VSSearchResult(
                    id=r.id,
                    text=r.text,
                    score=w * float(r.score),
                    metadata=r.metadata,
                    vector=r.vector,
                )
            for r in keyword_results:
                if r.id in by_id:
                    by_id[r.id].score = by_id[r.id].score + (1.0 - w) * float(r.score)
                else:
                    by_id[r.id] = VSSearchResult(
                        id=r.id,
                        text=r.text,
                        score=(1.0 - w) * float(r.score),
                        metadata=r.metadata,
                        vector=getattr(r, "vector", None),
                    )
            results = sorted(by_id.values(), key=lambda x: x.score, reverse=True)
        else:
            results = semantic_results

        filtered = [r for r in results if r.score >= min_score]

        if use_mmr and filtered and query_embedding is not None:
            with_vec = [r for r in filtered if r.vector]
            without_vec = [r for r in filtered if not r.vector]
            if with_vec:
                selected = mmr_select(
                    query_vector=query_embedding,
                    items=with_vec,
                    vectors=[r.vector for r in with_vec],
                    top_k=top_k,
                    lambda_mult=mmr_lambda,
                    relevance_scores=[r.score for r in with_vec],
                )
                filtered = selected
                if len(filtered) < top_k and without_vec:
                    need = top_k - len(filtered)
                    filtered = filtered + without_vec[:need]
            else:
                filtered = filtered[:top_k]
        else:
            filtered = filtered[:top_k]

        return [
            {
                "chunk_id": r.id,
                "content": r.text,
                "score": r.score,
                "metadata": r.metadata
            }
            for r in filtered
        ]

    def delete_document(self, document_id: str, collection_name: str) -> int:
        """Delete all chunks for a document."""
        logger.info(f"Deleting document {document_id} from {collection_name}")
        return 0
