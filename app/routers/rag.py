"""
RAG Service Router
"""
import json
import logging
import os
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File, Body
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, List

from services.rag import DocumentProcessor
from app.tracing import get_current_trace_id


def _sse_bytes(event: str, data: dict) -> bytes:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag", tags=["RAG"])

# Global processor instance (set by main.py)
_processor: Optional[DocumentProcessor] = None

# Base directory for resolving relative file paths
UPLOAD_BASE_DIR = os.getenv("UPLOAD_BASE_DIR", "")


def set_processor(processor: DocumentProcessor):
    """Set the global document processor."""
    global _processor
    _processor = processor


def resolve_file_path(file_path: str) -> str:
    """把 Go 传来的上传路径解析成 AI 容器内可读路径。

    Go 常存相对路径 ``uploads/documents/...``；生产 .env 可能把
    ``UPLOAD_BASE_DIR`` 写成宿主机 ``/opt/data/cogniforge/...``，
    与 compose 挂载的 ``/app/uploads`` 不一致。这里统一映射到容器挂载点。
    """
    raw = (file_path or "").strip()
    if not raw:
        return raw

    container_uploads = Path("/app/uploads")
    s = raw.replace("\\", "/")

    # 宿主机 / 旧配置绝对路径 → /app/uploads/...
    for prefix in (
        "/opt/project/cogniforge/data/uploads",
        "/opt/data/cogniforge/uploads",
        "/opt/data/cogniforge",
        "/app/uploads",
    ):
        if s == prefix or s.startswith(prefix + "/"):
            rest = s[len(prefix):].lstrip("/")
            if rest.startswith("uploads/"):
                rest = rest[len("uploads/"):]
            resolved = container_uploads / rest if rest else container_uploads
            logger.debug("Remapped upload path %s -> %s", raw, resolved)
            return str(resolved)

    # 任意 .../uploads/xxx → /app/uploads/xxx
    marker = "/uploads/"
    if marker in s:
        rest = s.split(marker, 1)[1]
        resolved = container_uploads / rest
        logger.debug("Remapped by uploads marker %s -> %s", raw, resolved)
        return str(resolved)

    path = Path(s)
    if path.is_absolute():
        return s

    if s.startswith("uploads/"):
        resolved = container_uploads / s[len("uploads/"):]
        logger.debug("Resolved relative upload path %s -> %s", raw, resolved)
        return str(resolved)

    if UPLOAD_BASE_DIR:
        base = Path(UPLOAD_BASE_DIR)
        # 若 base 仍是宿主机路径，改用容器挂载
        if str(base).startswith("/opt/data/cogniforge") or str(base).startswith(
            "/opt/project/cogniforge"
        ):
            base = container_uploads
        resolved = base / s
        logger.debug("Resolved relative path %s -> %s", raw, resolved)
        return str(resolved)

    return str(container_uploads / s)


class ProcessRequest(BaseModel):
    file_path: str
    document_id: str
    collection_name: str
    metadata: Optional[dict] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    split_mode: Optional[str] = "recursive"
    separator: Optional[str] = None
    embedding_provider_id: Optional[str] = None


class PreviewRequest(BaseModel):
    file_path: str
    chunk_size: Optional[int] = 512
    chunk_overlap: Optional[int] = 50
    split_mode: Optional[str] = "recursive"
    separator: Optional[str] = None
    max_chunks: Optional[int] = 20


class RecommendRequest(BaseModel):
    file_path: str
    chunk_size: Optional[int] = 512
    chunk_overlap: Optional[int] = 50
    separator: Optional[str] = None


class ComparePreviewRequest(BaseModel):
    file_path: str
    modes: Optional[List[str]] = None
    chunk_size: Optional[int] = 512
    chunk_overlap: Optional[int] = 50
    separator: Optional[str] = None
    max_chunks: Optional[int] = 10


class SearchRequest(BaseModel):
    query: str
    collection_name: str
    top_k: int = 5
    min_score: float = 0.0
    # Go 侧生命周期/密级允许列表；None=不过滤；[]=无命中（短路）
    document_ids: Optional[List[str]] = None
    use_mmr: bool = False
    mmr_lambda: float = 0.5
    search_mode: Optional[str] = "semantic"
    hybrid_semantic_weight: Optional[float] = 0.7
    # Go 侧可能传 rerank；Python 检索不执行外部 Rerank（由 Go 完成）
    rerank: Optional[bool] = None
    rerank_provider_id: Optional[str] = None
    embedding_provider_id: Optional[str] = None


class SearchResult(BaseModel):
    chunk_id: str
    content: str
    score: float
    metadata: dict


@router.get("/health")
async def rag_health():
    """Health check for RAG service."""
    return {
        "status": "ok",
        "processor_ready": _processor is not None,
        "trace_id": get_current_trace_id(),
    }


@router.post("/process")
async def process_document(request: ProcessRequest):
    """Process a document and store its vectors."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")

    # Resolve file path (relative to UPLOAD_BASE_DIR if set)
    resolved_path = resolve_file_path(request.file_path)
    logger.info(f"Processing document from path: {resolved_path}")

    try:
        result = _processor.process_document(
            file_path=resolved_path,
            document_id=request.document_id,
            collection_name=request.collection_name,
            metadata=request.metadata,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            split_mode=request.split_mode or "recursive",
            separator=request.separator,
            embedding_provider_id=request.embedding_provider_id,
        )

        return {
            "success": result.success,
            "document_id": result.document_id,
            "chunks_created": len(result.chunks),
            "error": result.error,
            "trace_id": get_current_trace_id(),
        }
    except Exception as e:
        logger.error(f"Error processing document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/preview")
async def preview_chunks(request: PreviewRequest):
    """Parse + split only; used by upload UI to preview chunks."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")

    resolved_path = resolve_file_path(request.file_path)
    if not Path(resolved_path).is_file():
        logger.error("Preview file missing: raw=%s resolved=%s", request.file_path, resolved_path)
        raise HTTPException(
            status_code=400,
            detail=f"预览文件不存在或 AI 读不到上传目录: {resolved_path}",
        )
    try:
        data = _processor.preview_chunks(
            file_path=resolved_path,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            split_mode=request.split_mode or "recursive",
            separator=request.separator,
            max_chunks=request.max_chunks or 20,
        )
        data["trace_id"] = get_current_trace_id()
        return data
    except ImportError as e:
        logger.error(f"Preview missing dependency: {e}")
        raise HTTPException(status_code=500, detail=f"PDF 解析依赖缺失: {e}") from e
    except Exception as e:
        logger.error(f"Error previewing chunks: {e}")
        raise HTTPException(status_code=500, detail=f"预览分块失败: {e}") from e


@router.post("/preview/stream")
async def preview_chunks_stream(request: PreviewRequest):
    """SSE preview: phase / chunk / metrics / done|error."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")
    resolved_path = resolve_file_path(request.file_path)
    if not Path(resolved_path).is_file():
        raise HTTPException(
            status_code=400,
            detail=f"预览文件不存在或 AI 读不到上传目录: {resolved_path}",
        )

    def gen():
        for event, data in _processor.preview_chunks_events(
            file_path=resolved_path,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            split_mode=request.split_mode or "recursive",
            separator=request.separator,
            max_chunks=request.max_chunks or 20,
        ):
            yield _sse_bytes(event, data)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/recommend")
async def recommend_splits(request: RecommendRequest):
    """Rule-based split-mode recommendations (no LLM)."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")
    resolved_path = resolve_file_path(request.file_path)
    if not Path(resolved_path).is_file():
        raise HTTPException(
            status_code=400,
            detail=f"预览文件不存在或 AI 读不到上传目录: {resolved_path}",
        )
    try:
        data = _processor.recommend_splits(
            file_path=resolved_path,
            preferred_separator=request.separator,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        data["trace_id"] = get_current_trace_id()
        return data
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Error recommending splits: {e}")
        raise HTTPException(status_code=500, detail=f"推荐切分失败: {e}") from e


@router.post("/preview/compare")
async def preview_compare(request: ComparePreviewRequest):
    """Parse once; compare up to 3 split modes."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")
    resolved_path = resolve_file_path(request.file_path)
    if not Path(resolved_path).is_file():
        raise HTTPException(
            status_code=400,
            detail=f"预览文件不存在或 AI 读不到上传目录: {resolved_path}",
        )
    try:
        data = _processor.preview_compare(
            file_path=resolved_path,
            modes=request.modes,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            separator=request.separator,
            max_chunks=request.max_chunks or 10,
        )
        data["trace_id"] = get_current_trace_id()
        return data
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Error comparing previews: {e}")
        raise HTTPException(status_code=500, detail=f"对比预览失败: {e}") from e


@router.post("/process/stream")
async def process_document_stream(request: ProcessRequest):
    """SSE process: phase / chunk / embed_progress / metrics / done|error."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")
    resolved_path = resolve_file_path(request.file_path)

    def gen():
        for event, data in _processor.process_document_events(
            file_path=resolved_path,
            document_id=request.document_id,
            collection_name=request.collection_name,
            metadata=request.metadata,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            split_mode=request.split_mode or "recursive",
            separator=request.separator,
            embedding_provider_id=request.embedding_provider_id,
        ):
            yield _sse_bytes(event, data)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/search")
async def search_knowledge(request: SearchRequest):
    """Search the knowledge base for relevant documents."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")

    # 空允许列表：策略下无可召回文档，避免无谓 embedding / 扫描
    if request.document_ids is not None and len(request.document_ids) == 0:
        return {
            "query": request.query,
            "results": [],
            "total": 0,
            "trace_id": get_current_trace_id(),
        }

    try:
        hy = 0.7 if request.hybrid_semantic_weight is None else float(request.hybrid_semantic_weight)
        # 若后续还要 Rerank，多取一些候选给 Go
        top_k = int(request.top_k)
        if request.rerank:
            top_k = max(top_k, min(top_k * 3, 30))
        results = _processor.search(
            query=request.query,
            collection_name=request.collection_name,
            top_k=top_k,
            min_score=request.min_score,
            document_ids=request.document_ids,
            use_mmr=bool(request.use_mmr),
            mmr_lambda=float(request.mmr_lambda),
            search_mode=request.search_mode or "semantic",
            hybrid_semantic_weight=hy,
            embedding_provider_id=request.embedding_provider_id,
        )

        return {
            "query": request.query,
            "results": results,
            "total": len(results),
            "trace_id": get_current_trace_id(),
        }
    except Exception as e:
        logger.error(f"Error searching knowledge base: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload")
async def upload_and_process(
    file: UploadFile = File(...),
    document_id: str = Body(...),
    collection_name: str = Body(...),
):
    """Upload a file and process it."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")

    import tempfile
    import shutil

    with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        result = _processor.process_document(
            file_path=temp_path,
            document_id=document_id,
            collection_name=collection_name,
            metadata={"filename": file.filename, "content_type": file.content_type}
        )

        return {
            "success": result.success,
            "document_id": result.document_id,
            "chunks_created": len(result.chunks),
            "error": result.error,
            "trace_id": get_current_trace_id(),
        }
    except Exception as e:
        logger.error(f"Error processing upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        import os
        os.unlink(temp_path)


@router.delete("/{collection_name}/{document_id}")
async def delete_document(collection_name: str, document_id: str):
    """Delete all chunks for a document from a collection."""
    if not _processor:
        raise HTTPException(status_code=503, detail="RAG processor not initialized")

    try:
        count = _processor.delete_document(document_id, collection_name)
        return {
            "success": True,
            "document_id": document_id,
            "chunks_deleted": count,
            "trace_id": get_current_trace_id(),
        }
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))
