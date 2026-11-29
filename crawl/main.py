"""
Crawl4AI 抓取服务：POST /fetch → {title, markdown}（与 Go webfetch 契约一致）。

- 默认：AsyncWebCrawler（需 Dockerfile.crawl / Playwright）
- CRAWL4AI_STUB=1：不启浏览器，返回联调占位 Markdown
"""
from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl

app = FastAPI(title="cogniforge-crawl", version="0.2.0")

STUB_MODE = os.getenv("CRAWL4AI_STUB", "").strip() in ("1", "true", "TRUE", "yes")


class FetchRequest(BaseModel):
    url: HttpUrl


def _as_markdown(md: Any) -> str:
    if md is None:
        return ""
    if isinstance(md, str):
        return md.strip()
    for attr in ("raw_markdown", "fit_markdown", "markdown_with_citations"):
        v = getattr(md, attr, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return str(md).strip()


def _stub_payload(url: str) -> dict:
    return {
        "title": "Crawl4AI stub",
        "markdown": (
            f"# Crawl4AI stub\n\n"
            f"Requested: `{url}`\n\n"
            f"_Set CRAWL4AI_STUB=0 and use Dockerfile.crawl for real crawls._\n"
        ),
        "mode": "stub",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": "stub" if STUB_MODE else "crawl4ai",
    }


@app.post("/fetch")
async def fetch(req: FetchRequest):
    url = str(req.url)
    if STUB_MODE:
        return _stub_payload(url)

    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=f"crawl4ai not installed; set CRAWL4AI_STUB=1 for stub mode: {e}",
        ) from e

    browser_conf = BrowserConfig(headless=True)
    run_conf = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)

    try:
        async with AsyncWebCrawler(config=browser_conf) as crawler:
            result = await crawler.arun(url=url, config=run_conf)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"crawl failed: {e}") from e

    if not getattr(result, "success", True):
        err = getattr(result, "error_message", None) or "crawl unsuccessful"
        raise HTTPException(status_code=502, detail=err)

    md = _as_markdown(getattr(result, "markdown", None))
    if not md:
        raise HTTPException(status_code=502, detail="empty markdown")

    title = ""
    meta = getattr(result, "metadata", None) or {}
    if isinstance(meta, dict):
        title = str(meta.get("title") or meta.get("og:title") or "").strip()

    return {"title": title or "Crawl4AI", "markdown": md, "mode": "crawl4ai"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8087, reload=False)
