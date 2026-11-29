"""
Crawl4AI 接线桩（切片 1）：仅契约联调，不装 Playwright / crawl4ai。
真爬虫镜像与 compose 第二服务见后续切片。
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, HttpUrl

app = FastAPI(title="cogniforge-crawl-stub", version="0.1.0")


class FetchRequest(BaseModel):
    url: HttpUrl


@app.get("/health")
def health():
    return {"status": "ok", "mode": "stub"}


@app.post("/fetch")
def fetch(req: FetchRequest):
    url = str(req.url)
    return {
        "title": "Crawl4AI stub",
        "markdown": (
            f"# Crawl4AI stub\n\n"
            f"Requested: `{url}`\n\n"
            f"_This is a contract stub. Replace with real Crawl4AI container later._\n"
        ),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8087, reload=False)
