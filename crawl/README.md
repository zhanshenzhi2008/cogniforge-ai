# crawl/ — Crawl4AI 接线桩

切片 1：只提供 `/health` 与 `/fetch` 契约，便于 Go `engine=crawl4ai` + `CRAWL4AI_URL` 联调。

```bash
cd crawl
pip install fastapi uvicorn
uvicorn main:app --host 0.0.0.0 --port 8087
# Go 侧：CRAWL4AI_URL=http://127.0.0.1:8087
```

后续切片：`Dockerfile.crawl`、compose 第二服务、真实 Crawl4AI 依赖。