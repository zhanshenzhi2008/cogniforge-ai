# crawl/ — Crawl4AI 服务

契约（Go `engine=crawl4ai` + `CRAWL4AI_URL`）：

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | `{status, mode}` |
| POST | `/fetch` | body `{url}` → `{title, markdown, mode}` |

## 本地 stub（无浏览器）

```bash
cd crawl
pip install fastapi uvicorn pydantic
CRAWL4AI_STUB=1 uvicorn main:app --host 0.0.0.0 --port 8087
```

## 真爬虫镜像

```bash
# 在 cogniforge-ai 仓根
docker build -f Dockerfile.crawl -t cogniforge-crawl:local .
docker run --rm -p 8087:8087 cogniforge-crawl:local
```

生产：见同仓 `docker-compose-ai.yml` 服务 `cogniforge-crawl`；Go `.env` 设  
`CRAWL4AI_URL=http://cogniforge-crawl:8087`。
