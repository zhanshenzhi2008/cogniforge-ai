"""GoEmbedder passes provider_id when set."""
from services.rag.embedding.go_embedder import GoEmbedder


def test_embed_batch_includes_provider_id(monkeypatch):
    emb = GoEmbedder(api_url="http://example.invalid")
    emb.provider_id = "prov-123"
    captured = {}

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "code": 2000,
                "data": {
                    "data": [
                        {"index": 0, "embedding": [0.1, 0.2]},
                    ]
                },
            }

    def fake_post(url, json=None):
        captured["url"] = url
        captured["json"] = json
        return FakeResp()

    monkeypatch.setattr(emb._client, "post", fake_post)
    out = emb.embed_batch(["hi"])
    assert out == [[0.1, 0.2]]
    assert captured["json"]["provider_id"] == "prov-123"
    assert captured["json"]["input"] == ["hi"]


def test_embed_batch_omits_provider_id_when_empty(monkeypatch):
    emb = GoEmbedder(api_url="http://example.invalid")
    emb.provider_id = None
    captured = {}

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"code": 2000, "data": {"data": [{"index": 0, "embedding": [1.0]}]}}

    monkeypatch.setattr(emb._client, "post", lambda url, json=None: captured.update(json=json) or FakeResp())
    emb.embed_batch(["x"])
    assert "provider_id" not in captured["json"]
