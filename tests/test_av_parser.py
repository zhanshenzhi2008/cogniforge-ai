"""Audio/video parser registration and ffmpeg/Go hooks (mocked)."""
from pathlib import Path

from services.rag.parsers import registry
from services.rag.parsers import av_parser


def test_registry_has_av_extensions():
    for ext in (".mp3", ".wav", ".mp4", ".webm", ".mov"):
        assert registry.get_parser(f"x{ext}") is not None


def test_extract_audio_wav_invokes_ffmpeg(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, capture_output=True, text=True, timeout=None):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"RIFF....WAVE")

        class R:
            returncode = 0
            stderr = ""
            stdout = ""

        return R()

    monkeypatch.setattr(av_parser.subprocess, "run", fake_run)
    out = tmp_path / "o.wav"
    av_parser.extract_audio_wav(str(tmp_path / "in.mp4"), str(out), 60)
    assert calls
    assert "ffmpeg" in calls[0][0]
    assert "-vn" in calls[0]
    assert out.exists()


def test_transcribe_via_go_unwraps_envelope(monkeypatch, tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"xx")

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"code": 2000, "data": {"text": "你好世界", "language": "zh"}}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, files=None, data=None):
            assert url.endswith("/api/v1/audio/transcriptions")
            return FakeResp()

    monkeypatch.setattr(av_parser.httpx, "Client", FakeClient)
    monkeypatch.setenv("COGNIFORGE_API_URL", "http://go:8080")
    got = av_parser.transcribe_via_go(str(wav))
    assert got["text"] == "你好世界"
