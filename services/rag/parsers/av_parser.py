"""
Audio / video → text via ffmpeg extract + Go /api/v1/audio/transcriptions.
Video uses audio track only (no OCR).
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import httpx

from .base import BaseParser, ParsedDocument

logger = logging.getLogger(__name__)

SUCCESS_CODE = 2000

AUDIO_EXTS = [".mp3", ".wav", ".m4a", ".ogg", ".flac"]
VIDEO_EXTS = [".mp4", ".webm", ".mov"]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return max(1, int(str(raw).strip()))
    except ValueError:
        return default


def extract_audio_wav(src: str, dest_wav: str, max_duration_sec: int) -> None:
    """Extract mono 16kHz wav with ffmpeg. Raises on failure."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        src,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-t",
        str(max_duration_sec),
        "-f",
        "wav",
        dest_wav,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max_duration_sec + 120)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"ffmpeg failed: {err[-800:]}")


def transcribe_via_go(wav_path: str, language: str = "") -> dict:
    api_url = (os.getenv("COGNIFORGE_API_URL") or "http://localhost:8080").rstrip("/")
    url = f"{api_url}/api/v1/audio/transcriptions"
    timeout = float(os.getenv("RAG_ASR_TIMEOUT_SEC") or "600")
    data = {}
    if language.strip():
        data["language"] = language.strip()
    with open(wav_path, "rb") as f:
        files = {"file": ("audio.wav", f, "audio/wav")}
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, files=files, data=data)
    resp.raise_for_status()
    body = resp.json()
    data_obj = body
    if isinstance(body, dict) and "code" in body:
        if body.get("code") != SUCCESS_CODE:
            err = body.get("error") or body.get("message") or body
            raise RuntimeError(f"Go ASR error: {err}")
        data_obj = body.get("data") or {}
    if not isinstance(data_obj, dict):
        raise RuntimeError(f"unexpected Go ASR payload: {body!r}")
    text = (data_obj.get("text") or "").strip()
    if not text:
        raise RuntimeError("ASR returned empty text")
    return data_obj


class AVParser(BaseParser):
    """Parse audio/video into transcript text."""

    SUPPORTED_EXTENSIONS: List[str] = AUDIO_EXTS + VIDEO_EXTS

    def __init__(self, media_kind: str = "audio"):
        self.media_kind = media_kind  # audio | video

    def parse(self, file_path: str) -> ParsedDocument:
        text = self.extract_text(file_path)
        return ParsedDocument(
            content=text,
            metadata={"source": file_path, "type": self.media_kind, "asr": True},
            pages=0,
        )

    def extract_text(self, file_path: str) -> str:
        max_dur = _env_int("RAG_AV_MAX_DURATION_SEC", 1800)
        with tempfile.TemporaryDirectory(prefix="cf-asr-") as tmp:
            wav = str(Path(tmp) / "track.wav")
            logger.info("Extracting audio for ASR path=%s kind=%s", file_path, self.media_kind)
            extract_audio_wav(file_path, wav, max_dur)
            result = transcribe_via_go(wav)
            return result["text"]


class AudioParser(AVParser):
    SUPPORTED_EXTENSIONS = list(AUDIO_EXTS)

    def __init__(self):
        super().__init__(media_kind="audio")


class VideoParser(AVParser):
    SUPPORTED_EXTENSIONS = list(VIDEO_EXTS)

    def __init__(self):
        super().__init__(media_kind="video")
