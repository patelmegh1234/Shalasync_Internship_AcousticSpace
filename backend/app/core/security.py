"""Security guards, magic-byte file verification, headers middleware, and auth."""

from __future__ import annotations

import hmac
import re
import uuid
from collections.abc import Callable

from fastapi import Header, HTTPException, Request, Response, status
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import get_settings

limiter = Limiter(key_func=get_remote_address)

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")

# Allowed audio magic signatures
ALLOWED_AUDIO_SIGNATURES = ("wav", "mp3", "flac", "ogg")


def detect_audio_format(header_bytes: bytes) -> str | None:
    """Identify audio container strictly from magic bytes, never file extension."""
    if len(header_bytes) < 12:
        return None
    if header_bytes[:4] == b"RIFF" and header_bytes[8:12] == b"WAVE":
        return "wav"
    if header_bytes[:3] == b"ID3":
        return "mp3"
    # Raw MPEG ADTS/MP3 frame sync (11 set bits: 0xFFE0)
    if header_bytes[0] == 0xFF and (header_bytes[1] & 0xE0) == 0xE0:
        return "mp3"
    if header_bytes[:4] == b"fLaC":
        return "flac"
    if header_bytes[:4] == b"OggS":
        return "ogg"
    return None


def validate_audio_upload(raw_bytes: bytes, filename: str | None) -> tuple[str, str]:
    """Validate byte ceiling, non-empty payload, filename safety, and magic bytes."""
    settings = get_settings()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty audio payload rejected.",
        )
    if len(raw_bytes) > settings.max_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio exceeds {settings.max_file_bytes // (1024 * 1024)} MB safety limit.",
        )

    detected_fmt = detect_audio_format(raw_bytes[:64])
    if detected_fmt not in ALLOWED_AUDIO_SIGNATURES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                "Magic-byte verification failed. Only genuine WAV, MP3, FLAC, or OGG containers are accepted."
            ),
        )

    raw_name = (filename or f"clip.{detected_fmt}").split("/")[-1].split("\\")[-1]
    safe_name = SAFE_FILENAME_RE.sub("_", raw_name)[:120] or f"clip.{detected_fmt}"
    return safe_name, detected_fmt


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Optional constant-time API key check when ACOUSTICSPACE_API_KEY_ENABLED=true."""
    settings = get_settings()
    if not settings.api_key_enabled:
        return
    if not settings.api_key or not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key credential.",
        )
    if not hmac.compare_digest(x_api_key.encode("utf-8"), settings.api_key.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key credential.",
        )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach hardened HTTP security headers and request correlation IDs."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), camera=()"
        response.headers["Cache-Control"] = "no-store"
        return response
