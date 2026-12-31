"""Security, magic-byte upload guard, report export, and latency SLO tests."""

from __future__ import annotations

import io
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.security import detect_audio_format
from app.main import app
from app.ml.dataset import _build_speaker_roster, generate_acoustic_clip
from app.services.inference import get_forensics_engine


def _make_wav_bytes(duration_sec: float = 2.0, is_spoof: bool = False) -> bytes:
    rng = np.random.default_rng(123 if not is_spoof else 456)
    spk = _build_speaker_roster(seed=42)["test"][0]
    wav, _ = generate_acoustic_clip(spk, is_spoof=is_spoof, rng=rng, duration_sec=duration_sec)
    buf = io.BytesIO()
    sf.write(buf, wav, 16000, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def test_magic_byte_detection_rejects_disguised_files():
    assert detect_audio_format(b"RIFF\x24\x00\x00\x00WAVEfmt ") == "wav"
    assert detect_audio_format(b"ID3\x04\x00\x00\x00\x00\x00\x00\x00\x00") == "mp3"
    assert detect_audio_format(b"fLaC\x00\x00\x00\x22\x10\x00\x10\x00") == "flac"
    assert detect_audio_format(b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00") is None
    assert detect_audio_format(b"#!/bin/bash\nrm -rf /") is None


def test_api_rejects_fake_wav_extension():
    client = TestClient(app)
    resp = client.post(
        "/api/v1/analyze",
        files={"file": ("malicious.wav", b"MZ_NOT_AN_AUDIO_FILE_PAYLOAD", "audio/wav")},
    )
    assert resp.status_code == 415
    assert "Magic-byte verification failed" in resp.json()["detail"]


def test_api_analyze_and_report_export_and_slo():
    engine = get_forensics_engine()
    if not engine.is_ready:
        pytest.skip("Model artifacts not trained yet.")

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_ready"] is True
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert health.headers["X-Frame-Options"] == "DENY"

    wav_10s = _make_wav_bytes(duration_sec=10.0, is_spoof=True)
    # Warm-up call
    warm = client.post("/api/v1/analyze", files={"file": ("warmup.wav", wav_10s, "audio/wav")})
    assert warm.status_code == 200

    # Measured 10-second inference latency check (<350 ms SLO)
    t0 = time.perf_counter()
    resp = client.post("/api/v1/analyze", files={"file": ("test_10s.wav", wav_10s, "audio/wav")})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] in ("BONAFIDE", "SUSPICIOUS", "SYNTHETIC")
    assert len(data["segments"]) >= 5
    assert data["inference_ms"] < 350.0, f"Inference took {data['inference_ms']}ms (>350ms SLO)"
    assert elapsed_ms < 750.0

    # Export CSV & JSON reports
    aid = data["analysis_id"]
    csv_resp = client.get(f"/api/v1/reports/{aid}?format=csv")
    assert csv_resp.status_code == 200
    assert "segment_spoof_prob" in csv_resp.text

    json_resp = client.get(f"/api/v1/reports/{aid}?format=json")
    assert json_resp.status_code == 200
    assert json_resp.json()["analysis_id"] == aid
