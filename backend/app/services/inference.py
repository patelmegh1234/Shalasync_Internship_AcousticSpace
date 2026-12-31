"""Week 1-2 Milestone Snapshot: PyTorch AST + RIR Physics clip-level inference."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.core.config import get_settings
from app.dsp.preprocessor import (
    compute_spectrogram_preview,
    extract_window_features,
    load_audio_bytes_deterministic,
)


class AcousticForensicsEngine:
    """Week 2 TorchScript AST inference engine (ONNX & sliding-window scheduled Week 3)."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        settings = get_settings()
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        self.pt_path = self.artifacts_dir / "acousticspace_ast.pt"
        self.scaler_path = self.artifacts_dir / "scaler.json"
        self.metrics_path = self.artifacts_dir / "eval_metrics.json"

        self.model: torch.jit.ScriptModule | None = None
        self.phys_mean: np.ndarray | None = None
        self.phys_std: np.ndarray | None = None
        self.temperature: float = 1.0
        self.eval_metrics: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if not self.pt_path.exists() or not self.scaler_path.exists():
            return
        self.model = torch.jit.load(str(self.pt_path), map_location="cpu")
        self.model.eval()
        scaler = json.loads(self.scaler_path.read_text(encoding="utf-8"))
        self.phys_mean = np.array(scaler["physics_mean"], dtype=np.float32)
        self.phys_std = np.array(scaler["physics_std"], dtype=np.float32)
        self.temperature = float(scaler.get("temperature", 1.0))
        if self.metrics_path.exists():
            self.eval_metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.phys_mean is not None

    def analyze_bytes(self, raw_bytes: bytes, filename: str, audio_format: str) -> dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError("Model artifacts missing. Run python -m app.ml.train first.")
        settings = get_settings()
        t_start = time.perf_counter()

        waveform, sr, duration_sec = load_audio_bytes_deterministic(
            raw_bytes,
            target_sr=settings.target_sample_rate,
            max_duration_sec=settings.max_audio_duration_sec,
        )
        feats = extract_window_features(waveform, sr=sr)
        mel_t = torch.from_numpy(feats.mel_spec[None, ...])
        phys_norm = ((feats.physics_vec - self.phys_mean) / self.phys_std).astype(np.float32)
        phys_t = torch.from_numpy(phys_norm[None, ...])

        assert self.model is not None
        with torch.no_grad():
            logit = float(self.model(mel_t, phys_t).item())
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logit / self.temperature, -30.0, 30.0))))

        verdict = (
            "SYNTHETIC"
            if prob >= settings.decision_threshold
            else ("SUSPICIOUS" if prob >= settings.suspicious_threshold else "BONAFIDE")
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "analysis_id": str(uuid.uuid4()),
            "filename": filename,
            "audio_format": audio_format,
            "duration_sec": round(duration_sec, 3),
            "sample_rate": sr,
            "spoof_probability": round(prob, 4),
            "bonafide_probability": round(1.0 - prob, 4),
            "peak_segment_probability": round(prob, 4),
            "verdict": verdict,
            "calibrated_temperature": round(self.temperature, 4),
            "inference_ms": round(elapsed_ms, 2),
            "physics_summary": {
                "median_rt60_sec": round(feats.rt60_sec, 3),
                "median_drr_db": round(feats.drr_db, 2),
                "mean_rir_stability": round(feats.rir_stability_index, 3),
                "mean_hf_rolloff_ratio": round(feats.hf_rolloff_ratio, 2),
                "mean_spectral_flux": round(feats.spectral_flux_mean, 4),
            },
            "segments": [],
            "anomalous_segments": [],
            "spectrogram_preview": compute_spectrogram_preview(waveform, sr=sr),
        }


_engine_singleton: AcousticForensicsEngine | None = None


def get_forensics_engine() -> AcousticForensicsEngine:
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = AcousticForensicsEngine()
    return _engine_singleton
