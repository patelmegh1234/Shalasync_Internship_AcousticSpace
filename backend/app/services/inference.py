"""ONNX Runtime CPU inference engine with sliding-window segment attribution."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from prometheus_client import Counter, Histogram

from app.core.config import get_settings
from app.dsp.preprocessor import (
    compute_spectrogram_preview,
    load_audio_bytes_deterministic,
    slice_audio_windows,
)

INFERENCE_LATENCY_SEC = Histogram(
    "acousticspace_inference_latency_seconds",
    "End-to-end DSP + ONNX AST inference latency in seconds",
    buckets=(0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.5, 1.0, 2.0),
)
ANALYSIS_COUNTER = Counter(
    "acousticspace_analyses_total",
    "Total audio forensics analyses executed",
    ["verdict"],
)


class AcousticForensicsEngine:
    """Singleton inference service loading ONNX AST model and calibration stats."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        settings = get_settings()
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        self.onnx_path = self.artifacts_dir / "acousticspace_ast.onnx"
        self.scaler_path = self.artifacts_dir / "scaler.json"
        self.metrics_path = self.artifacts_dir / "eval_metrics.json"

        self.session: ort.InferenceSession | None = None
        self.phys_mean: np.ndarray | None = None
        self.phys_std: np.ndarray | None = None
        self.temperature: float = 1.0
        self.eval_metrics: dict[str, Any] = {}

        self.load()

    def load(self) -> None:
        """Load ONNX Runtime session and standardization artifacts if present."""
        if not self.onnx_path.exists() or not self.scaler_path.exists():
            return

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = get_settings().onnx_intra_op_threads
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        scaler = json.loads(self.scaler_path.read_text(encoding="utf-8"))
        self.phys_mean = np.array(scaler["physics_mean"], dtype=np.float32)
        self.phys_std = np.array(scaler["physics_std"], dtype=np.float32)
        self.temperature = float(scaler.get("temperature", 1.0))

        if self.metrics_path.exists():
            self.eval_metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.session is not None and self.phys_mean is not None

    def analyze_bytes(self, raw_bytes: bytes, filename: str, audio_format: str) -> dict[str, Any]:
        """Run deterministic DSP, sliding-window ONNX attribution, and physics analysis."""
        if not self.is_ready:
            raise RuntimeError("ONNX model artifacts are not loaded. Run training pipeline first.")

        settings = get_settings()
        t_start = time.perf_counter()

        waveform, sr, duration_sec = load_audio_bytes_deterministic(
            raw_bytes,
            target_sr=settings.target_sample_rate,
            max_duration_sec=settings.max_audio_duration_sec,
        )
        if duration_sec < settings.min_audio_duration_sec:
            raise ValueError(
                f"Audio duration {duration_sec:.2f}s is below minimum {settings.min_audio_duration_sec}s."
            )

        windows = slice_audio_windows(
            waveform, sr=sr, window_sec=settings.window_sec, hop_sec=settings.hop_sec
        )

        mel_batch = np.stack([w[2].mel_spec for w in windows]).astype(np.float32)
        phys_raw = np.stack([w[2].physics_vec for w in windows]).astype(np.float32)
        phys_norm = ((phys_raw - self.phys_mean) / self.phys_std).astype(np.float32)

        assert self.session is not None
        logits = self.session.run(["logits"], {"mel_spec": mel_batch, "physics_vec": phys_norm})[0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits / self.temperature, -30.0, 30.0)))

        segments: list[dict[str, Any]] = []
        anomalous_segments: list[dict[str, Any]] = []
        for idx, (s_sec, e_sec, feat) in enumerate(windows):
            p = float(probs[idx])
            seg_label = (
                "SYNTHETIC"
                if p >= settings.decision_threshold
                else ("SUSPICIOUS" if p >= settings.suspicious_threshold else "BONAFIDE")
            )
            seg_obj = {
                "segment_index": idx,
                "start_sec": s_sec,
                "end_sec": e_sec,
                "spoof_probability": round(p, 4),
                "rt60_sec": round(feat.rt60_sec, 3),
                "drr_db": round(feat.drr_db, 2),
                "rir_stability_index": round(feat.rir_stability_index, 3),
                "hf_rolloff_ratio": round(feat.hf_rolloff_ratio, 2),
                "spectral_flux_mean": round(feat.spectral_flux_mean, 4),
                "label": seg_label,
            }
            segments.append(seg_obj)
            if p >= settings.suspicious_threshold:
                anomalous_segments.append(seg_obj)

        # Clip-level aggregation: blend peak-segment sensitivity (catches partial splices) + mean
        max_p = float(np.max(probs))
        top2_mean = float(np.mean(np.sort(probs)[-min(2, len(probs)) :]))
        overall_prob = float(np.clip(0.65 * top2_mean + 0.35 * float(np.mean(probs)), 0.0, 1.0))

        if overall_prob >= settings.decision_threshold or max_p >= 0.72:
            verdict = "SYNTHETIC"
        elif overall_prob >= settings.suspicious_threshold:
            verdict = "SUSPICIOUS"
        else:
            verdict = "BONAFIDE"

        spec_preview = compute_spectrogram_preview(waveform, sr=sr)
        elapsed_sec = time.perf_counter() - t_start
        INFERENCE_LATENCY_SEC.observe(elapsed_sec)
        ANALYSIS_COUNTER.labels(verdict=verdict).inc()

        return {
            "analysis_id": str(uuid.uuid4()),
            "filename": filename,
            "audio_format": audio_format,
            "duration_sec": round(duration_sec, 3),
            "sample_rate": sr,
            "spoof_probability": round(overall_prob, 4),
            "bonafide_probability": round(1.0 - overall_prob, 4),
            "peak_segment_probability": round(max_p, 4),
            "verdict": verdict,
            "calibrated_temperature": round(self.temperature, 4),
            "inference_ms": round(elapsed_sec * 1000.0, 2),
            "physics_summary": {
                "median_rt60_sec": round(float(np.median([s["rt60_sec"] for s in segments])), 3),
                "median_drr_db": round(float(np.median([s["drr_db"] for s in segments])), 2),
                "mean_rir_stability": round(float(np.mean([s["rir_stability_index"] for s in segments])), 3),
                "mean_hf_rolloff_ratio": round(float(np.mean([s["hf_rolloff_ratio"] for s in segments])), 2),
                "mean_spectral_flux": round(float(np.mean([s["spectral_flux_mean"] for s in segments])), 4),
            },
            "segments": segments,
            "anomalous_segments": anomalous_segments,
            "spectrogram_preview": spec_preview,
        }


_engine_singleton: AcousticForensicsEngine | None = None


def get_forensics_engine() -> AcousticForensicsEngine:
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = AcousticForensicsEngine()
    return _engine_singleton
