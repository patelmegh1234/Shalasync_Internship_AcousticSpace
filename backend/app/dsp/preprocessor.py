"""Deterministic Acoustic DSP & Room Impulse Response (RIR) Physics Extractor.

Shared single source of truth between offline training/evaluation and online
FastAPI/ONNX inference to guarantee zero training-serving preprocessing skew.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import fft as sp_fft

TARGET_SR = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256
FMIN = 20.0
FMAX = 8000.0
PATCH_FRAMES = 94  # ~1.50s @ 16kHz / hop 256
PHYSICS_DIM = 24
BANDS = ((100.0, 500.0), (500.0, 2000.0), (2000.0, 4000.0), (4000.0, 7600.0))


@dataclass(frozen=True)
class PreprocessedWindow:
    """Deterministic feature container for a single 1.5s audio window."""

    mel_spec: np.ndarray  # shape: (N_MELS, PATCH_FRAMES), float32 normalized
    physics_vec: np.ndarray  # shape: (PHYSICS_DIM,), float32
    rt60_sec: float
    drr_db: float
    hf_rolloff_ratio: float
    spectral_flux_mean: float
    rir_stability_index: float


@lru_cache(maxsize=4)
def _cached_hann_window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft + 1)[:-1].astype(np.float32)


@lru_cache(maxsize=4)
def _cached_mel_basis(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax).astype(np.float32)


@lru_cache(maxsize=4)
def _cached_freqs(sr: int, n_fft: int) -> np.ndarray:
    return np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float32)


@lru_cache(maxsize=4)
def _cached_band_masks(sr: int, n_fft: int) -> tuple[np.ndarray, ...]:
    freqs = _cached_freqs(sr, n_fft)
    return tuple((freqs >= lo) & (freqs <= hi) for lo, hi in BANDS)


def load_audio_bytes_deterministic(
    raw_bytes: bytes,
    target_sr: int = TARGET_SR,
    max_duration_sec: float = 120.0,
) -> tuple[np.ndarray, int, float]:
    """Decode audio bytes deterministically to mono float32 normalized at target_sr."""
    buf = io.BytesIO(raw_bytes)
    try:
        audio, orig_sr = sf.read(buf, dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1, dtype=np.float32)
    except Exception:
        buf.seek(0)
        mono, orig_sr = librosa.load(buf, sr=None, mono=True, dtype=np.float32)

    if mono.size == 0:
        raise ValueError("Decoded audio stream contains zero samples.")

    duration_sec = float(mono.shape[0]) / float(orig_sr)
    if duration_sec > max_duration_sec:
        raise ValueError(f"Audio duration {duration_sec:.2f}s exceeds ceiling of {max_duration_sec:.1f}s.")

    if int(orig_sr) != target_sr:
        mono = librosa.resample(mono, orig_sr=int(orig_sr), target_sr=target_sr, res_type="soxr_hq").astype(
            np.float32
        )

    mono = normalize_waveform(mono)
    return mono, target_sr, float(mono.shape[0]) / float(target_sr)


def normalize_waveform(waveform: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Apply DC offset removal, RMS normalization (-20 dBFS), and peak safety clipping."""
    x = np.asarray(waveform, dtype=np.float32)
    x = x - np.mean(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms > 1e-6:
        x = x * (target_rms / rms)
    peak = float(np.max(np.abs(x)))
    if peak > 0.98:
        x = x * (0.98 / peak)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _schroeder_rt60_estimate(envelope_sq: np.ndarray, sr_env: float) -> tuple[float, float]:
    """Estimate RT60 (seconds) and early-to-late energy ratio from energy decay curve."""
    if envelope_sq.size < 8:
        return 0.15, 0.0
    rev_cumsum = np.cumsum(envelope_sq[::-1])[::-1]
    rev_cumsum = np.maximum(rev_cumsum, 1e-12)
    edc_db = 10.0 * np.log10(rev_cumsum / rev_cumsum[0])

    mask = (edc_db <= -5.0) & (edc_db >= -25.0)
    if np.sum(mask) < 4:
        mask = (edc_db <= -2.0) & (edc_db >= -30.0)
    if np.sum(mask) >= 4:
        idx = np.where(mask)[0]
        t_axis = idx / sr_env
        tx = t_axis - np.mean(t_axis)
        ty = edc_db[idx] - np.mean(edc_db[idx])
        denom = float(np.dot(tx, tx)) + 1e-12
        slope = min(float(np.dot(tx, ty)) / denom, -5.0)
        rt60 = float(np.clip(-60.0 / slope, 0.03, 2.5))
    else:
        rt60 = 0.18

    split_50ms = max(1, int(0.05 * sr_env))
    split_250ms = min(envelope_sq.size, int(0.25 * sr_env))
    direct_e = float(np.sum(envelope_sq[:split_50ms]) + 1e-10)
    reverb_e = float(np.sum(envelope_sq[split_50ms:split_250ms]) + 1e-10)
    drr_db = float(np.clip(10.0 * np.log10(direct_e / reverb_e), -20.0, 30.0))
    return rt60, drr_db


def _estimate_subband_reverb_physics(
    power: np.ndarray, sr: int = TARGET_SR
) -> tuple[float, float, np.ndarray, float]:
    """Compute sub-band reverberant decay physics directly from STFT power bins."""
    sr_env = float(sr) / float(HOP_LENGTH)  # 62.5 Hz frame rate
    frame_energy = np.mean(power, axis=0)
    n_frames = frame_energy.size

    grad = np.diff(frame_energy, prepend=frame_energy[0])
    drop_idx = int(np.argmin(grad))
    tail_start = max(0, min(drop_idx, max(0, n_frames - 16)))
    tail_end = min(n_frames, tail_start + 24)

    subband_rt60s = []
    subband_drrs = []
    for mask in _cached_band_masks(sr, N_FFT):
        band_env = np.mean(power[mask, :], axis=0)
        rt60_b, drr_b = _schroeder_rt60_estimate(band_env[tail_start:tail_end], sr_env)
        subband_rt60s.append(rt60_b)
        subband_drrs.append(drr_b)

    sub_windows = np.array_split(frame_energy, 4)
    p10_floors = [float(np.percentile(sw, 10) + 1e-10) for sw in sub_windows if sw.size > 0]
    floor_db = 10.0 * np.log10(np.array(p10_floors))
    floor_drift_db = float(np.std(floor_db)) if floor_db.size > 1 else 0.0

    band_spread = float(np.std(subband_rt60s))
    rir_stability = float(np.clip(np.exp(-0.35 * floor_drift_db - 1.5 * band_spread), 0.0, 1.0))

    overall_rt60 = float(np.median(subband_rt60s))
    overall_drr = float(np.median(subband_drrs))
    phys = np.array(subband_rt60s + subband_drrs, dtype=np.float32)
    return overall_rt60, overall_drr, phys, rir_stability


def extract_window_features(window_audio: np.ndarray, sr: int = TARGET_SR) -> PreprocessedWindow:
    """Compute exact normalized Log-Mel patch and 24-dim Spectral+RIR physics vector."""
    expected_samples = (PATCH_FRAMES - 1) * HOP_LENGTH + N_FFT
    if window_audio.size < expected_samples:
        wav = np.zeros(expected_samples, dtype=np.float32)
        wav[: window_audio.size] = window_audio
    else:
        wav = window_audio[:expected_samples].astype(np.float32)

    frames_view = np.lib.stride_tricks.sliding_window_view(wav, N_FFT)[::HOP_LENGTH]
    windowed = frames_view * _cached_hann_window(N_FFT)[None, :]
    stft_complex = sp_fft.rfft(windowed, axis=1).T
    mag = np.abs(stft_complex).astype(np.float32)
    power = mag * mag

    mel_basis = _cached_mel_basis(sr, N_FFT, N_MELS, FMIN, FMAX)
    mel_power = mel_basis @ power
    ref_max = max(float(np.max(mel_power)), 1e-10)
    log_mel = (10.0 * np.log10(np.maximum(mel_power, 1e-10) / ref_max)).astype(np.float32)
    log_mel = np.maximum(log_mel, -80.0)

    mel_mean = float(np.mean(log_mel))
    mel_std = float(np.std(log_mel) + 1e-6)
    mel_norm = ((log_mel - mel_mean) / mel_std).astype(np.float32)
    if mel_norm.shape[1] < PATCH_FRAMES:
        mel_norm = np.pad(mel_norm, ((0, 0), (0, PATCH_FRAMES - mel_norm.shape[1])), mode="edge")
    mel_norm = mel_norm[:, :PATCH_FRAMES]

    mag_norm = mag / (np.sum(mag, axis=0, keepdims=True) + 1e-8)
    flux = np.sqrt(np.sum(np.diff(mag_norm, axis=1, prepend=mag_norm[:, :1]) ** 2, axis=0))
    flux_mean = float(np.mean(flux))
    flux_std = float(np.std(flux))
    flux_p95 = float(np.percentile(flux, 95))

    freqs = _cached_freqs(sr, N_FFT)
    mid_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
    hf_mask = (freqs >= 6000.0) & (freqs <= 7950.0)
    mid_e = float(np.mean(power[mid_mask, :]) + 1e-10)
    hf_e = float(np.mean(power[hf_mask, :]) + 1e-10)
    hf_rolloff_ratio = float(np.clip(10.0 * np.log10(hf_e / mid_e), -60.0, 20.0))

    mag_pos = mag + 1e-8
    flatness = np.exp(np.mean(np.log(mag_pos), axis=0)) / np.mean(mag_pos, axis=0)
    centroid = (freqs[:, None] * mag_pos).sum(axis=0) / mag_pos.sum(axis=0)
    signs = np.signbit(frames_view)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    phase = np.angle(stft_complex)
    dphase = np.diff(np.unwrap(phase, axis=1), axis=1)
    phase_disp = float(np.std(dphase)) if dphase.size > 0 else 0.0

    mel_db = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
    mfcc = sp_fft.dct(mel_db, type=2, axis=0, norm="ortho")[:13]
    d_mfcc = np.gradient(mfcc, axis=1)
    dd_mfcc = np.gradient(d_mfcc, axis=1)

    rt60, drr_db, subband_vec, rir_stability = _estimate_subband_reverb_physics(power, sr=sr)

    physics_vec = np.array(
        [
            rt60,
            drr_db,
            rir_stability,
            hf_rolloff_ratio,
            flux_mean,
            flux_std,
            flux_p95,
            float(np.mean(flatness)),
            float(np.std(flatness)),
            float(np.mean(centroid) / 4000.0),
            float(np.std(centroid) / 2000.0),
            float(np.mean(zcr)),
            phase_disp,
            float(np.mean(np.abs(d_mfcc))),
            float(np.std(d_mfcc)),
            float(np.std(dd_mfcc)),
        ]
        + subband_vec.tolist(),
        dtype=np.float32,
    )
    assert physics_vec.shape == (PHYSICS_DIM,), f"Expected {PHYSICS_DIM}, got {physics_vec.shape}"

    return PreprocessedWindow(
        mel_spec=mel_norm,
        physics_vec=physics_vec,
        rt60_sec=rt60,
        drr_db=drr_db,
        hf_rolloff_ratio=hf_rolloff_ratio,
        spectral_flux_mean=flux_mean,
        rir_stability_index=rir_stability,
    )


def slice_audio_windows(
    waveform: np.ndarray,
    sr: int = TARGET_SR,
    window_sec: float = 1.5,
    hop_sec: float = 1.0,
) -> list[tuple[float, float, PreprocessedWindow]]:
    """Deterministically slice waveform into overlapping windows with timestamps."""
    win_samples = int(round(window_sec * sr))
    hop_samples = max(1, int(round(hop_sec * sr)))
    total = waveform.shape[0]

    if total <= win_samples:
        feats = extract_window_features(waveform, sr=sr)
        return [(0.0, round(total / sr, 3), feats)]

    windows: list[tuple[float, float, PreprocessedWindow]] = []
    start = 0
    while start < total:
        end = min(total, start + win_samples)
        chunk = waveform[start:end]
        if chunk.shape[0] < int(0.4 * win_samples) and windows:
            break
        feats = extract_window_features(chunk, sr=sr)
        windows.append((round(start / sr, 3), round(end / sr, 3), feats))
        if end == total:
            break
        start += hop_samples
    return windows


def compute_spectrogram_preview(waveform: np.ndarray, sr: int = TARGET_SR) -> dict[str, Any]:
    """Return a compact downsampled Log-Mel matrix (32x64) for UI inspection."""
    hop = HOP_LENGTH * 4
    if waveform.size < N_FFT:
        wav = np.pad(waveform, (0, N_FFT - waveform.size))
    else:
        wav = waveform
    frames = np.lib.stride_tricks.sliding_window_view(wav, N_FFT)[::hop]
    if frames.shape[0] > 64:
        idx = np.linspace(0, frames.shape[0] - 1, 64, dtype=int)
        frames = frames[idx]
    windowed = frames * _cached_hann_window(N_FFT)[None, :]
    power = np.abs(sp_fft.rfft(windowed, axis=1).T) ** 2
    mel_basis = _cached_mel_basis(sr, N_FFT, 32, FMIN, FMAX)
    mel_p = mel_basis @ power
    ref_max = max(float(np.max(mel_p)), 1e-10)
    log_mel = np.maximum(10.0 * np.log10(np.maximum(mel_p, 1e-10) / ref_max), -80.0)
    return {
        "bins": int(log_mel.shape[0]),
        "frames": int(log_mel.shape[1]),
        "matrix": np.round(log_mel, 2).tolist(),
    }
