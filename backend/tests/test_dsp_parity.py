"""Tests guaranteeing deterministic DSP preprocessing parity and RIR physics bounds."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from app.dsp.preprocessor import (
    N_MELS,
    PATCH_FRAMES,
    PHYSICS_DIM,
    TARGET_SR,
    extract_window_features,
    load_audio_bytes_deterministic,
    slice_audio_windows,
)
from app.ml.dataset import _build_speaker_roster, generate_acoustic_clip


def test_deterministic_dsp_parity_across_calls():
    rng = np.random.default_rng(7)
    spk = _build_speaker_roster(seed=42)["test"][0]
    wav, _ = generate_acoustic_clip(spk, is_spoof=False, rng=rng, duration_sec=2.0)

    buf = io.BytesIO()
    sf.write(buf, wav, TARGET_SR, subtype="PCM_16", format="WAV")
    raw_bytes = buf.getvalue()

    w1, sr1, dur1 = load_audio_bytes_deterministic(raw_bytes)
    w2, sr2, dur2 = load_audio_bytes_deterministic(raw_bytes)

    assert sr1 == sr2 == TARGET_SR
    assert abs(dur1 - dur2) < 1e-6
    assert np.allclose(w1, w2, atol=1e-7)

    f1 = extract_window_features(w1)
    f2 = extract_window_features(w2)
    assert f1.mel_spec.shape == (N_MELS, PATCH_FRAMES)
    assert f1.physics_vec.shape == (PHYSICS_DIM,)
    assert np.allclose(f1.mel_spec, f2.mel_spec, atol=1e-6)
    assert np.allclose(f1.physics_vec, f2.physics_vec, atol=1e-6)


def test_resampling_parity_from_44100hz():
    t = np.linspace(0, 1.8, int(44100 * 1.8), endpoint=False, dtype=np.float32)
    tone = 0.4 * np.sin(2 * np.pi * 220.0 * t)
    buf = io.BytesIO()
    sf.write(buf, tone, 44100, subtype="PCM_16", format="WAV")
    mono, sr, dur = load_audio_bytes_deterministic(buf.getvalue())
    assert sr == TARGET_SR
    assert 1.75 <= dur <= 1.85
    windows = slice_audio_windows(mono, sr=sr, window_sec=1.5, hop_sec=0.5)
    assert len(windows) >= 1
    assert np.isfinite(windows[0][2].physics_vec).all()
