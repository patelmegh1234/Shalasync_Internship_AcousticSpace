"""Physically grounded multi-speaker RIR & Spectral Spoof Corpus Generator.

Generates speaker-disjoint train/val/test acoustic windows simulating:
  - Bonafide speech: formant harmonics + natural F0 vibrato/jitter + breathing gaps
    + physically consistent Image-Source + Schroeder exponential Room Impulse Response.
  - Spoof attacks:
      1) Neural Vocoder Clone (over-smoothed flux, HF cutoff >6.2kHz, phase coherence drift)
      2) RIR Room-Mismatch Splice (two incompatible rooms spliced mid-window)
      3) Dry TTS Insertion (anechoic synthetic word injected into reverberant call)
      4) Diffusion Codec Smoothing (micro-silence gating & upper-harmonic phase randomization)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from app.dsp.preprocessor import TARGET_SR, normalize_waveform


@dataclass(frozen=True)
class SpeakerProfile:
    speaker_id: str
    f0_hz: float
    formants_hz: tuple[float, float, float]
    jitter_amount: float
    speech_rate_hz: float


def _build_speaker_roster(seed: int = 42) -> dict[str, list[SpeakerProfile]]:
    """Create 24 distinct speakers strictly partitioned into disjoint train/val/test."""
    rng = np.random.default_rng(seed)
    all_speakers: list[SpeakerProfile] = []
    for idx in range(24):
        f0 = float(rng.uniform(95.0, 245.0))
        f1 = float(rng.uniform(350.0, 780.0))
        f2 = float(rng.uniform(1050.0, 2250.0))
        f3 = float(rng.uniform(2450.0, 3300.0))
        all_speakers.append(
            SpeakerProfile(
                speaker_id=f"SPK_{idx:02d}",
                f0_hz=f0,
                formants_hz=(f1, f2, f3),
                jitter_amount=float(rng.uniform(0.008, 0.022)),
                speech_rate_hz=float(rng.uniform(2.8, 4.6)),
            )
        )
    return {
        "train": all_speakers[:14],
        "val": all_speakers[14:19],
        "test": all_speakers[19:24],
    }


def synthesize_room_impulse_response(
    rng: np.random.Generator,
    rt60_sec: float,
    drr_gain: float = 0.45,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Synthesize a physically plausible Room Impulse Response (early reflections + diffuse tail)."""
    rir_len = int(min(1.0, max(0.15, rt60_sec * 1.1)) * sr)
    rir = np.zeros(rir_len, dtype=np.float32)
    rir[0] = 1.0  # Direct path

    # Early reflections (6 discrete wall bounces within 10ms - 65ms)
    for _ in range(6):
        delay = int(rng.uniform(0.008, 0.065) * sr)
        if delay < rir_len:
            rir[delay] += float(rng.uniform(0.12, 0.42)) * rng.choice([-1.0, 1.0])

    # Diffuse exponential Schroeder decay tail: -60 dB at rt60_sec
    t = np.arange(rir_len, dtype=np.float32) / float(sr)
    tau = max(0.02, rt60_sec / 6.907755)
    noise_tail = rng.normal(0.0, 1.0, size=rir_len).astype(np.float32)
    # Natural room air absorption attenuates high frequencies slightly faster
    sos_air = signal.butter(2, 5200.0 / (0.5 * sr), btype="low", output="sos")
    colored_tail = signal.sosfilt(sos_air, noise_tail).astype(np.float32)
    diffuse = drr_gain * np.exp(-t / tau) * colored_tail
    diffuse[: int(0.006 * sr)] = 0.0
    rir += diffuse
    rir /= float(np.sqrt(np.sum(rir * rir)) + 1e-8)
    return rir


def synthesize_vocal_phrase(
    speaker: SpeakerProfile,
    duration_sec: float,
    rng: np.random.Generator,
    is_vocoder_clone: bool = False,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Synthesize formant-rich speech-like cadence with breathing gaps and micro-prosody."""
    n_samples = int(duration_sec * sr)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    # Pitch contour with natural prosody + micro-jitter (reduced in neural vocoders)
    jitter_scale = 0.0015 if is_vocoder_clone else speaker.jitter_amount
    f0_contour = speaker.f0_hz * (
        1.0
        + 0.09 * np.sin(2.0 * np.pi * 0.8 * t + rng.uniform(0, 6.28))
        + jitter_scale * rng.normal(0.0, 1.0, size=n_samples)
    )
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / float(sr)

    # Rich glottal harmonic pulse train
    glottal = np.zeros(n_samples, dtype=np.float32)
    max_harmonics = 16 if is_vocoder_clone else 26
    for h in range(1, max_harmonics + 1):
        amp = 1.0 / (h ** (1.25 if is_vocoder_clone else 1.05))
        harmonic_phase = h * phase
        if is_vocoder_clone and h > 10:
            # Subtle upper-harmonic phase smoothing/randomization in neural vocoders
            harmonic_phase += 0.35 * np.sin(2.0 * np.pi * 3.0 * t)
        glottal += amp * np.sin(harmonic_phase)

    # Shape through 3 vocal-tract formant resonators
    shaped = glottal.copy()
    nyq = 0.5 * sr
    for f_res in speaker.formants_hz:
        bw = 110.0 if is_vocoder_clone else 85.0
        low = max(60.0, f_res - bw) / nyq
        high = min(nyq - 100.0, f_res + bw) / nyq
        if low < high:
            sos = signal.butter(2, [low, high], btype="bandpass", output="sos")
            shaped += 0.65 * signal.sosfilt(sos, glottal).astype(np.float32)

    # Syllabic cadence envelope + natural breathing pauses
    syllable_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * speaker.speech_rate_hz * t + rng.uniform(0, 6.28))
    syllable_env = np.power(np.clip(syllable_env, 0.0, 1.0), 1.4)

    # Inject a realistic 180ms breathing interval in bonafide speech
    breath_start = int(rng.uniform(0.35, 0.65) * n_samples)
    breath_len = int(0.18 * sr)
    breath_end = min(n_samples, breath_start + breath_len)
    syllable_env[breath_start:breath_end] *= 0.06
    breath_noise = np.zeros(n_samples, dtype=np.float32)
    if not is_vocoder_clone:
        # Natural aspiration breath noise in silent gap
        sos_b = signal.butter(2, [600.0 / nyq, 3200.0 / nyq], btype="bandpass", output="sos")
        b_seg = signal.sosfilt(sos_b, rng.normal(0.0, 0.018, size=breath_end - breath_start))
        breath_noise[breath_start:breath_end] = b_seg.astype(np.float32)

    signal_out = shaped * syllable_env + breath_noise

    if is_vocoder_clone:
        # Neural vocoder high-frequency cutoff above ~6.1 kHz
        sos_lp = signal.butter(5, 6100.0 / nyq, btype="low", output="sos")
        signal_out = signal.sosfilt(sos_lp, signal_out).astype(np.float32)

    return normalize_waveform(signal_out)


def generate_acoustic_clip(
    speaker: SpeakerProfile,
    is_spoof: bool,
    rng: np.random.Generator,
    duration_sec: float = 1.6,
    attack_type: str | None = None,
    sr: int = TARGET_SR,
) -> tuple[np.ndarray, str]:
    """Generate a single bonafide or spoofed clip with realistic acoustic physics."""
    n_samples = int(duration_sec * sr)
    if not is_spoof:
        dry = synthesize_vocal_phrase(speaker, duration_sec, rng, is_vocoder_clone=False, sr=sr)
        rt60 = float(rng.uniform(0.28, 0.72))
        rir = synthesize_room_impulse_response(rng, rt60_sec=rt60, drr_gain=0.45, sr=sr)
        wet = signal.fftconvolve(dry, rir, mode="full")[:n_samples]
        room_noise = rng.normal(0.0, float(rng.uniform(0.004, 0.010)), size=n_samples)
        return normalize_waveform(wet + room_noise), "bonafide"

    chosen = attack_type or str(
        rng.choice(["neural_vocoder", "rir_splice", "dry_tts_insert", "diffusion_smooth"])
    )

    if chosen == "neural_vocoder":
        dry = synthesize_vocal_phrase(speaker, duration_sec, rng, is_vocoder_clone=True, sr=sr)
        rt60 = float(rng.uniform(0.18, 0.45))
        rir = synthesize_room_impulse_response(rng, rt60_sec=rt60, drr_gain=0.22, sr=sr)
        wet = signal.fftconvolve(dry, rir, mode="full")[:n_samples]
        # Over-clean digital silence floor
        room_noise = rng.normal(0.0, 0.0008, size=n_samples)
        return normalize_waveform(wet + room_noise), chosen

    if chosen == "rir_splice":
        dry = synthesize_vocal_phrase(speaker, duration_sec, rng, is_vocoder_clone=False, sr=sr)
        rir_a = synthesize_room_impulse_response(rng, rt60_sec=0.25, drr_gain=0.35, sr=sr)
        rir_b = synthesize_room_impulse_response(rng, rt60_sec=0.95, drr_gain=0.65, sr=sr)
        wet_a = signal.fftconvolve(dry, rir_a, mode="full")[:n_samples] + rng.normal(
            0.0, 0.004, size=n_samples
        )
        wet_b = signal.fftconvolve(dry, rir_b, mode="full")[:n_samples] + rng.normal(
            0.0, 0.016, size=n_samples
        )
        s0 = int(0.32 * n_samples)
        s1 = int(0.72 * n_samples)
        spliced = wet_a.copy()
        spliced[s0:s1] = wet_b[s0:s1]
        return normalize_waveform(spliced), chosen

    if chosen == "dry_tts_insert":
        dry_natural = synthesize_vocal_phrase(speaker, duration_sec, rng, is_vocoder_clone=False, sr=sr)
        dry_tts = synthesize_vocal_phrase(speaker, duration_sec, rng, is_vocoder_clone=True, sr=sr)
        rir = synthesize_room_impulse_response(rng, rt60_sec=0.62, drr_gain=0.52, sr=sr)
        wet = signal.fftconvolve(dry_natural, rir, mode="full")[:n_samples] + rng.normal(
            0.0, 0.008, size=n_samples
        )
        s0 = int(0.35 * n_samples)
        s1 = int(0.70 * n_samples)
        wet[s0:s1] = dry_tts[s0:s1]  # Anechoic dry insertion inside reverberant room
        return normalize_waveform(wet), chosen

    # diffusion_smooth
    dry = synthesize_vocal_phrase(speaker, duration_sec, rng, is_vocoder_clone=True, sr=sr)
    rir = synthesize_room_impulse_response(rng, rt60_sec=0.35, drr_gain=0.30, sr=sr)
    wet = signal.fftconvolve(dry, rir, mode="full")[:n_samples]
    # Hard digital noise gating suppresses low-amplitude room tail below threshold
    gated = np.where(np.abs(wet) < 0.025, wet * 0.05, wet)
    return normalize_waveform(gated), "diffusion_smooth"


def export_demo_samples(samples_dir: Path, seed: int = 2027) -> list[Path]:
    """Write ready-to-inspect 6-second WAV sample clips for UI testing and verification."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    roster = _build_speaker_roster(seed=42)
    test_spk = roster["test"][0]

    # 1. Bonafide 6-second clip
    bonafide_wav, _ = generate_acoustic_clip(test_spk, is_spoof=False, rng=rng, duration_sec=6.0)
    p1 = samples_dir / "sample_bonafide_auth.wav"
    sf.write(p1, bonafide_wav, TARGET_SR, subtype="PCM_16")

    # 2. Tampered spliced-RIR 6-second clip (tampered window from 2.0s to 4.2s)
    dry = synthesize_vocal_phrase(test_spk, 6.0, rng, is_vocoder_clone=False, sr=TARGET_SR)
    rir_office = synthesize_room_impulse_response(rng, rt60_sec=0.25, drr_gain=0.32, sr=TARGET_SR)
    wet_office = signal.fftconvolve(dry, rir_office, mode="full")[: int(6.0 * TARGET_SR)]
    wet_office += rng.normal(0.0, 0.005, size=wet_office.size)

    dry_clone = synthesize_vocal_phrase(test_spk, 6.0, rng, is_vocoder_clone=True, sr=TARGET_SR)
    s0, s1 = int(2.0 * TARGET_SR), int(4.2 * TARGET_SR)
    tampered = wet_office.copy()
    tampered[s0:s1] = dry_clone[s0:s1]
    p2 = samples_dir / "sample_deepfake_spliced_rir.wav"
    sf.write(p2, normalize_waveform(tampered), TARGET_SR, subtype="PCM_16")

    # 3. Neural vocoder clone 6-second clip
    clone_wav, _ = generate_acoustic_clip(
        roster["test"][1], is_spoof=True, rng=rng, duration_sec=6.0, attack_type="neural_vocoder"
    )
    p3 = samples_dir / "sample_deepfake_neural_clone.wav"
    sf.write(p3, clone_wav, TARGET_SR, subtype="PCM_16")

    return [p1, p2, p3]
