import type {
  ForensicsAnalysisResult,
  ModelMetricsResponse,
  SampleClip,
} from "../types";

export const DEMO_SAMPLES: SampleClip[] = [
  {
    id: "sample_bonafide_auth.wav",
    filename: "sample_bonafide_auth.wav",
    size_bytes: 192044,
    category: "bonafide",
  },
  {
    id: "sample_deepfake_spliced_rir.wav",
    filename: "sample_deepfake_spliced_rir.wav",
    size_bytes: 192044,
    category: "deepfake",
  },
  {
    id: "sample_deepfake_neural_clone.wav",
    filename: "sample_deepfake_neural_clone.wav",
    size_bytes: 192044,
    category: "deepfake",
  },
];

export const DEMO_MODEL_METRICS: ModelMetricsResponse = {
  model_ready: true,
  temperature: 2.1869,
  evaluation: {
    primary_ast_test: {
      eer: 0.0143,
      roc_auc: 0.9971,
      brier_calibrated: 0.0265,
      accuracy: 0.9714,
    },
    baseline_cnn_test: {
      eer: 0.0071,
      roc_auc: 0.9994,
    },
  },
};

function makeSpectrogram(isSpoof: boolean) {
  const bins = 32;
  const frames = 64;
  const matrix: number[][] = [];
  for (let b = 0; b < bins; b++) {
    const row: number[] = [];
    for (let t = 0; t < frames; t++) {
      const hfDrop = isSpoof && b > 23 ? -26 : 0;
      const spliceDip = isSpoof && t >= 20 && t <= 44 ? -8 : 0;
      const val =
        -45 +
        28 * Math.exp(-Math.pow((b - 10) / 8, 2)) +
        10 * Math.sin(t * 0.45 + b * 0.2) +
        hfDrop +
        spliceDip;
      row.push(Math.round(val * 100) / 100);
    }
    matrix.push(row);
  }
  return { bins, frames, matrix };
}

export function buildDemoForensicsResult(filename: string): ForensicsAnalysisResult {
  const isBonafide = filename.toLowerCase().includes("bonafide");
  const isSpliced = filename.toLowerCase().includes("spliced");

  const segments = [0, 1.25, 2.5, 3.75, 4.5].map((start, idx) => {
    const end = Math.min(6.0, start + 1.5);
    let prob = 0.06 + (idx % 2) * 0.03;
    if (!isBonafide) {
      if (isSpliced) {
        prob = idx >= 1 && idx <= 3 ? 0.94 : 0.14;
      } else {
        prob = 0.89 + (idx % 2) * 0.05;
      }
    }
    const label: "BONAFIDE" | "SUSPICIOUS" | "SYNTHETIC" =
      prob >= 0.5 ? "SYNTHETIC" : prob >= 0.35 ? "SUSPICIOUS" : "BONAFIDE";
    return {
      segment_index: idx,
      start_sec: start,
      end_sec: end,
      spoof_probability: prob,
      rt60_sec: isBonafide ? 0.42 : isSpliced && idx >= 1 && idx <= 3 ? 0.14 : 0.21,
      drr_db: isBonafide ? 4.2 : 12.6,
      rir_stability_index: isBonafide ? 0.912 : isSpliced && idx >= 1 && idx <= 3 ? 0.318 : 0.465,
      hf_rolloff_ratio: isBonafide ? -11.4 : -34.8,
      spectral_flux_mean: isBonafide ? 0.0412 : 0.0184,
      label,
    };
  });

  const spoofProb = isBonafide ? 0.074 : isSpliced ? 0.896 : 0.928;
  return {
    analysis_id: `demo-${Date.now()}`,
    filename,
    audio_format: "wav",
    duration_sec: 6.0,
    sample_rate: 16000,
    spoof_probability: spoofProb,
    bonafide_probability: Math.round((1 - spoofProb) * 1000) / 1000,
    peak_segment_probability: isBonafide ? 0.09 : 0.94,
    verdict: isBonafide ? "BONAFIDE" : "SYNTHETIC",
    calibrated_temperature: 2.1869,
    inference_ms: 142.6,
    physics_summary: {
      median_rt60_sec: isBonafide ? 0.42 : 0.21,
      median_drr_db: isBonafide ? 4.2 : 12.6,
      mean_rir_stability: isBonafide ? 0.912 : 0.41,
      mean_hf_rolloff_ratio: isBonafide ? -11.4 : -34.8,
      mean_spectral_flux: isBonafide ? 0.0412 : 0.0184,
    },
    segments,
    anomalous_segments: segments.filter((s) => s.label !== "BONAFIDE"),
    spectrogram_preview: makeSpectrogram(!isBonafide),
  };
}
