export interface SegmentAttribution {
  segment_index: number;
  start_sec: number;
  end_sec: number;
  spoof_probability: number;
  rt60_sec: number;
  drr_db: number;
  rir_stability_index: number;
  hf_rolloff_ratio: number;
  spectral_flux_mean: number;
  label: "BONAFIDE" | "SUSPICIOUS" | "SYNTHETIC";
}

export interface PhysicsSummary {
  median_rt60_sec: number;
  median_drr_db: number;
  mean_rir_stability: number;
  mean_hf_rolloff_ratio: number;
  mean_spectral_flux: number;
}

export interface SpectrogramPreview {
  bins: number;
  frames: number;
  matrix: number[][];
}

export interface ForensicsAnalysisResult {
  analysis_id: string;
  filename: string;
  audio_format: string;
  duration_sec: number;
  sample_rate: number;
  spoof_probability: number;
  bonafide_probability: number;
  peak_segment_probability: number;
  verdict: "BONAFIDE" | "SUSPICIOUS" | "SYNTHETIC";
  calibrated_temperature: number;
  inference_ms: number;
  physics_summary: PhysicsSummary;
  segments: SegmentAttribution[];
  anomalous_segments: SegmentAttribution[];
  spectrogram_preview: SpectrogramPreview;
}

export interface HistoryItem {
  analysis_id: string;
  filename: string;
  audio_format: string;
  duration_sec: number;
  spoof_probability: number;
  verdict: "BONAFIDE" | "SUSPICIOUS" | "SYNTHETIC";
  inference_ms: number;
  anomalous_segments_count: number;
  created_at: string;
}

export interface SampleClip {
  id: string;
  filename: string;
  size_bytes: number;
  category: "bonafide" | "deepfake";
}

export interface ModelMetricsResponse {
  model_ready: boolean;
  temperature: number;
  evaluation: {
    primary_ast_test?: {
      eer: number;
      roc_auc: number;
      brier_calibrated: number;
      accuracy: number;
    };
    baseline_cnn_test?: {
      eer: number;
      roc_auc: number;
    };
  };
}
