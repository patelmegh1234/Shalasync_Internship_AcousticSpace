"""Neural architectures and calibration utilities for AcousticSpace."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from app.dsp.preprocessor import N_MELS, PATCH_FRAMES, PHYSICS_DIM


class SpectralRIRCNN(nn.Module):
    """Baseline 2D CNN + RIR Physics Fusion Classifier."""

    def __init__(self, physics_dim: int = PHYSICS_DIM) -> None:
        super().__init__()
        self.spec_net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.physics_net = nn.Sequential(
            nn.Linear(physics_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 32, 48),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, mel_spec: torch.Tensor, physics_vec: torch.Tensor) -> torch.Tensor:
        # mel_spec: (B, 64, 94) -> (B, 1, 64, 94)
        x_spec = self.spec_net(mel_spec.unsqueeze(1))
        x_phys = self.physics_net(physics_vec)
        return self.head(torch.cat([x_spec, x_phys], dim=-1)).squeeze(-1)


class AcousticASTPhysicsModel(nn.Module):
    """Audio Spectrogram Transformer (AST) + RIR Physics Cross-Modal Classifier.

    Splits the (64 x 94) Log-Mel spectrogram into (8 x 10) time-frequency patches,
    projects to d_model=96 embeddings with learnable 2D positional encodings,
    encodes with multi-head self-attention layers, and fuses with deconvolved
    RIR/Spectral physics embeddings for calibrated spoof detection.
    """

    def __init__(
        self,
        n_mels: int = N_MELS,
        n_frames: int = PATCH_FRAMES,
        physics_dim: int = PHYSICS_DIM,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.patch_h = 8
        self.patch_w = 10
        # 64 // 8 = 8 freq patches, 94 // 10 = 9 time patches -> 72 tokens
        self.patch_embed = nn.Conv2d(
            1,
            d_model,
            kernel_size=(self.patch_h, self.patch_w),
            stride=(self.patch_h, self.patch_w),
        )
        num_tokens = (n_mels // self.patch_h) * (n_frames // self.patch_w)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens + 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.12,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.physics_encoder = nn.Sequential(
            nn.Linear(physics_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model + 48, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, mel_spec: torch.Tensor, physics_vec: torch.Tensor) -> torch.Tensor:
        # mel_spec: (B, 64, 94)
        bsz = mel_spec.shape[0]
        patches = self.patch_embed(mel_spec.unsqueeze(1))  # (B, d_model, Hf, Wt)
        tokens = patches.flatten(2).transpose(1, 2)  # (B, N, d_model)
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, tokens], dim=1) + self.pos_embed[:, : tokens.shape[1] + 1, :]
        encoded = self.norm(self.transformer(seq))
        cls_out = encoded[:, 0, :]
        phys_out = self.physics_encoder(physics_vec)
        logits = self.classifier(torch.cat([cls_out, phys_out], dim=-1))
        return logits.squeeze(-1)


def fit_temperature_scalar(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 minimizing NLL on validation logits."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.float32)
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=60)
    bce = nn.BCEWithLogitsLoss()

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.1, 10.0)
        loss = bce(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(0.1, 10.0).item())


def compute_forensics_metrics(
    y_true: np.ndarray, y_logits: np.ndarray, temperature: float = 1.0
) -> tuple[dict, float]:
    """Compute EER, ROC-AUC, Brier Score (raw & calibrated), and optimal threshold."""
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(y_logits, -30.0, 30.0)))
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(y_logits / temperature, -30.0, 30.0)))

    fpr, tpr, thresholds = roc_curve(y_true, cal_probs)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx]) if eer_idx < len(thresholds) else 0.5

    roc_auc = float(roc_auc_score(y_true, cal_probs))
    brier_raw = float(brier_score_loss(y_true, raw_probs))
    brier_cal = float(brier_score_loss(y_true, cal_probs))
    accuracy = float(np.mean((cal_probs >= 0.5).astype(int) == y_true))

    return {
        "eer": round(eer, 4),
        "roc_auc": round(roc_auc, 4),
        "brier_raw": round(brier_raw, 4),
        "brier_calibrated": round(brier_cal, 4),
        "accuracy": round(accuracy, 4),
        "eer_threshold": round(eer_threshold, 4),
    }, eer_threshold
