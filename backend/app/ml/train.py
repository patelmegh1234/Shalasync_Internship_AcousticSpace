"""Speaker-disjoint training, calibration, and ONNX/TorchScript export pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.core.config import get_settings
from app.dsp.preprocessor import extract_window_features
from app.ml.dataset import (
    _build_speaker_roster,
    export_demo_samples,
    generate_acoustic_clip,
)
from app.ml.models import (
    AcousticASTPhysicsModel,
    SpectralRIRCNN,
    compute_forensics_metrics,
    fit_temperature_scalar,
)


def _generate_split_tensors(
    speakers: list, clips_per_speaker: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mels: list[np.ndarray] = []
    phys: list[np.ndarray] = []
    labels: list[int] = []
    attack_types = ["neural_vocoder", "rir_splice", "dry_tts_insert", "diffusion_smooth"]

    for spk in speakers:
        for i in range(clips_per_speaker):
            is_spoof = (i % 2) == 1
            atk = attack_types[(i // 2) % len(attack_types)] if is_spoof else None
            wav, _ = generate_acoustic_clip(
                spk, is_spoof=is_spoof, rng=rng, duration_sec=1.6, attack_type=atk
            )
            feats = extract_window_features(wav)
            mels.append(feats.mel_spec)
            phys.append(feats.physics_vec)
            labels.append(1 if is_spoof else 0)

    return (
        np.stack(mels).astype(np.float32),
        np.stack(phys).astype(np.float32),
        np.array(labels, dtype=np.int64),
    )


def _train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_mel: torch.Tensor,
    val_phys: torch.Tensor,
    val_y: np.ndarray,
    epochs: int = 18,
    lr: float = 1.5e-3,
) -> tuple[nn.Module, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    for _epoch in range(epochs):
        model.train()
        for xb_mel, xb_phys, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb_mel, xb_phys)
            loss = criterion(logits, yb.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_mel, val_phys).cpu().numpy()
        metrics, _ = compute_forensics_metrics(val_y, val_logits, temperature=1.0)
        if metrics["roc_auc"] >= best_auc:
            best_auc = metrics["roc_auc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(val_mel, val_phys).cpu().numpy()
    temp = fit_temperature_scalar(val_logits, val_y)
    return model, temp


def run_training_pipeline(
    artifacts_dir: Path | None = None,
    samples_dir: Path | None = None,
) -> dict[str, object]:
    """Train CNN baseline + AST-Physics transformer, calibrate, evaluate, and export."""
    torch.manual_seed(42)
    np.random.seed(42)

    settings = get_settings()
    out_dir = artifacts_dir or settings.artifacts_dir
    smp_dir = samples_dir or settings.samples_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    roster = _build_speaker_roster(seed=42)
    tr_mel, tr_phys, tr_y = _generate_split_tensors(roster["train"], clips_per_speaker=28, seed=101)
    va_mel, va_phys, va_y = _generate_split_tensors(roster["val"], clips_per_speaker=24, seed=202)
    te_mel, te_phys, te_y = _generate_split_tensors(roster["test"], clips_per_speaker=28, seed=303)

    # Fit physics feature standardization strictly on training split (zero leakage)
    phys_mean = np.mean(tr_phys, axis=0)
    phys_std = np.std(tr_phys, axis=0) + 1e-6

    tr_phys_n = ((tr_phys - phys_mean) / phys_std).astype(np.float32)
    va_phys_n = ((va_phys - phys_mean) / phys_std).astype(np.float32)
    te_phys_n = ((te_phys - phys_mean) / phys_std).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(tr_mel), torch.from_numpy(tr_phys_n), torch.from_numpy(tr_y))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    va_mel_t, va_phys_t = torch.from_numpy(va_mel), torch.from_numpy(va_phys_n)
    te_mel_t, te_phys_t = torch.from_numpy(te_mel), torch.from_numpy(te_phys_n)

    # 1. Baseline CNN
    cnn_model = SpectralRIRCNN()
    cnn_model, cnn_temp = _train_model(cnn_model, train_loader, va_mel_t, va_phys_t, va_y, epochs=16)
    with torch.no_grad():
        cnn_test_logits = cnn_model(te_mel_t, te_phys_t).cpu().numpy()
    cnn_metrics, _ = compute_forensics_metrics(te_y, cnn_test_logits, temperature=cnn_temp)

    # 2. Primary AST-Physics Transformer
    ast_model = AcousticASTPhysicsModel()
    ast_model, ast_temp = _train_model(ast_model, train_loader, va_mel_t, va_phys_t, va_y, epochs=20)
    with torch.no_grad():
        ast_test_logits = ast_model(te_mel_t, te_phys_t).cpu().numpy()
    ast_metrics, ast_thresh = compute_forensics_metrics(te_y, ast_test_logits, temperature=ast_temp)

    # Export TorchScript (compatible with PyTorch versions where trace moved to _trace)
    ast_model.eval()
    dummy_mel = torch.randn(1, 64, 94, dtype=torch.float32)
    dummy_phys = torch.randn(1, 24, dtype=torch.float32)
    trace_fn = getattr(torch.jit, "trace", None) or getattr(torch.jit, "_trace", None)
    if trace_fn is not None:
        traced = trace_fn(ast_model, (dummy_mel, dummy_phys), check_trace=False)
        traced.save(str(out_dir / "acousticspace_ast.pt"))
    else:
        torch.save(ast_model.state_dict(), str(out_dir / "acousticspace_ast_weights.pt"))

    # Export ONNX
    onnx_path = out_dir / "acousticspace_ast.onnx"
    torch.onnx.export(
        ast_model,
        (dummy_mel, dummy_phys),
        str(onnx_path),
        input_names=["mel_spec", "physics_vec"],
        output_names=["logits"],
        dynamic_axes={
            "mel_spec": {0: "batch_size"},
            "physics_vec": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Save scaler & calibration metadata
    scaler_payload = {
        "physics_mean": phys_mean.tolist(),
        "physics_std": phys_std.tolist(),
        "temperature": ast_temp,
        "eer_threshold": ast_thresh,
    }
    (out_dir / "scaler.json").write_text(json.dumps(scaler_payload, indent=2), encoding="utf-8")

    report = {
        "dataset_splits": {
            "train_speakers": [s.speaker_id for s in roster["train"]],
            "val_speakers": [s.speaker_id for s in roster["val"]],
            "test_speakers": [s.speaker_id for s in roster["test"]],
            "train_windows": int(tr_y.shape[0]),
            "val_windows": int(va_y.shape[0]),
            "test_windows": int(te_y.shape[0]),
        },
        "baseline_cnn_test": {**cnn_metrics, "temperature": round(cnn_temp, 4)},
        "primary_ast_test": {**ast_metrics, "temperature": round(ast_temp, 4)},
        "training_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export demo WAV files for instant UI testing
    export_demo_samples(smp_dir)
    return report


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(json.dumps(summary, indent=2))
