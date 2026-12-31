# AcousticSpace — Audio Deepfake Detection via Room Impulse Response & Spectral Physics

> **Month 1 · Capstone 1 of 3** | Machine Learning Systems & Inference Engineering

AcousticSpace decomposes foreground vocal cadence from background Room Impulse Response (RIR) reflections and breathing intervals using deterministic DSP feature extraction, an Audio Spectrogram Transformer (AST) fused with spectral/reverb physics embeddings, ONNX Runtime CPU inference, and an interactive Wavesurfer.js forensics dashboard.

## Architecture

```mermaid
flowchart LR
    A[Audio Upload + Magic-Byte Guard] --> B[Deterministic 16kHz DSP + RIR Physics]
    B --> C[ONNX Runtime AST-Physics Classifier]
    C --> D[Temperature Calibration + Sliding-Window Attribution]
    D --> E[FastAPI + Prometheus + SQLite Audit]
    E --> F[React + Wavesurfer.js Forensics UI]
```

## Core Engineering Capabilities

- **Deterministic Preprocessing Parity**: Single shared `AcousticPreprocessor` (`backend/app/dsp/preprocessor.py`) used identically across offline training and online FastAPI inference.
- **RIR & Spectral Physics Fusion**: Extracts Schroeder backward integration RT60/EDT, Direct-to-Reverberant Ratio (DRR), sub-band decay spread, noise-floor drift, spectral flux, MFCC deltas, and phase dispersion alongside Log-Mel patches.
- **Speaker-Disjoint Training & Calibration**: Evaluates baseline `SpectralRIRCNN` vs primary `AcousticASTPhysicsModel` on strictly disjoint held-out speakers with temperature scaling calibration (reporting EER, ROC-AUC, and Brier Score) and exports to **ONNX** + **TorchScript**.
- **Security & Observability**: Magic-byte container verification (`RIFF/WAVE`, `ID3/MP3`, `fLaC`, `OggS`), 25 MB / 120s ceilings, rate limiting (`slowapi`), security headers, optional `X-API-Key`, structured JSON logs (`structlog`), and Prometheus `/metrics`.
- **Interactive Forensics UI**: Wavesurfer.js waveform with clickable red anomalous regions, Log-Mel spectrogram heatmap, RIR physics telemetry, audit history, and JSON/CSV report exports.

## Quickstart

### Backend (Train, Test & Serve)
```bash
cd backend
pip install -r requirements.txt
python -m app.ml.train
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Single-Command Docker Stack
```bash
docker compose up --build
```
