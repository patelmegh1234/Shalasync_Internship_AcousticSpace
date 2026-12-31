"""FastAPI REST endpoints for AcousticSpace forensics, batch inference, samples, and reports."""

from __future__ import annotations

import csv
import io
import json

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import limiter, validate_audio_upload, verify_api_key
from app.db.models import (
    get_record_by_id,
    get_session_factory,
    list_recent_records,
    save_forensics_record,
)
from app.services.inference import get_forensics_engine

router = APIRouter()
SessionLocal = get_session_factory()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/health")
def health_check() -> dict:
    engine = get_forensics_engine()
    settings = get_settings()
    return {
        "status": "healthy" if engine.is_ready else "degraded_missing_model",
        "service": settings.app_name,
        "version": settings.app_version,
        "model_ready": engine.is_ready,
    }


@router.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/api/v1/model/metrics")
def get_model_eval_metrics() -> dict:
    engine = get_forensics_engine()
    return {
        "model_ready": engine.is_ready,
        "temperature": engine.temperature,
        "evaluation": engine.eval_metrics,
    }


@router.get("/api/v1/samples")
def list_demo_samples() -> dict:
    settings = get_settings()
    samples = []
    if settings.samples_dir.exists():
        for p in sorted(settings.samples_dir.glob("*.wav")):
            samples.append(
                {
                    "id": p.name,
                    "filename": p.name,
                    "size_bytes": p.stat().st_size,
                    "category": "bonafide" if "bonafide" in p.name else "deepfake",
                }
            )
    return {"samples": samples}


@router.get("/api/v1/samples/{sample_name}")
def download_demo_sample(sample_name: str) -> FileResponse:
    settings = get_settings()
    safe = sample_name.split("/")[-1].split("\\")[-1]
    target = (settings.samples_dir / safe).resolve()
    if not str(target).startswith(str(settings.samples_dir.resolve())) or not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sample not found.")
    return FileResponse(path=target, media_type="audio/wav", filename=safe)


@router.post("/api/v1/analyze", dependencies=[Depends(verify_api_key)])
@limiter.limit(lambda: get_settings().rate_limit_analyze)
async def analyze_audio_clip(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict:
    raw_bytes = await file.read()
    safe_name, audio_fmt = validate_audio_upload(raw_bytes, file.filename)

    engine = get_forensics_engine()
    try:
        result = engine.analyze_bytes(raw_bytes, safe_name, audio_fmt)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    save_forensics_record(db, result)
    return result


@router.post("/api/v1/analyze/batch", dependencies=[Depends(verify_api_key)])
@limiter.limit(lambda: get_settings().rate_limit_batch)
async def analyze_audio_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    if len(files) > settings.max_batch_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch exceeds maximum of {settings.max_batch_files} audio files.",
        )

    engine = get_forensics_engine()
    results = []
    for f in files:
        raw_bytes = await f.read()
        safe_name, audio_fmt = validate_audio_upload(raw_bytes, f.filename)
        try:
            res = engine.analyze_bytes(raw_bytes, safe_name, audio_fmt)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"{safe_name}: {exc}",
            ) from exc
        save_forensics_record(db, res)
        results.append(res)

    return {"count": len(results), "results": results}


@router.get("/api/v1/history")
def get_analysis_history(
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict:
    return {"items": list_recent_records(db, limit=limit)}


@router.get("/api/v1/reports/{analysis_id}")
def export_forensics_report(
    analysis_id: str,
    format: str = Query(default="json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
) -> Response:
    record = get_record_by_id(db, analysis_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis ID not found.")

    if format == "json":
        return Response(
            content=json.dumps(record, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="acousticspace_{analysis_id}.json"'},
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "analysis_id",
            "filename",
            "verdict",
            "overall_spoof_prob",
            "segment_index",
            "start_sec",
            "end_sec",
            "segment_spoof_prob",
            "rt60_sec",
            "drr_db",
            "rir_stability_index",
            "hf_rolloff_ratio",
            "segment_label",
        ]
    )
    for seg in record.get("segments", []):
        writer.writerow(
            [
                record["analysis_id"],
                record["filename"],
                record["verdict"],
                record["spoof_probability"],
                seg["segment_index"],
                seg["start_sec"],
                seg["end_sec"],
                seg["spoof_probability"],
                seg["rt60_sec"],
                seg["drr_db"],
                seg["rir_stability_index"],
                seg["hf_rolloff_ratio"],
                seg["label"],
            ]
        )
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="acousticspace_{analysis_id}.csv"'},
    )
