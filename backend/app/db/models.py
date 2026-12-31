"""SQLAlchemy persistence models for AcousticSpace forensics history."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


class ForensicsRecord(Base):
    """Persisted audio forensics analysis entry."""

    __tablename__ = "forensics_records"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(160), nullable=False)
    audio_format: Mapped[str] = mapped_column(String(16), nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)
    spoof_probability: Mapped[float] = mapped_column(Float, nullable=False)
    verdict: Mapped[str] = mapped_column(String(24), nullable=False)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)
    anomalous_segments_count: Mapped[int] = mapped_column(Integer, default=0)
    report_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )


def get_session_factory():
    settings = get_settings()
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, class_=Session)


def save_forensics_record(session: Session, payload: dict[str, Any]) -> None:
    record = ForensicsRecord(
        id=payload["analysis_id"],
        filename=payload["filename"],
        audio_format=payload["audio_format"],
        duration_sec=float(payload["duration_sec"]),
        spoof_probability=float(payload["spoof_probability"]),
        verdict=payload["verdict"],
        inference_ms=float(payload["inference_ms"]),
        anomalous_segments_count=len(payload.get("anomalous_segments", [])),
        report_json=json.dumps(payload),
    )
    session.add(record)
    session.commit()


def list_recent_records(session: Session, limit: int = 25) -> list[dict[str, Any]]:
    rows = session.query(ForensicsRecord).order_by(ForensicsRecord.created_at.desc()).limit(limit).all()
    return [
        {
            "analysis_id": r.id,
            "filename": r.filename,
            "audio_format": r.audio_format,
            "duration_sec": r.duration_sec,
            "spoof_probability": r.spoof_probability,
            "verdict": r.verdict,
            "inference_ms": r.inference_ms,
            "anomalous_segments_count": r.anomalous_segments_count,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


def get_record_by_id(session: Session, analysis_id: str) -> dict[str, Any] | None:
    row = session.query(ForensicsRecord).filter(ForensicsRecord.id == analysis_id).first()
    if row is None:
        return None
    return json.loads(row.report_json)
