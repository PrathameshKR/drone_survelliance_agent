from datetime import datetime, timezone
from sqlalchemy import String, Text, DateTime, Float, Integer, ForeignKey, JSON, Boolean, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector
from app.db import Base

def utcnow():
    return datetime.now(timezone.utc)

class MonitoringConfigRecord(Base):
    __tablename__ = "monitoring_configs"
    id: Mapped[int] = mapped_column(primary_key=True)
    instruction: Mapped[str] = mapped_column(Text)
    config_json: Mapped[dict] = mapped_column(JSON)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class VideoRecord(Base):
    __tablename__ = "videos"
    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    fps: Mapped[float] = mapped_column(Float, default=0)
    frame_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    frames = relationship("FrameRecord", back_populates="video", cascade="all, delete-orphan")

class FrameRecord(Base):
    __tablename__ = "frames"
    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    frame_number: Mapped[int] = mapped_column(Integer, index=True)
    timestamp_seconds: Mapped[float] = mapped_column(Float, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    embedding: Mapped[list | None] = mapped_column(Vector(512), nullable=True)
    video = relationship("VideoRecord", back_populates="frames")
    detections = relationship("DetectionRecord", back_populates="frame", cascade="all, delete-orphan")

class DetectionRecord(Base):
    __tablename__ = "detections"
    id: Mapped[int] = mapped_column(primary_key=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("frames.id", ondelete="CASCADE"), index=True)
    track_id: Mapped[int | None] = mapped_column(Integer, index=True)
    label: Mapped[str] = mapped_column(String(120), index=True)
    requested_description: Mapped[str] = mapped_column(Text)
    clip_score: Mapped[float] = mapped_column(Float)
    yolo_confidence: Mapped[float] = mapped_column(Float)
    bbox: Mapped[dict] = mapped_column(JSON)
    attributes: Mapped[dict] = mapped_column(JSON, default=dict)
    frame = relationship("FrameRecord", back_populates="detections")

class EventRecord(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    track_id: Mapped[int | None] = mapped_column(Integer, index=True)
    event_type: Mapped[str] = mapped_column(String(80), index=True)
    description: Mapped[str] = mapped_column(Text)
    timestamp_seconds: Mapped[float] = mapped_column(Float, index=True)
    location: Mapped[str] = mapped_column(String(160), default="unknown")
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class AlertRecord(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    severity: Mapped[str] = mapped_column(String(30), default="medium")
    message: Mapped[str] = mapped_column(Text)
    rule: Mapped[str] = mapped_column(String(100))
    timestamp_seconds: Mapped[float] = mapped_column(Float)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
