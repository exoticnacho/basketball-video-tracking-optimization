"""Model database P2: sesi, lintasan, dan event.

Dibuat dengan SQLAlchemy sehingga bisa dipakai di SQLite (default) maupun
PostgreSQL kalau DATABASE_URL diisi.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from src.config import DB_URL

Base = declarative_base()


class Session(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    video_path = Column(String, nullable=False)
    fps = Column(Float, nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    frame_count = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    tracks = relationship("Track", back_populates="session", cascade="all, delete-orphan")
    events = relationship("Event", back_populates="session", cascade="all, delete-orphan")


class Track(Base):
    __tablename__ = "tracks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    track_id = Column(Integer, nullable=False)
    frame_idx = Column(Integer, nullable=False)
    x1 = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    x2 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    class_name = Column(String, nullable=False)

    session = relationship("Session", back_populates="tracks")


class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    event_type = Column(String, nullable=False)
    frame_start = Column(Integer, nullable=False)
    frame_end = Column(Integer, nullable=False)
    track_ids = Column(JSON, nullable=False)
    payload = Column(JSON, nullable=False)

    session = relationship("Session", back_populates="events")


def make_engine():
    return create_engine(DB_URL, echo=False)


def make_session_factory():
    engine = make_engine()
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)
