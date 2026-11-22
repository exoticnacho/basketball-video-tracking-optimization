"""Repository P2: simpan sesi, lintasan, dan event; query untuk optimizer."""

from __future__ import annotations

from src.db.models import Event, Session, Track, make_session_factory


class Repository:
    def __init__(self, session_factory=None):
        self.session_factory = session_factory or make_session_factory()

    def create_session(self, name, video_path, fps, width, height, frame_count):
        with self.session_factory() as db:
            session = Session(
                name=name,
                video_path=video_path,
                fps=fps,
                width=width,
                height=height,
                frame_count=frame_count,
            )
            db.add(session)
            db.commit()
            db.refresh(session)
            return session.id

    def add_tracks(self, session_id, tracks):
        with self.session_factory() as db:
            db.bulk_save_objects([Track(session_id=session_id, **track) for track in tracks])
            db.commit()

    def add_events(self, session_id, events):
        with self.session_factory() as db:
            db.bulk_save_objects([Event(session_id=session_id, **event) for event in events])
            db.commit()

    def session_summary(self, session_id):
        with self.session_factory() as db:
            session = db.get(Session, session_id)
            if session is None:
                return None
            return {
                "id": session.id,
                "name": session.name,
                "video_path": session.video_path,
                "fps": session.fps,
                "width": session.width,
                "height": session.height,
                "frame_count": session.frame_count,
                "tracks": db.query(Track).filter_by(session_id=session_id).count(),
                "events": db.query(Event).filter_by(session_id=session_id).count(),
            }

    def list_sessions(self):
        with self.session_factory() as db:
            rows = db.query(Session).order_by(Session.id.desc()).all()
            return [
                {
                    "id": s.id,
                    "name": s.name,
                    "fps": s.fps,
                    "width": s.width,
                    "height": s.height,
                    "frame_count": s.frame_count,
                }
                for s in rows
            ]

    def tracks_for_session(self, session_id):
        with self.session_factory() as db:
            rows = db.query(Track).filter_by(session_id=session_id).all()
            return [
                {
                    "track_id": r.track_id,
                    "frame_idx": r.frame_idx,
                    "bbox": (r.x1, r.y1, r.x2, r.y2),
                    "confidence": r.confidence,
                    "class_name": r.class_name,
                }
                for r in rows
            ]

    def events_for_session(self, session_id):
        with self.session_factory() as db:
            rows = db.query(Event).filter_by(session_id=session_id).all()
            return [
                {
                    "id": r.id,
                    "event_type": r.event_type,
                    "frame_start": r.frame_start,
                    "frame_end": r.frame_end,
                    "track_ids": r.track_ids,
                    "payload": r.payload,
                }
                for r in rows
            ]