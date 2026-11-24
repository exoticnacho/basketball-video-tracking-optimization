"""Tracking multi-objek dengan ByteTrack (via ultralytics).

Baseline SORT ada di src/track/sort.py.
"""

from __future__ import annotations

from src.config import track_config
from src.detect.yolo import load_model
from src.io.video import read_frames


def _reset(model):
    try:
        if hasattr(model, "predictor") and model.predictor is not None:
            for tracker in getattr(model.predictor, "trackers", []) or []:
                if hasattr(tracker, "reset"):
                    tracker.reset()
    except Exception:  # noqa: BLE001
        pass


def track_video(path, model_name=None, conf=None, target_fps=None, tiled=False):
    """Generator: (frame_idx, list deteksi dengan track_id)."""
    cfg = track_config()
    if model_name is None:
        model_name = (cfg.get("tracker") and "yolov8n.pt") or "yolov8n.pt"
    # deteksi+tracking lewat ultralytics (ByteTrack).
    model = load_model("yolov8n.pt")
    _reset(model)
    for frame_idx, frame in read_frames(path, target_fps=target_fps):
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=conf if conf is not None else 0.25,
            verbose=False,
        )[0]
        detections = []
        if results.boxes is not None and results.boxes.id is not None:
            for box, track_id in zip(results.boxes, results.boxes.id):
                cls = int(box.cls[0])
                if cls not in (0, 32):
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "track_id": int(track_id),
                        "bbox": (x1, y1, x2, y2),
                        "class_name": "person" if cls == 0 else "ball",
                        "confidence": float(box.conf[0]),
                        "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                    }
                )
        yield frame_idx, detections
    _reset(model)


def track_frames(frames, conf=0.25, model_path=None):
    """Tracking dari generator frame (untuk sumber non-file). Memakai ByteTrack."""
    model = load_model(model_path or "yolov8n.pt")
    _reset(model)
    for frame_idx, frame in frames:
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, verbose=False)[0]
        detections = []
        if results.boxes is not None and results.boxes.id is not None:
            for box, track_id in zip(results.boxes, results.boxes.id):
                cls = int(box.cls[0])
                if cls not in (0, 32):
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "track_id": int(track_id),
                        "bbox": (x1, y1, x2, y2),
                        "class_name": "person" if cls == 0 else "ball",
                        "confidence": float(box.conf[0]),
                        "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                    }
                )
        yield frame_idx, detections
    _reset(model)