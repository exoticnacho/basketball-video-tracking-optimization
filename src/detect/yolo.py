"""Deteksi objek dengan YOLO. Kelas yang dipakai: person (0) dan sports ball (32).

Model diunduh otomatis oleh ultralytics saat pertama kali dipakai
(~6 MB untuk yolov8n). Semua ambang baca dari configs/detect.yaml.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import detect_config

PERSON_CLASS = 0
BALL_CLASS = 32


@lru_cache(maxsize=4)
def load_model(name: str | None = None) -> YOLO:
    if name is None:
        name = detect_config().get("model", "yolov8n.pt")
    return YOLO(name)


def _resize(frame: np.ndarray, target_width: int) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame, 1.0
    scale = target_width / w
    return cv2.resize(frame, (target_width, int(h * scale))), scale


def detect_frame(frame: np.ndarray, model=None, conf=None, iou=None, tiled: bool = False) -> list[dict]:
    cfg = detect_config()
    if model is None:
        model = load_model(cfg.get("model"))
    if conf is None:
        conf = cfg.get("conf_threshold", 0.25)
    ball_conf = cfg.get("ball_conf_threshold", 0.01)
    if iou is None:
        iou = cfg.get("iou_threshold", 0.45)
    img_size = cfg.get("inference_img_size", 1280)

    working, scale = _resize(frame, img_size)
    if not tiled:
        return _run_model(model, working, frame.shape, conf, iou, scale, ball_conf=ball_conf)

    # Tiled inference untuk objek kecil (SAHI-like, tanpa dependensi tambahan).
    tiles = []
    h, w = working.shape[:2]
    step_x = w // 2
    step_y = h // 2
    for y in (0, h // 2):
        for x in (0, w // 2):
            tiles.append((x, y, working[y : y + h // 2, x : x + w // 2]))
    detections = []
    for x, y, tile in tiles:
        if tile.size == 0:
            continue
        tile_dets = _run_model(model, tile, frame.shape, conf, iou, scale, offset=(x, y), ball_conf=ball_conf)
        detections.extend(tile_dets)
    return _nms(detections, iou)


def _run_model(model, image, original_shape, conf, iou, scale, offset=(0, 0), ball_conf=0.01) -> list[dict]:
    # Inference sekali pada ambang bola (lebih rendah), lalu filter person
    # dengan ambang utama. Ini murah dan tidak perlu dua pass.
    effective_conf = min(conf, ball_conf)
    results = model.predict(image, conf=effective_conf, iou=iou, verbose=False)[0]
    detections = []
    oh, ow = original_shape[:2]
    for box in results.boxes:
        cls = int(box.cls[0])
        if cls not in (PERSON_CLASS, BALL_CLASS):
            continue
        box_conf = float(box.conf[0])
        if cls == PERSON_CLASS and box_conf < conf:
            continue
        if cls == BALL_CLASS and box_conf < ball_conf:
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        # kembalikan ke koordinat frame asli
        x1 = (x1 + offset[0]) / scale
        y1 = (y1 + offset[1]) / scale
        x2 = (x2 + offset[0]) / scale
        y2 = (y2 + offset[1]) / scale
        detections.append(
            {
                "bbox": (x1, y1, x2, y2),
                "class_id": cls,
                "class_name": "person" if cls == PERSON_CLASS else "ball",
                "confidence": box_conf,
                "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                "width_px": x2 - x1,
                "height_px": y2 - y1,
            }
        )
    return detections


def _nms(detections: list[dict], iou_threshold: float) -> list[dict]:
    if not detections:
        return detections
    boxes = np.array([d["bbox"] for d in detections])
    scores = np.array([d["confidence"] for d in detections])
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _iou(boxes[i], boxes[rest])
        order = rest[ious < iou_threshold]
    return [detections[i] for i in keep]


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b.T if b.ndim == 2 else (b[0], b[1], b[2], b[3])
    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)
    inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / np.maximum(union, 1e-9)


def detect_video(path, target_fps=None, conf=None, tiled=False):
    from src.io.video import read_frames

    for frame_idx, frame in read_frames(path, target_fps=target_fps):
        yield frame_idx, detect_frame(frame, conf=conf, tiled=tiled)