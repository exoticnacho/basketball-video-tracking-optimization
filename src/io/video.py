"""Decode video, probing, sampling, CFR normalization, dan konversi frame->video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.config import track_config


def probe(path: str | Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"tidak bisa membuka video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return {
        "path": str(path),
        "fps": float(fps),
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_seconds": frame_count / fps if fps else 0.0,
    }


def read_frames(path: str | Path, target_fps: float | None = None):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"tidak bisa membuka video: {path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    if target_fps is None and track_config().get("constant_frame_rate"):
        target_fps = source_fps
    step = 1
    if target_fps and target_fps < source_fps:
        step = max(1, int(round(source_fps / target_fps)))

    frame_idx = 0
    yielded = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_idx % step == 0:
            yield yielded, frame
            yielded += 1
        frame_idx += 1
    capture.release()


def read_frame_dir(directory: str | Path, pattern: str = "*.jpg"):
    directory = Path(directory)
    files = sorted(directory.glob(pattern))
    for i, path in enumerate(files):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        yield i, frame


def frames_to_video(frames, output_path: str | Path, fps: float = 25.0, codec: str = "mp4v"):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("frames kosong")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return str(output_path)


def to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)