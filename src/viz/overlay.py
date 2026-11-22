"""Overlay tracking, heatmap, dan timeline event."""

from __future__ import annotations

from pathlib import Path

import cv2


def draw_tracks(frame, detections, color=(0, 255, 0)):
    output = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f"{det.get('track_id', '?')} {det.get('class_name', '')}"
        cv2.putText(
            output, label, (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
        )
    return output


def save_frame(path: str | Path, frame) -> None:
    cv2.imwrite(str(path), frame)
