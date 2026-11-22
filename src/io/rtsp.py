"""Pembacaan stream RTSP dengan reconnect otomatis + metrik pemulihan."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2


@dataclass
class StreamStats:
    frames_read: int = 0
    reconnects: int = 0
    downtime_seconds: float = 0.0
    first_frame_time: float | None = None
    last_frame_time: float | None = None


def open_stream(url: str, retries: int = 10, delay: float = 2.0):
    for attempt in range(retries):
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if capture.isOpened():
            return capture
        time.sleep(delay)
    raise RuntimeError(f"gagal membuka stream RTSP: {url}")


def read_stream(url: str, duration_seconds: float | None = None, reconnect_delay: float = 2.0):
    """Generator (frame, stats). Reconnect otomatis kalau stream putus."""
    stats = StreamStats()
    capture = None
    started = time.perf_counter()
    while True:
        if duration_seconds is not None and time.perf_counter() - started >= duration_seconds:
            break
        if capture is None or not capture.isOpened():
            t0 = time.perf_counter()
            try:
                capture = open_stream(url, retries=5, delay=reconnect_delay)
            except RuntimeError:
                stats.reconnects += 1
                stats.downtime_seconds += time.perf_counter() - t0
                time.sleep(reconnect_delay)
                continue
            if stats.first_frame_time is None:
                stats.first_frame_time = time.perf_counter()
            # kalau ini reconnect (bukan pertama), catat downtime
            if stats.frames_read > 0:
                stats.reconnects += 1
        ok, frame = capture.read()
        if not ok:
            if capture is not None:
                capture.release()
            capture = None
            continue
        stats.frames_read += 1
        stats.last_frame_time = time.perf_counter()
        yield frame, stats
    if capture is not None:
        capture.release()