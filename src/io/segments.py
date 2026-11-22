"""Normalisasi CFR dan deteksi cut/replay untuk segmentasi video."""

from __future__ import annotations

import cv2
import numpy as np


def normalize_cfr(frames, source_fps: float, target_fps: float | None):
    """Sampling frame ke target_fps bila lebih rendah dari sumber."""
    if not target_fps or target_fps >= source_fps:
        return list(frames), source_fps
    step = max(1, int(round(source_fps / target_fps)))
    sampled = [f for i, f in enumerate(frames) if i % step == 0]
    return sampled, target_fps


def detect_cuts(frames, threshold: float = 35.0, min_gap: int = 5) -> list[int]:
    """Kembalikan index frame tempat cut terdeteksi (1-based start of new segment)."""
    if len(frames) < 2:
        return []
    gray_prev = None
    cuts = []
    last_cut = -min_gap
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90))
        if gray_prev is not None:
            diff = float(np.mean(cv2.absdiff(small, gray_prev)))
            if diff > threshold and i - last_cut >= min_gap:
                cuts.append(i)
                last_cut = i
        gray_prev = small
    return cuts


def segment_frames(frames, cuts: list[int]) -> list[list[int]]:
    """Bagi index frame menjadi segmen (tanpa cut)."""
    boundaries = [0] + cuts + [len(frames)]
    return [
        list(range(boundaries[i], boundaries[i + 1]))
        for i in range(len(boundaries) - 1)
        if boundaries[i + 1] > boundaries[i]
    ]