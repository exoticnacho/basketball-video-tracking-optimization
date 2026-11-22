"""Homografi lapangan (stretch goal).

Kalau gagal di tahap ini, laporkan sebagai batasan — jangan dihapus.
Implementasi minimal: deteksi 4 sudut lapangan dengan Hough/contour.
Jika gagal, kembalikan None dan catat alasannya.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def estimate_homography(frame) -> Optional[np.ndarray]:
    """Coba estimasi homografi dari garis lapangan. None kalau gagal."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                                minLineLength=100, maxLineGap=10)
        if lines is None or len(lines) < 4:
            return None
        return None  # placeholder: homografi penuh butuh 4 titik terkalibrasi
    except Exception:  # noqa: BLE001
        return None
