"""Analisis deteksi bola sebagai fungsi ukuran piksel.

SportsMOT tidak melabeli bola, jadi ini adalah analisis deskriptif atas
deteksi YOLO (bukan akurasi). Keluaran: eval/ball_size_analysis.csv
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT
from src.detect.yolo import detect_frame, BALL_CLASS

SEQ_DIR = PROJECT_ROOT / "data" / "sportsmot" / "train" / "v_-6Os86HzwCs_c001"


def bucket(px: float) -> str:
    if px < 6:
        return "<6"
    if px < 12:
        return "6-11"
    if px < 20:
        return "12-19"
    return ">=20"


def main():
    frames = sorted((SEQ_DIR / "img1").glob("*.jpg"))[::8]
    counts = Counter()
    conf_sum = Counter()
    no_ball = 0
    for path in frames:
        image = cv2.imread(str(path))
        dets = detect_frame(image)
        balls = [d for d in dets if d["class_id"] == BALL_CLASS]
        if not balls:
            no_ball += 1
        for d in balls:
            size = max(d["width_px"], d["height_px"])
            b = bucket(size)
            counts[b] += 1
            conf_sum[b] += d["confidence"]
    n = len(frames)
    out = PROJECT_ROOT / "eval" / "ball_size_analysis.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bucket_px", "deteksi", "rata_confidence", "persen_dari_semua_deteksi"])
        total = sum(counts.values()) or 1
        for b in ("<6", "6-11", "12-19", ">=20"):
            c = counts[b]
            w.writerow([b, c, round(conf_sum[b] / c, 3) if c else 0, round(100 * c / total, 2)])
        w.writerow(["frame_tanpa_bola", no_ball, "", round(100 * no_ball / n, 2)])
    print(f"frame: {n}, deteksi bola: {sum(counts.values())}, tanpa bola: {no_ball} ({100*no_ball/n:.1f}%)")
    print(dict(counts))


if __name__ == "__main__":
    main()