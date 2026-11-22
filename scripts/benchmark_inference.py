"""Benchmark FPS: PyTorch CPU vs ONNX Runtime CPU.

Ekspor model ke ONNX (sekali), lalu ukur FPS pada satu klip pendek.
Keluaran: eval/benchmark_fps.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def benchmark(model_path: str, frames, imgsz: int = 640, warmup: int = 5, runs: int = 3):
    model = YOLO(model_path)
    # warmup
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, verbose=False)
    start = time.perf_counter()
    count = 0
    for _ in range(runs):
        for f in frames:
            model.predict(f, imgsz=imgsz, verbose=False)
            count += 1
    elapsed = time.perf_counter() - start
    return count / elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None)
    parser.add_argument("--frames-dir", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=60)
    args = parser.parse_args()

    if args.video:
        cap = cv2.VideoCapture(args.video)
        frames = []
        while len(frames) < args.max_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
    else:
        files = sorted(Path(args.frames_dir).glob("*.jpg"))[: args.max_frames]
        frames = [cv2.imread(str(p)) for p in files]
        frames = [f for f in frames if f is not None]

    # Ekspor ONNX jika belum ada
    onnx_path = PROJECT_ROOT / "models" / "yolov8n.onnx"
    (PROJECT_ROOT / "models").mkdir(parents=True, exist_ok=True)
    if not onnx_path.exists():
        model = YOLO("yolov8n.pt")
        model.export(format="onnx", imgsz=args.imgsz)
        produced = Path("yolov8n.onnx")
        if not produced.exists():
            produced = PROJECT_ROOT / "yolov8n.onnx"
        if produced.exists():
            produced.replace(onnx_path)

    rows = []
    fps_pt = benchmark("yolov8n.pt", frames, imgsz=args.imgsz)
    rows.append({"backend": "PyTorch CPU", "imgsz": args.imgsz, "fps": round(fps_pt, 2)})

    if onnx_path.exists():
        fps_onnx = benchmark(str(onnx_path), frames, imgsz=args.imgsz)
        rows.append({"backend": "ONNX Runtime CPU", "imgsz": args.imgsz, "fps": round(fps_onnx, 2)})

    import csv

    out_csv = PROJECT_ROOT / "eval" / "benchmark_fps.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()