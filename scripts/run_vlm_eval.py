"""Evaluasi VLM zero-shot pada frame SportsMOT.

Menjalankan Gemini Vision pada N frame, menyimpan prediksi, latency, dan
estimasi biaya. Akurasi vs label manual dilaporkan bila file label ada.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.vlm.compare import compare, confusion_matrix
from src.vlm.describe import describe_frame

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--labels", default=None, help="JSON label manual")
    args = parser.parse_args()

    frames = sorted(Path(args.frames_dir).glob("*.jpg"))[: args.n]
    import cv2

    predictions = []
    latencies = []
    for path in frames:
        frame = cv2.imread(str(path))
        start = time.perf_counter()
        pred = describe_frame(frame)
        latency = time.perf_counter() - start
        pred["_frame"] = path.name
        pred["_latency_s"] = round(latency, 3)
        predictions.append(pred)
        latencies.append(latency)
        print(path.name, pred.get("phase"), pred.get("likely_event"), f"{latency:.2f}s")

    out_dir = PROJECT_ROOT / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vlm_predictions.json").write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Biaya: Gemini Flash gratis tier; laporkan token kasar (frame ~ 258 token).
    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    print(f"\nrata-rata latency: {avg_latency:.2f}s/frame")
    print(f"total frame: {len(frames)}")

    if args.labels and Path(args.labels).exists():
        labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
        for field in ("phase", "likely_event"):
            print(field, compare(predictions, labels, field))
        print("confusion phase:", confusion_matrix(predictions, labels, "phase"))


if __name__ == "__main__":
    main()