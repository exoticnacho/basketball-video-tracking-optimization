"""Evaluasi deteksi: mAP@0.5 dan mAP@0.5:0.95 per kelas.

Bandingkan model pretrained (yolov8n.pt) vs fine-tuned (jika ada).
Keluaran: eval/detect_metrics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def evaluate(model_path: str, data_yaml: Path, imgsz: int = 1280):
    model = YOLO(model_path)
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, verbose=False)
    box = metrics.box
    return {
        "model": model_path,
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-dir", required=True)
    parser.add_argument("--out", default="data/yolo_dataset")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--val-frames", type=int, default=200)
    args = parser.parse_args()

    from scripts.prepare_yolo_dataset import prepare

    seq_dir = Path(args.sequence_dir)
    out_dir = Path(args.out)
    prepare(seq_dir, out_dir, args.val_frames)
    data_yaml = out_dir / "data.yaml"

    rows = []
    rows.append(evaluate("yolov8n.pt", data_yaml, args.imgsz))

    ft_path = PROJECT_ROOT / "models" / "yolov8n_finetuned.pt"
    if ft_path.exists():
        rows.append(evaluate(str(ft_path), data_yaml, args.imgsz))
    else:
        print("model fine-tuned tidak ditemukan; hanya pretrained yang dievaluasi")

    out_csv = PROJECT_ROOT / "eval" / "detect_metrics.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    import csv

    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()