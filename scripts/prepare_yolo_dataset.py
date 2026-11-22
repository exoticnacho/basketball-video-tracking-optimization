"""Konversi sequence SportsMOT (MOT format) ke dataset YOLO untuk evaluasi/fine-tune.

SportsMOT hanya melabeli pemain (kelas 0). Bola tidak ada di GT, jadi kelas
'ball' tidak bisa dievaluasi secara kuantitatif (laporkan sebagai batasan).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_gt(gt_path: Path) -> dict[int, list[tuple[int, float, float, float, float]]]:
    """frame -> list of (track_id, x, y, w, h) in pixel."""
    result: dict[int, list] = {}
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        frame = int(float(parts[0]))
        track_id = int(float(parts[1]))
        x, y, w, h = (float(v) for v in parts[2:6])
        result.setdefault(frame, []).append((track_id, x, y, w, h))
    return result


def prepare(sequence_dir: Path, out_dir: Path, val_frames: int = 200):
    seq_dir = sequence_dir
    img_dir = seq_dir / "img1"
    gt_path = seq_dir / "gt" / "gt.txt"
    if not gt_path.exists():
        # try meta
        gt_path = seq_dir / "meta" / "gt.txt"
    if not gt_path.exists():
        raise FileNotFoundError(f"gt.txt tidak ditemukan di {seq_dir}")

    seqinfo = {}
    si_path = seq_dir / "seqinfo.ini"
    if not si_path.exists():
        si_path = seq_dir / "meta" / "seqinfo.ini"
    for line in si_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            seqinfo[k.strip()] = v.strip()
    width = int(seqinfo["imWidth"])
    height = int(seqinfo["imHeight"])
    total = int(seqinfo["seqLength"])

    gt = parse_gt(gt_path)

    # bersihkan output
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    val_start = total - val_frames + 1
    for frame_idx in range(1, total + 1):
        img_path = img_dir / f"{frame_idx:06d}.jpg"
        if not img_path.exists():
            continue
        split = "val" if frame_idx >= val_start else "train"
        target_img = out_dir / "images" / split / f"{frame_idx:06d}.jpg"
        shutil.copy2(img_path, target_img)
        label_lines = []
        for track_id, x, y, w, h in gt.get(frame_idx, []):
            cx = (x + w / 2) / width
            cy = (y + h / 2) / height
            nw = w / width
            nh = h / height
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        (out_dir / "labels" / split / f"{frame_idx:06d}.txt").write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8"
        )

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {out_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: player\n",
        encoding="utf-8",
    )
    print(f"dataset siap: {out_dir}")
    print(f"  total frame {total}, val mulai frame {val_start}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-dir", required=True)
    parser.add_argument("--out", default="data/yolo_dataset")
    parser.add_argument("--val-frames", type=int, default=200)
    args = parser.parse_args()
    prepare(Path(args.sequence_dir), Path(args.out), args.val_frames)


if __name__ == "__main__":
    main()