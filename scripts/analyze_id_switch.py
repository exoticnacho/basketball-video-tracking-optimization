"""Analisis ID switch: contoh frame + penyebab dominan.

Membaca GT (MOT) dan hasil ByteTrack, lalu mencatat perubahan pemetaan
GT-id -> tracker-id beserta konteks (oklusi, kepadatan, jarak).
Keluaran: eval/id_switch_examples.csv
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.config import PROJECT_ROOT

SEQ = "v_-6Os86HzwCs_c001"
SEQ_DIR = PROJECT_ROOT / "data" / "sportsmot" / "train" / SEQ
RESULT = PROJECT_ROOT / "data" / "mot_results" / "bytetrack" / "data" / f"{SEQ}.txt"


def load_gt(path: Path):
    data = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue
        try:
            frame, tid = int(float(p[0])), int(float(p[1]))
            x, y, w, h = (float(v) for v in p[2:6])
        except ValueError:
            continue
        data[frame][tid] = (x, y, w, h)
    return data


def load_tracker(path: Path):
    data = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue
        try:
            frame, tid = int(float(p[0])), int(float(p[1]))
            x, y, w, h = (float(v) for v in p[2:6])
        except ValueError:
            continue
        data[frame].append((tid, x, y, w, h))
    return data


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0


def main():
    gt = load_gt(SEQ_DIR / "gt" / "gt.txt")
    tr = load_tracker(RESULT)
    assignment = {}  # gt_id -> tracker_id
    events = []
    for frame in sorted(gt.keys()):
        for gt_id, box in gt[frame].items():
            candidates = tr.get(frame, [])
            if not candidates:
                continue
            best = max(candidates, key=lambda c: iou(box, c[1:]))
            if best[0] < 0:
                continue
            assigned = best[0]
            prev = assignment.get(gt_id)
            if prev is not None and prev != assigned:
                cx = box[0] + box[2] / 2
                cy = box[1] + box[3] / 2
                near = sum(
                    1
                    for other in gt[frame].values()
                    if other is not box
                    and ((other[0] + other[2] / 2 - cx) ** 2 + (other[1] + other[3] / 2 - cy) ** 2) ** 0.5 < 80
                )
                overlap = max((iou(box, o) for k, o in gt[frame].items() if k != gt_id), default=0)
                cause = "oklusi" if overlap > 0.15 else ("blob berdekatan" if near >= 2 else "pergerakan cepat")
                events.append(
                    {
                        "frame": frame,
                        "gt_id": gt_id,
                        "tracker_id_lama": prev,
                        "tracker_id_baru": assigned,
                        "penyebab": cause,
                        "tetangga_dekat": near,
                        "max_iou_dengan_pemain_lain": round(overlap, 3),
                    }
                )
            assignment[gt_id] = assigned

    out = PROJECT_ROOT / "eval" / "id_switch_examples.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(events[0].keys()) if events else ["frame"])
        w.writeheader()
        w.writerows(events[:50])
    print("id switch terdeteksi:", len(events))
    print("penyebab:", Counter(e["penyebab"] for e in events))
    print(f"contoh tersimpan: {out}")


if __name__ == "__main__":
    main()