"""Evaluasi tracking: MOTA, IDF1, HOTA, ID switch per 1000 frame.

Bisa memakai detector pretrained atau fine-tuned, dan sequence apa pun
yang punya gt.txt (MOT format).

Contoh:
    python scripts/evaluate_mot.py --tag pretrained
    python scripts/evaluate_mot.py --tag finetuned --model models/yolov8n_finetuned.pt
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT, detect_config
from src.detect.yolo import detect_frame
from src.track.bytetrack import track_frames
from src.track.sort import sort_track

DEFAULT_SEQ = "v_-6Os86HzwCs_c001"
DEFAULT_SEQ_DIR = PROJECT_ROOT / "data" / "sportsmot" / "train" / DEFAULT_SEQ


def _run_tracker(tracker_name: str, frames, model_path: str | None):
    conf = detect_config().get("conf_threshold", 0.25)
    if tracker_name == "bytetrack":
        return list(track_frames(list(enumerate(frames)), conf=conf, model_path=model_path))
    model = None
    if model_path:
        from ultralytics import YOLO

        model = YOLO(model_path)
    det_frames = [(i, detect_frame(f, conf=conf, model=model)) for i, f in enumerate(frames)]
    return list(sort_track(det_frames))


def _write_mot_result(seq: str, tracker_name: str, tracked, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{seq}.txt"
    lines = []
    for frame_idx, detections in tracked:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            w, h = x2 - x1, y2 - y1
            conf = det.get("confidence", 1.0)
            lines.append(
                f"{frame_idx + 1},{det['track_id']},{x1:.2f},{y1:.2f},"
                f"{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1"
            )
    result_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return result_path


def evaluate(tracker_name, seq_dir, model_path, tag, limit=None):
    seq = seq_dir.name
    frames = [cv2.imread(str(p)) for p in sorted((seq_dir / "img1").glob("*.jpg"))]
    frames = [f for f in frames if f is not None]
    if limit:
        frames = frames[:limit]

    tracked = _run_tracker(tracker_name, frames, model_path)

    results_root = PROJECT_ROOT / "data" / "mot_results" / tag
    _write_mot_result(seq, tracker_name, tracked, results_root / tracker_name / "data")

    from trackeval import Evaluator
    from trackeval.datasets import MotChallenge2DBox
    from trackeval.metrics import CLEAR, HOTA, Identity

    dataset_config = {
        "GT_FOLDER": str(seq_dir.parent),
        "TRACKERS_FOLDER": str(results_root),
        "OUTPUT_FOLDER": str(PROJECT_ROOT / "eval" / "mot_output"),
        "TRACKERS_TO_EVAL": [tracker_name],
        "CLASSES_TO_EVAL": ["pedestrian"],
        "BENCHMARK": "MOT17",
        "SPLIT_TO_EVAL": "train",
        "INPUT_AS_ZIP": False,
        "PRINT_CONFIG": False,
        "DO_PREPROC": True,
        "TRACKER_SUB_FOLDER": "data",
        "OUTPUT_SUB_FOLDER": "",
        "TRACKER_DISPLAY_NAMES": None,
        "SEQMAP_FOLDER": None,
        "SEQMAP_FILE": None,
        "SEQ_INFO": {seq: len(frames)},
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        "SKIP_SPLIT_FOL": True,
    }
    dataset = MotChallenge2DBox(dataset_config)
    evaluator = Evaluator({
        "PRINT_RESULTS": False, "PRINT_ONLY_COMBINED": False,
        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
    })
    output_res, _ = evaluator.evaluate([dataset], [HOTA(), CLEAR(), Identity()])
    dataset_name = list(output_res.keys())[0]
    res = output_res[dataset_name][tracker_name][seq]
    class_res = res.get("pedestrian", res)
    hota = float(class_res["HOTA"].get("HOTA(0)", float("nan")))
    mota = float(class_res["CLEAR"].get("MOTA", float("nan")))
    idf1 = float(class_res["Identity"].get("IDF1", float("nan")))
    idsw = float(class_res["CLEAR"].get("IDSW", float("nan")))
    return {
        "tag": tag,
        "sequence": seq,
        "model": model_path or "yolov8n.pt",
        "tracker": tracker_name,
        "frames": len(frames),
        "HOTA": round(hota, 4),
        "MOTA": round(mota, 4),
        "IDF1": round(idf1, 4),
        "IDSW": int(idsw),
        "IDSW_per_1000_frames": round(idsw / len(frames) * 1000, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=None, help="path model YOLO; default pretrained")
    parser.add_argument("--seq-dir", default=str(DEFAULT_SEQ_DIR))
    parser.add_argument("--tag", default="pretrained", help="label hasil (mis. finetuned)")
    parser.add_argument("--out", default="eval/mot_metrics.csv")
    args = parser.parse_args()

    rows = []
    for name in ("bytetrack", "sort"):
        print(f"menjalankan {name} ({args.tag})...", flush=True)
        rows.append(evaluate(name, Path(args.seq_dir), args.model, args.tag, args.limit))

    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
