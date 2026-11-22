"""Evaluasi tracking: MOTA, IDF1, HOTA, ID switch per 1000 frame.

Bandingkan ByteTrack vs SORT pada sequence SportsMOT c001.
Keluaran: eval/mot_metrics.csv
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from src.config import detect_config
from src.io.video import read_frame_dir, read_frames
from src.track.bytetrack import track_frames
from src.track.sort import sort_track
from src.detect.yolo import detect_frame

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEQ = "v_-6Os86HzwCs_c001"
SEQ_DIR = PROJECT_ROOT / "data" / "sportsmot" / "train" / SEQ


def _run_tracker(tracker_name: str, frames):
    conf = detect_config().get("conf_threshold", 0.25)
    if tracker_name == "bytetrack":
        return list(track_frames(list(enumerate(frames)), conf=conf))
    # sort
    det_frames = [(i, detect_frame(f, conf=conf)) for i, f in enumerate(frames)]
    return list(sort_track(det_frames))


def _write_mot_result(tracker_name: str, tracked, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{SEQ}.txt"
    lines = []
    for frame_idx, detections in tracked:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            w = x2 - x1
            h = y2 - y1
            conf = det.get("confidence", 1.0)
            lines.append(
                f"{frame_idx + 1},{det['track_id']},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1"
            )
    result_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return result_path


def _evaluate(tracker_name: str, limit: int | None = None):
    img_dir = SEQ_DIR / "img1"
    frames = [cv2_read(p) for p in sorted(img_dir.glob("*.jpg"))]
    frames = [f for f in frames if f is not None]
    if limit:
        frames = frames[:limit]

    tracked = _run_tracker(tracker_name, frames)

    # Tulis result
    results_root = PROJECT_ROOT / "data" / "mot_results"
    tracker_fol = results_root / tracker_name / "data"
    _write_mot_result(tracker_name, tracked, tracker_fol)

    # TrackEval
    import trackeval
    from trackeval.datasets import MotChallenge2DBox
    from trackeval import Evaluator

    gt_folder = str(SEQ_DIR.parent)  # data/sportsmot/train, contains <seq>/
    # SEQ_DIR = data/sportsmot/train/<seq>, so parent = data/sportsmot/train
    gt_folder = str(Path(PROJECT_ROOT, "data", "sportsmot", "train"))
    trackers_folder = str(results_root)

    dataset_config = {
        "GT_FOLDER": gt_folder,
        "TRACKERS_FOLDER": trackers_folder,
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
        "SEQ_INFO": {SEQ: len(frames)},
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        "SKIP_SPLIT_FOL": True,
    }
    dataset = MotChallenge2DBox(dataset_config)
    evaluator = Evaluator({"PRINT_RESULTS": False, "PRINT_ONLY_COMBINED": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False})
    # TrackEval metrics
    from trackeval.metrics import HOTA, CLEAR, Identity

    metrics_list = [HOTA(), CLEAR(), Identity()]
    output_res, _ = evaluator.evaluate([dataset], metrics_list)
    # output_res: dict dataset -> tracker -> seq -> metric
    dataset_name = list(output_res.keys())[0]
    res = output_res[dataset_name][tracker_name][SEQ]
    # res is keyed by class name
    class_res = res.get("pedestrian", res)
    hota = float(class_res["HOTA"].get("HOTA(0)", float("nan")))
    mota = float(class_res["CLEAR"].get("MOTA", float("nan")))
    idf1 = float(class_res["Identity"].get("IDF1", float("nan")))
    idsw = float(class_res["CLEAR"].get("IDSW", float("nan")))
    frames_n = len(frames)
    return {
        "tracker": tracker_name,
        "frames": frames_n,
        "HOTA": round(hota, 4),
        "MOTA": round(mota, 4),
        "IDF1": round(idf1, 4),
        "IDSW": int(idsw),
        "IDSW_per_1000_frames": round(idsw / frames_n * 1000, 2),
    }


def cv2_read(path):
    import cv2

    return cv2.imread(str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    img_dir = SEQ_DIR / "img1"
    frames = [cv2_read(p) for p in sorted(img_dir.glob("*.jpg"))]
    frames = [f for f in frames if f is not None]
    if args.limit:
        frames = frames[: args.limit]

    rows = []
    for name in ("bytetrack", "sort"):
        print(f"menjalankan {name}...")
        rows.append(_evaluate(name, args.limit))

    import csv

    out_csv = PROJECT_ROOT / "eval" / "mot_metrics.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()