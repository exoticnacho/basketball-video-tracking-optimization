"""Evaluasi VLM zero-shot pada frame SportsMOT.

Ground truth objektif: jumlah pemain di lapangan dari anotasi gt.txt (MOT).
Field `phase` dan `likely_event` dilaporkan sebagai distribusi, bukan akurasi,
karena tidak ada label manual untuk keduanya.

Keluaran: eval/vlm_predictions.json, eval/vlm_metrics.csv
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT
from src.vlm.describe import describe_frame

SEQ = "v_-6Os86HzwCs_c001"
SEQ_DIR = PROJECT_ROOT / "data" / "sportsmot" / "train" / SEQ


def parse_gt_count(path: Path) -> dict[int, int]:
    counts: dict[int, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            frame = int(float(parts[0]))
        except ValueError:
            continue
        counts[frame] = counts.get(frame, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="jumlah frame yang disampel")
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "gemini"])
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="lanjut dari prediksi yang sudah ada")
    parser.add_argument("--mixed", action="store_true", help="selang-seling OpenRouter dan Ollama")
    args = parser.parse_args()

    out = PROJECT_ROOT / "eval"
    out.mkdir(exist_ok=True)
    pred_path = out / "vlm_predictions.json"

    gt_counts = parse_gt_count(SEQ_DIR / "gt" / "gt.txt")
    frames = sorted((SEQ_DIR / "img1").glob("*.jpg"))
    stride = args.stride or max(1, len(frames) // args.n)
    selected = frames[::stride][: args.n]

    predictions = []
    done = set()
    if args.resume and pred_path.exists():
        predictions = json.loads(pred_path.read_text(encoding="utf-8"))
        done = {p["_frame"] for p in predictions}

    for path in selected:
        if path.name in done:
            continue
        frame_idx = int(path.stem)
        gt = gt_counts.get(frame_idx, 0)
        image = cv2.imread(str(path))
        provider = args.provider
        if args.mixed:
            provider = "openrouter" if len(predictions) % 2 == 0 else "ollama"
        pred = describe_frame(image, provider=provider)
        pred["_frame"] = path.name
        pred["_gt_players"] = gt
        pred["_ok_exact"] = pred.get("players_visible") == gt
        pred["_ok_tol1"] = abs((pred.get("players_visible") or -99) - gt) <= 1
        predictions.append(pred)
        pred_path.write_text(json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8")
        meta = pred.get("_meta", {})
        print(
            f"{path.name}: gt={gt} pred={pred.get('players_visible')} "
            f"phase={pred.get('phase')} tokens={meta.get('tokens')} "
            f"cost={meta.get('cost_usd')} {meta.get('latency_s')}s",
            flush=True,
        )

    n = len(predictions)
    exact = sum(1 for p in predictions if p["_ok_exact"])
    tol1 = sum(1 for p in predictions if p["_ok_tol1"])
    parse_ok = sum(1 for p in predictions if not p.get("parse_error"))
    tokens = sum((p.get("_meta", {}).get("tokens") or 0) for p in predictions)
    cost = sum((p.get("_meta", {}).get("cost_usd") or 0) for p in predictions)
    latency = sum((p.get("_meta", {}).get("latency_s") or 0) for p in predictions)

    from collections import Counter as _Counter
    provider_counts = _Counter(p.get("_meta", {}).get("provider") for p in predictions)
    metrics = [
        {"metrik": "frame evaluated", "nilai": n},
        {"metrik": "frame via openrouter", "nilai": provider_counts.get("openrouter", 0)},
        {"metrik": "frame via ollama", "nilai": provider_counts.get("ollama", 0)},
        {"metrik": "akurasi players_visible (exact)", "nilai": round(exact / n, 4)},
        {"metrik": "akurasi players_visible (±1)", "nilai": round(tol1 / n, 4)},
        {"metrik": "valid JSON rate", "nilai": round(parse_ok / n, 4)},
        {"metrik": "total token", "nilai": tokens},
        {"metrik": "biaya USD", "nilai": round(cost, 6)},
        {"metrik": "rata-rata latency s", "nilai": round(latency / n, 3)},
    ]
    import csv

    with (out / "vlm_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metrik", "nilai"])
        w.writeheader()
        w.writerows(metrics)

    print("\ndistribusi phase:", dict(Counter(p.get("phase") for p in predictions)))
    print("distribusi likely_event:", dict(Counter(p.get("likely_event") for p in predictions)))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()