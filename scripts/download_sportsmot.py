"""Unduh satu sequence SportsMOT (frame + GT) dari Kaggle, hemat bandwidth.

Kaggle tidak mendukung unduh folder, jadi script ini mengunduh frame satu per
satu dengan thread pool dan resume. Dataset asal: `ayushspai/sportsmot`
(36 GB), tetapi kita hanya mengambil 1 sequence (~150 MB).

Contoh:
    python scripts/download_sportsmot.py --sequence v_-6Os86HzwCs_c001 --frames 300
    python scripts/download_sportsmot.py --sequence v_-6Os86HzwCs_c001 --split train
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = "ayushspai/sportsmot"
PREFIX = "sportsmot_publish/dataset"


def api() -> KaggleApi:
    client = KaggleApi()
    client.authenticate()
    return client


def download_one(client: KaggleApi, remote: str, target_dir: Path, retries: int = 3) -> str:
    name = Path(remote).name
    target = target_dir / name
    if target.exists() and target.stat().st_size > 0:
        return "skip"
    for attempt in range(retries):
        try:
            client.dataset_download_file(DATASET, remote, path=str(target_dir), force=True)
            # Kaggle menyimpan file mengikuti struktur folder remote.
            nested = target_dir / remote
            if nested.exists():
                nested.replace(target)
            elif not target.exists():
                matches = list(target_dir.rglob(name))
                if matches:
                    matches[0].replace(target)
            if target.exists():
                return "ok"
            return "fail: file tidak ditemukan setelah unduh"
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                return f"fail: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return "fail"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="v_-6Os86HzwCs_c001")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--frames", type=int, default=None, help="batasi jumlah frame")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    client = api()
    remote_dir = f"{PREFIX}/{args.split}/{args.sequence}"
    out_dir = PROJECT_ROOT / "data" / "sportsmot" / args.split / args.sequence
    img_dir = out_dir / "img1"
    gt_dir = out_dir / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    # seqinfo.ini menentukan jumlah frame dan nama file.
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for extra in (f"{remote_dir}/seqinfo.ini", f"{remote_dir}/gt/gt.txt"):
        result = download_one(client, extra, meta_dir)
        print(f"{extra}: {result}")

    seqinfo = meta_dir / "seqinfo.ini"
    if not seqinfo.exists():
        sys.exit("seqinfo.ini gagal diunduh; periksa nama sequence/split")

    values = {}
    for line in seqinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    length = int(values.get("seqLength", "0"))
    if args.frames:
        length = min(length, args.frames)
    print(f"sequence {args.sequence}: {length} frame, {values.get('imWidth')}x{values.get('imHeight')}")

    started = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                download_one,
                client,
                f"{remote_dir}/img1/{index:06d}.jpg",
                img_dir,
            ): index
            for index in range(1, length + 1)
        }
        for future in as_completed(futures):
            done += 1
            status = future.result()
            if status.startswith("fail"):
                print(f"  frame {futures[future]}: {status}")
            if done % 50 == 0 or done == len(futures):
                elapsed = time.perf_counter() - started
                print(f"  {done}/{len(futures)} ({elapsed:.0f}s)")

    # Salin GT ke lokasi yang diharapkan evaluator.
    source_gt = meta_dir / "gt.txt"
    if source_gt.exists():
        (gt_dir / "gt.txt").write_text(source_gt.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "seqinfo.ini").write_text(seqinfo.read_text(encoding="utf-8"), encoding="utf-8")

    frames = list(img_dir.glob("*.jpg"))
    print(f"selesai: {len(frames)} frame di {img_dir}")
    print(f"gt: {gt_dir / 'gt.txt'}")


if __name__ == "__main__":
    main()
