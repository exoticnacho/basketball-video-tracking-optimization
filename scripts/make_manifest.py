"""Manifest data: hash SHA256 file yang dipakai supaya eksperimen bisa diulang."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from src.config import PROJECT_ROOT

SEQ_DIR = PROJECT_ROOT / "data" / "sportsmot" / "train" / "v_-6Os86HzwCs_c001"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = PROJECT_ROOT / "reports" / "data_manifest.csv"
    files = [SEQ_DIR / "gt" / "gt.txt", SEQ_DIR / "seqinfo.ini"]
    files.extend(sorted((SEQ_DIR / "img1").glob("*.jpg")))
    rows = []
    for p in files:
        if p.exists():
            rows.append({
                "file": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            })
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    print(f"manifest: {len(rows)} file -> {out}")


if __name__ == "__main__":
    main()