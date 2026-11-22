"""Uji RTSP end-to-end dengan MediaMTX lokal + simulasi putus stream.

Menjalankan:
    python scripts/test_rtsp.py --video reports/overlay_bytetrack.mp4

Keluaran: eval/rtsp_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path

from src.config import PROJECT_ROOT
from src.io.rtsp import read_stream

TOOLS = PROJECT_ROOT / "tools" / "mediamtx.exe"
FFMPEG = Path(
    "C:/Users/BRAVO/AppData/Local/Microsoft/WinGet/Packages/"
    "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.1-full_build/bin/ffmpeg.exe"
)
URL = "rtsp://127.0.0.1:8554/live"


def _wait_for_stream(url: str, timeout: float = 25.0) -> bool:
    import cv2

    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            ok, _ = cap.read()
            cap.release()
            if ok:
                return True
        time.sleep(1)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(PROJECT_ROOT / "reports" / "overlay_bytetrack.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    args = parser.parse_args()

    if not TOOLS.exists():
        raise SystemExit(f"MediaMTX tidak ada: {TOOLS}")
    if not FFMPEG.exists():
        raise SystemExit(f"ffmpeg tidak ada: {FFMPEG}")
    if not Path(args.video).exists():
        raise SystemExit(f"video tidak ada: {args.video}")

    server = subprocess.Popen([str(TOOLS)], cwd=str(TOOLS.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)

    push = subprocess.Popen(
        [str(FFMPEG), "-re", "-stream_loop", "-1", "-i", args.video,
         "-c", "copy", "-f", "rtsp", URL],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ready = _wait_for_stream(URL)
        print("stream ready:", ready)
        if not ready:
            raise RuntimeError("stream tidak bisa dibuka")

        # Fase 1: baca normal
        frames1 = 0
        for _, stats in read_stream(URL, duration_seconds=args.duration):
            frames1 = stats.frames_read
        print(f"fase normal: {frames1} frame")

        # Fase 2: putus stream, ukur waktu sampai mati lalu pulih
        t_cut = time.perf_counter()
        push.terminate()
        try:
            push.wait(timeout=10)
        except subprocess.TimeoutExpired:
            push.kill()
        time.sleep(3)
        # restart push
        push = subprocess.Popen(
            [str(FFMPEG), "-re", "-stream_loop", "-1", "-i", args.video,
             "-c", "copy", "-f", "rtsp", URL],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        recovered_at = None
        for frame, stats in read_stream(URL, duration_seconds=25.0):
            if stats.frames_read > 0:
                recovered_at = time.perf_counter()
                break
        recovery = (recovered_at - t_cut) if recovered_at else None
        print(f"waktu pulih: {recovery:.2f}s" if recovery else "tidak pulih")

        out = PROJECT_ROOT / "eval" / "rtsp_metrics.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["server", "url", "fase_normal_frame", "waktu_pulih_detik", "status"])
            w.writerow(["MediaMTX lokal", URL, frames1, round(recovery, 2) if recovery else "N/A",
                        "pulih" if recovery else "gagal"])
    finally:
        if push.poll() is None:
            push.terminate()
        server.terminate()


if __name__ == "__main__":
    main()