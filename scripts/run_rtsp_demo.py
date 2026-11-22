"""Demo RTSP: baca stream dengan reconnect otomatis, ukur pemulihan.

Pemakaian (butuh server RTSP, mis. MediaMTX + ffmpeg push):
    python scripts/run_rtsp_demo.py --url rtsp://localhost:8554/live --duration 20

Tanpa server, script mencetak instruksi setup MediaMTX.
"""

from __future__ import annotations

import argparse
import time

from src.io.rtsp import read_stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="rtsp://localhost:8554/live")
    parser.add_argument("--duration", type=float, default=15.0)
    args = parser.parse_args()

    print(f"membaca {args.url} selama {args.duration}s...")
    try:
        last_stats = None
        for frame, stats in read_stream(args.url, duration_seconds=args.duration):
            last_stats = stats
        if last_stats is None:
            print("tidak ada frame yang terbaca")
            return
        print(
            f"frame dibaca: {last_stats.frames_read}\n"
            f"reconnect: {last_stats.reconnects}\n"
            f"downtime total: {last_stats.downtime_seconds:.2f}s\n"
            f"FPS efektif: {last_stats.frames_read / args.duration:.2f}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"gagal: {exc}")
        print(
            "\nSetup MediaMTX (gratis, tanpa NVR):\n"
            "1. Unduh mediamtx dari https://github.com/bluenviron/mediamtx/releases\n"
            "2. Jalankan mediamtx.exe\n"
            "3. Push video: ffmpeg -re -stream_loop -1 -i clip.mp4 -c copy -f rtsp rtsp://localhost:8554/live\n"
            "4. Jalankan script ini lagi"
        )


if __name__ == "__main__":
    main()