"""Pipeline end-to-end: video -> deteksi -> tracking -> event -> DB.

Pemakaian:
    python scripts/run_pipeline.py --video path/to/clip.mp4 --name demo
    python scripts/run_pipeline.py --frames-dir data/sportsmot/.../img1 --fps 25 --name demo
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.config import track_config, detect_config
from src.db.repository import Repository
from src.events.extract import extract_events
from src.io.video import frames_to_video, probe, read_frame_dir, read_frames
from src.track.bytetrack import track_frames
from src.track.sort import sort_track
from src.viz.overlay import draw_tracks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None)
    parser.add_argument("--frames-dir", default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--name", default="session")
    parser.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "sort"])
    parser.add_argument("--overlay", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.video is None and args.frames_dir is None:
        raise SystemExit("berikan --video atau --frames-dir")

    cfg_track = track_config()
    cfg_detect = detect_config()

    # 1. Kumpulkan frame + metadata
    if args.video is not None:
        meta = probe(args.video)
        fps = meta["fps"]
        width, height = meta["width"], meta["height"]
        frames = [f for _, f in read_frames(args.video)]
    else:
        files = sorted(Path(args.frames_dir).glob("*.jpg"))
        fps = args.fps or 25.0
        frames = [cv2.imread(str(p)) for p in files]
        frames = [f for f in frames if f is not None]
        height, width = frames[0].shape[:2]

    if args.limit:
        frames = frames[: args.limit]
    frame_count = len(frames)
    print(f"frame: {frame_count}, {width}x{height} @ {fps:.2f}")

    indexed = list(enumerate(frames))

    # 2. Tracking
    conf = cfg_detect.get("conf_threshold", 0.25)
    if args.tracker == "bytetrack":
        tracked = list(track_frames(indexed, conf=conf))
    else:
        from src.detect.yolo import detect_frame

        det_frames = [(i, detect_frame(f, conf=conf)) for i, f in indexed]
        tracked = list(sort_track(det_frames))

    tracked_rows = []
    for frame_idx, detections in tracked:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            tracked_rows.append(
                {
                    "track_id": det["track_id"],
                    "frame_idx": frame_idx,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                    "confidence": float(det.get("confidence", 1.0)),
                    "class_name": det.get("class_name", "person"),
                }
            )

    # 3. Simpan ke DB
    repo = Repository()
    session_id = repo.create_session(
        name=args.name,
        video_path=args.video or args.frames_dir,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
    )
    repo.add_tracks(session_id, tracked_rows)
    print(f"session {session_id}: tracks {len(tracked_rows)}")

    # 4. Event extraction
    events = extract_events(
        tracked,
        width=width,
        height=height,
        fps=fps,
        idle_threshold_px=8,
        min_idle_frames=25,
    )
    for e in events:
        if e.get("frame_end") is None:
            e["frame_end"] = e["frame_start"]
    repo.add_events(session_id, events)
    print(f"events: {len(events)} ({dict(Counter(e['event_type'] for e in events))})")

    # 5. Overlay (opsional)
    if args.overlay:
        overlay_frames = []
        for idx, frame in enumerate(frames):
            dets = tracked[idx][1] if idx < len(tracked) else []
            overlay_frames.append(draw_tracks(frame, dets))
        frames_to_video(overlay_frames, args.overlay, fps=fps)
        print(f"overlay: {args.overlay}")

    print("ringkasan:", repo.session_summary(session_id))


if __name__ == "__main__":
    main()