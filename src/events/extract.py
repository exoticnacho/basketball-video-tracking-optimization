"""Ekstraksi event dari lintasan: occupancy zona, idle, possession.

Setiap event menyimpan frame_start, frame_end, dan track_ids sehingga bisa
di-query. Satuan jarak adalah piksel (lihat batasan di README).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


def group_tracks(frames) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    grouped: dict[int, list] = defaultdict(list)
    for frame_idx, detections in frames:
        for det in detections:
            grouped[det["track_id"]].append((frame_idx, det["center"]))
    return grouped


def occupancy_events_with_size(frames, width, height, grid=(3, 3), min_frames=15):
    grouped = group_tracks(frames)
    events = []
    for track_id, points in grouped.items():
        counts = defaultdict(list)
        for frame_idx, (x, y) in points:
            zx = min(grid[0] - 1, max(0, int(x / width * grid[0])))
            zy = min(grid[1] - 1, max(0, int(y / height * grid[1])))
            counts[(zx, zy)].append(frame_idx)
        for (zx, zy), frame_list in counts.items():
            if len(frame_list) >= min_frames:
                events.append(
                    {
                        "event_type": "zone_occupancy",
                        "frame_start": frame_list[0],
                        "frame_end": frame_list[-1],
                        "track_ids": [track_id],
                        "payload": {
                            "zone": [zx, zy],
                            "frames": len(frame_list),
                            "seconds": None,
                        },
                    }
                )
    return events


def idle_events(frames, threshold_px=8, min_frames=25):
    grouped = group_tracks(frames)
    events = []
    for track_id, points in grouped.items():
        if len(points) < min_frames:
            continue
        run_start = points[0][0]
        last_center = points[0][1]
        run_length = 1
        for frame_idx, center in points[1:]:
            dx = center[0] - last_center[0]
            dy = center[1] - last_center[1]
            if (dx * dx + dy * dy) ** 0.5 <= threshold_px:
                run_length += 1
            else:
                if run_length >= min_frames:
                    events.append(
                        {
                            "event_type": "idle",
                            "frame_start": run_start,
                            "frame_end": frame_idx - 1,
                            "track_ids": [track_id],
                            "payload": {"frames": run_length, "threshold_px": threshold_px},
                        }
                    )
                run_start = frame_idx
                run_length = 1
            last_center = center
        if run_length >= min_frames:
            events.append(
                {
                    "event_type": "idle",
                    "frame_start": run_start,
                    "frame_end": points[-1][0],
                    "track_ids": [track_id],
                    "payload": {"frames": run_length, "threshold_px": threshold_px},
                }
            )
    return events


def distance_events(frames, min_distance_px=50):
    """Event 'movement' per track dengan total jarak tempuh (piksel)."""
    grouped = group_tracks(frames)
    events = []
    for track_id, points in grouped.items():
        if len(points) < 2:
            continue
        total = 0.0
        for (_, (x1, y1)), (_, (x2, y2)) in zip(points, points[1:]):
            total += ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if total >= min_distance_px:
            events.append(
                {
                    "event_type": "movement",
                    "frame_start": points[0][0],
                    "frame_end": points[-1][0],
                    "track_ids": [track_id],
                    "payload": {"distance_px": round(total, 1), "frames": len(points)},
                }
            )
    return events


def possession_events(frames, max_distance_px=80, min_ball_track_frames=3):
    """Estimasi possession: track terdekat ke bola pada setiap frame.

    Asumsi: bola terdeteksi; possession = track terdekat dalam radius.
    Deteksi bola dari track pendek (kemungkinan false positive) dibuang.
    """
    ball_counts: dict[int, int] = defaultdict(int)
    for _, detections in frames:
        for det in detections:
            if det.get("class_name") == "ball":
                ball_counts[det["track_id"]] += 1
    valid_balls = {tid for tid, n in ball_counts.items() if n >= min_ball_track_frames}

    events = []
    current_holder = None
    start_frame = None
    for frame_idx, detections in frames:
        ball = next(
            (d for d in detections
             if d.get("class_name") == "ball" and d.get("track_id") in valid_balls),
            None,
        )
        if ball is None:
            if current_holder is not None:
                events.append(
                    {
                        "event_type": "possession",
                        "frame_start": start_frame,
                        "frame_end": frame_idx - 1,
                        "track_ids": [current_holder],
                        "payload": {"lost_ball": True},
                    }
                )
                current_holder = None
            continue
        bx, by = ball["center"]
        candidates = [
            (d, ((d["center"][0] - bx) ** 2 + (d["center"][1] - by) ** 2) ** 0.5)
            for d in detections
            if d.get("class_name") != "ball"
        ]
        if not candidates:
            continue
        nearest, dist = min(candidates, key=lambda item: item[1])
        if dist > max_distance_px:
            if current_holder is not None:
                events.append(
                    {
                        "event_type": "possession",
                        "frame_start": start_frame,
                        "frame_end": frame_idx - 1,
                        "track_ids": [current_holder],
                        "payload": {"lost_ball": False},
                    }
                )
                current_holder = None
            continue
        holder = nearest["track_id"]
        if holder != current_holder:
            if current_holder is not None:
                events.append(
                    {
                        "event_type": "possession",
                        "frame_start": start_frame,
                        "frame_end": frame_idx - 1,
                        "track_ids": [current_holder],
                        "payload": {},
                    }
                )
            current_holder = holder
            start_frame = frame_idx
    if current_holder is not None and start_frame is not None:
        events.append(
            {
                "event_type": "possession",
                "frame_start": start_frame,
                "frame_end": None,
                "track_ids": [current_holder],
                "payload": {},
            }
        )
    return events


def extract_events(frames, width, height, fps=25.0, idle_threshold_px=8, min_idle_frames=25, min_ball_track_frames=3):
    # Materialize generator once.
    collected = list(frames)
    for event in collected:
        pass
    events = []
    events.extend(occupancy_events_with_size(collected, width, height))
    events.extend(idle_events(collected, threshold_px=idle_threshold_px, min_frames=min_idle_frames))
    events.extend(distance_events(collected))
    events.extend(possession_events(collected, min_ball_track_frames=min_ball_track_frames))
    # isi durasi detik untuk occupancy
    for event in events:
        if event["event_type"] == "zone_occupancy" and event["payload"].get("seconds") is None:
            frames_n = event["payload"].get("frames", 0)
            event["payload"]["seconds"] = round(frames_n / fps, 2)
        if event["frame_end"] is None:
            event["frame_end"] = event["frame_start"]
    return events