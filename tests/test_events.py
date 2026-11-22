"""Test ekstraksi event: occupancy dan durasi idle pada lintasan sintetis."""

from __future__ import annotations

from src.events.extract import extract_events, group_tracks, idle_events


def _frames():
    # Satu track bergerak sedikit, satu track diam di zona.
    frames = []
    for i in range(40):
        frames.append(
            (
                i,
                [
                    {"track_id": 1, "center": (100 + i, 200), "bbox": (90, 190, 110, 210)},
                    {"track_id": 2, "center": (500, 500), "bbox": (490, 490, 510, 511)},
                ],
            )
        )
    return frames


def test_group_tracks_menghitung_semua_frame():
    grouped = group_tracks(_frames())
    assert len(grouped[1]) == 40
    assert len(grouped[2]) == 40


def test_idle_mendeteksi_track_diam():
    events = idle_events(_frames(), threshold_px=8, min_frames=25)
    idle_ids = {e["track_ids"][0] for e in events}
    assert 2 in idle_ids


def test_extract_events_menghasilkan_event():
    events = extract_events(_frames(), width=1280, height=720)
    assert len(events) >= 1
    assert all("frame_start" in e and "frame_end" in e for e in events)
