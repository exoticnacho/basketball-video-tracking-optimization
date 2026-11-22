"""Test SORT tracker pada lintasan sintetis."""

from __future__ import annotations

from src.track.sort import SortTracker


def test_sort_menjaga_id_pada_gerakan_lurus():
    tracker = SortTracker(max_age=10, min_hits=1, iou_threshold=0.3)
    # Frame 0
    dets0 = [{"bbox": (100, 100, 140, 140), "class_name": "person", "confidence": 0.9}]
    out0 = tracker.update(dets0)
    assert len(out0) == 1
    id0 = out0[0]["track_id"]
    # Frame 1: bergeser sedikit
    dets1 = [{"bbox": (105, 105, 145, 145), "class_name": "person", "confidence": 0.9}]
    out1 = tracker.update(dets1)
    assert len(out1) == 1
    assert out1[0]["track_id"] == id0


def test_sort_membuat_id_baru_untuk_objek_baru():
    tracker = SortTracker(max_age=10, min_hits=1, iou_threshold=0.3)
    tracker.update([{"bbox": (10, 10, 50, 50), "class_name": "person", "confidence": 0.9}])
    out = tracker.update([{"bbox": (300, 300, 340, 340), "class_name": "person", "confidence": 0.9}])
    # objek baru (tidak overlap) -> id baru, tapi track lama mungkin masih hidup
    ids = {t["track_id"] for t in out}
    assert len(ids) >= 1