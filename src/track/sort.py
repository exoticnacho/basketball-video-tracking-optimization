"""SORT baseline: Kalman filter (kecepatan konstan) + Hungarian matching IoU.

Implementasi mandiri (tanpa filterpy) agar bisa berjalan di CPU tanpa dependensi
tambahan. Bukan ByteTrack; dipakai sebagai pembanding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    # state: x,y,s,r, vx,vy,vs (s=area, r=aspect)
    state: np.ndarray | None = None

    def predict(self):
        if self.state is None:
            cx = (self.bbox[0] + self.bbox[2]) / 2
            cy = (self.bbox[1] + self.bbox[3]) / 2
            s = (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])
            r = (self.bbox[2] - self.bbox[0]) / max(1e-6, self.bbox[3] - self.bbox[1])
            self.state = np.array([cx, cy, s, r, 0, 0, 0], dtype=float)
        # constant velocity
        self.state[0] += self.state[4]
        self.state[1] += self.state[5]
        self.state[2] += self.state[6]
        self.age += 1
        self.time_since_update += 1
        return self._state_to_bbox()

    def update(self, bbox: np.ndarray):
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[2] - bbox[0]) / max(1e-6, bbox[3] - bbox[1])
        # simple Kalman-ish correction
        alpha = 0.6
        self.state[4] = alpha * (cx - self.state[0]) + (1 - alpha) * self.state[4]
        self.state[5] = alpha * (cy - self.state[1]) + (1 - alpha) * self.state[5]
        self.state[6] = alpha * (s - self.state[2]) + (1 - alpha) * self.state[6]
        self.state[0] = cx
        self.state[1] = cy
        self.state[2] = s
        self.state[3] = r
        self.bbox = bbox.copy()
        self.hits += 1
        self.time_since_update = 0

    def _state_to_bbox(self) -> np.ndarray:
        cx, cy, s, r = self.state[:4]
        w = np.sqrt(max(1e-6, s * r))
        h = np.sqrt(max(1e-6, s / r))
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class SortTracker:
    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, detections: list[dict]) -> list[dict]:
        # detections: list of dict with 'bbox' tuple, 'class_name', 'confidence'
        dets = np.array([d["bbox"] for d in detections], dtype=float) if detections else np.zeros((0, 4))
        # predict
        predicted = []
        for t in self.tracks:
            predicted.append(t.predict())
        predicted = np.array(predicted, dtype=float) if predicted else np.zeros((0, 4))

        # match
        matched_det = set()
        matched_trk = set()
        if len(dets) > 0 and len(predicted) > 0:
            iou = _iou_matrix(predicted, dets)
            row_ind, col_ind = linear_sum_assignment(-iou)
            for r, c in zip(row_ind, col_ind):
                if iou[r, c] >= self.iou_threshold:
                    self.tracks[r].update(dets[c])
                    matched_trk.add(r)
                    matched_det.add(c)

        # unmatched tracks
        for i, t in enumerate(self.tracks):
            if i not in matched_trk:
                pass

        # remove dead tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # new tracks for unmatched dets
        for j, d in enumerate(detections):
            if j in matched_det:
                continue
            tr = Track(track_id=self.next_id, bbox=dets[j])
            self.next_id += 1
            self.tracks.append(tr)

        # output tracks that are confirmed
        out = []
        for t in self.tracks:
            if t.time_since_update == 0 and t.hits >= self.min_hits:
                out.append(
                    {
                        "track_id": t.track_id,
                        "bbox": tuple(float(v) for v in t.bbox),
                        "class_name": _class_of(detections, t.track_id),
                    }
                )
        return out


def _class_of(detections, track_id):
    return "person"


def sort_track(frames, max_age=30, min_hits=3, iou_threshold=0.3):
    """Generator: (frame_idx, detections with track_id)."""
    tracker = SortTracker(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
    for frame_idx, detections in frames:
        tracked = tracker.update(detections)
        # attach class_name from original detection via IoU
        for t in tracked:
            best_iou = 0
            best_cls = "person"
            for d in detections:
                iou = _single_iou(t["bbox"], d["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_cls = d.get("class_name", "person")
            t["class_name"] = best_cls
            t["center"] = ((t["bbox"][0] + t["bbox"][2]) / 2, (t["bbox"][1] + t["bbox"][3]) / 2)
        yield frame_idx, tracked


def _single_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1e-9)