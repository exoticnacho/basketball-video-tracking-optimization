"""Dashboard P2: overlay tracking, heatmap posisi, timeline event."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_URL
from src.db.repository import Repository
from src.viz.overlay import draw_tracks

st.set_page_config(page_title="P2 Video Analytics", layout="wide")
st.title("P2 — Video → Tracking → Event")

repo = Repository()
sessions = repo.list_sessions()
if not sessions:
    st.warning("Belum ada sesi. Jalankan scripts/run_pipeline.py dulu.")
    st.stop()

session_labels = [f"{s['id']}: {s['name']} ({s['frame_count']} frame)" for s in sessions]
selected = st.sidebar.selectbox("Sesi", session_labels)
session_id = int(selected.split(":")[0])
summary = repo.session_summary(session_id)
st.sidebar.json(summary)

tracks = repo.tracks_for_session(session_id)
events = repo.events_for_session(session_id)

# Rekonstruksi frame overlay dari tracks
frames_dir = None
video_path = summary["video_path"]
st.write(f"Video/sumber: `{video_path}`")

# Heatmap
st.subheader("Heatmap posisi (track center)")
if tracks:
    xs = [(t["bbox"][0] + t["bbox"][2]) / 2 for t in tracks]
    ys = [(t["bbox"][1] + t["bbox"][3]) / 2 for t in tracks]
    heatmap, xedges, yedges = np.histogram2d(xs, ys, bins=40)
    st.image(
        (heatmap.T / max(heatmap.max(), 1) * 255).astype("uint8"),
        caption="Kerapatan posisi (semakin terang = semakin sering)",
        use_container_width=True,
    )

# Timeline event
st.subheader("Timeline event")
if events:
    import pandas as pd

    df = pd.DataFrame(events)
    st.dataframe(df[["event_type", "frame_start", "frame_end", "track_ids"]], use_container_width=True)
else:
    st.info("Belum ada event.")

# Ringkasan event per tipe
if events:
    from collections import Counter

    counts = Counter(e["event_type"] for e in events)
    st.bar_chart(counts)