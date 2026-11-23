import json
from pathlib import Path

out = Path(__file__).resolve().parent.parent / "kaggle"
meta = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))

source = """# Fine-tune YOLOv8n pada SportsMOT c001
!pip -q install ultralytics

from ultralytics import YOLO
import os, shutil, glob, torch

inp = "/kaggle/input/datasets/zilong8/sportsmot-c001-yolo"
shutil.copytree(inp, "/kaggle/working/dataset", dirs_exist_ok=True)

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO("yolov8n.pt")
results = model.train(
    data="/kaggle/working/dataset/data.yaml",
    epochs=10,
    imgsz=640,
    batch=8,
    device=device,
    project="/kaggle/working/runs",
    name="finetune",
    exist_ok=True,
    verbose=False,
)
print("mAP50:", results.results_dict.get("metrics/mAP50(B)"))
best = glob.glob("/kaggle/working/runs/finetune/weights/best.pt")[0]
shutil.copy(best, "/kaggle/working/yolov8n_finetuned.pt")
print("saved", os.path.getsize("/kaggle/working/yolov8n_finetuned.pt"))
"""

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Fine-tune YOLOv8n on SportsMOT c001\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(True)},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
(out / "finetune.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("updated notebook; device auto, imgsz 640")
