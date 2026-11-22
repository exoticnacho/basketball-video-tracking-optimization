"""Konfigurasi P2: .env + jalur data + database SQLite + YAML configs."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "video_analytics.db"
DB_URL = f"sqlite:///{DB_PATH.as_posix()}"

CONFIG_DIR = PROJECT_ROOT / "configs"


def gemini_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY belum diisi di .env")
    return key


def load_config(name: str) -> dict:
    path = CONFIG_DIR / name
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def detect_config() -> dict:
    return load_config("detect.yaml")


def track_config() -> dict:
    return load_config("track.yaml")


def optimize_config() -> dict:
    return load_config("optimize.yaml")