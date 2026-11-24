"""VLM zero-shot: deskripsi terstruktur untuk satu frame.

Provider utama: OpenRouter free vision (`nvidia/nemotron-3.5-super-vl:free`).
Cadangan: Gemini Vision (bisa kena kuota harian). Prompt disimpan di file,
bukan hardcode.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import cv2
import requests
from dotenv import load_dotenv

from src.config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "describe.txt"
OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"
GEMINI_MODEL = "gemini-3.8-flash"
OLLAMA_MODEL = "moondream"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
# Moondream lebih stabil pada caption terbuka daripada JSON terstruktur.
LOCAL_PROMPT = "List the uniformed players visible on the court."


def _frame_to_b64(frame) -> str:
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("gagal encode frame")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _clean(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return text


def describe_frame(frame, provider: str = "openrouter", verbose: bool = False) -> dict:
    """Kirim satu frame ke VLM, kembalikan dict terstruktur + meta biaya/latency."""
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    b64 = _frame_to_b64(frame)
    started = time.perf_counter()

    if provider == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY belum diisi di .env")
        body = {
            "model": OPENROUTER_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 8000,
        }
        # Model reasoning kadang menghabiskan seluruh token sebelum menulis jawaban;
        # ulangi sampai ada konten (maks 3 kali).
        text = ""
        for attempt in range(6):
            try:
                response = requests.post(
                    OPENROUTER_URL,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=body,
                    timeout=180,
                )
                if response.status_code == 429:
                    wait = [30, 60, 120, 180, 240, 300][attempt]
                    time.sleep(wait)
                    continue
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                text = _clean(message.get("content") or "")
                if text:
                    break
            except (requests.RequestException, KeyError):
                if attempt == 5:
                    raise
                time.sleep(30 * (attempt + 1))
        usage = data.get("usage", {})
        meta = {
            "provider": "openrouter",
            "model": OPENROUTER_MODEL,
            "tokens": usage.get("total_tokens", 0),
            "cost_usd": usage.get("cost", 0),
            "latency_s": round(time.perf_counter() - started, 3),
        }
    elif provider == "gemini":
        import google.generativeai as genai
        from PIL import Image

        genai.configure(api_key=os.getenv("GEMINI_API_KEY", ""))
        model = genai.GenerativeModel(GEMINI_MODEL)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        response = model.generate_content([prompt, image])
        text = _clean(response.text)
        meta = {
            "provider": "gemini",
            "model": GEMINI_MODEL,
            "tokens": None,
            "cost_usd": 0.0,
            "latency_s": round(time.perf_counter() - started, 3),
        }
    elif provider == "ollama":
        body = {
            "model": OLLAMA_MODEL,
            "prompt": LOCAL_PROMPT,
            "images": [b64],
            "stream": False,
        }
        response = requests.post(OLLAMA_URL, json=body, timeout=300)
        response.raise_for_status()
        data = response.json()
        text = _clean(data.get("response") or "")
        meta = {
            "provider": "ollama",
            "model": OLLAMA_MODEL,
            "tokens": (data.get("prompt_eval_count", 0) or 0) + (data.get("eval_count", 0) or 0),
            "cost_usd": 0.0,
            "latency_s": round(time.perf_counter() - started, 3),
        }
    else:
        raise ValueError(f"provider tidak dikenal: {provider}")

    if provider == "ollama":
        return _parse_local_caption(text, meta)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {"raw": text, "parse_error": True}
    parsed["_meta"] = meta
    return parsed


def _parse_local_caption(text: str, meta: dict) -> dict:
    """Ekstrak field terstruktur dari caption bebas moondream."""
    import re

    lower = text.lower()
    numbers = re.findall(r"\b(\d{1,2})\b", lower)
    players = int(numbers[0]) if numbers else None
    phase = next(
        (p for p in ("attack", "defense", "transition", "set_piece", "idle") if p in lower),
        None,
    )
    event = next(
        (e for e in ("pass", "shot", "dribble", "tackle") if e in lower),
        "none",
    )
    return {
        "scene": text[:120],
        "phase": phase,
        "players_visible": players,
        "ball_visible": "ball" in lower,
        "likely_event": event,
        "confidence": 0.5 if players is not None else 0.0,
        "parse_error": players is None,
        "raw": text,
        "_meta": meta,
    }