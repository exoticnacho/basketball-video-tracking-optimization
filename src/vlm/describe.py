"""VLM zero-shot: minta deskripsi terstruktur untuk satu frame.

Prompt disimpan di src/vlm/prompts/, bukan hardcode, supaya mudah diubah
tanpa menyentuh kode.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
from PIL import Image

from src.config import gemini_api_key

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "describe.txt"
MODEL_NAME = "gemini-3.8-flash"


def describe_frame(frame, prompt_path: Path = PROMPT_PATH) -> dict:
    """Kirim satu frame ke Gemini, kembalikan dict terstruktur."""
    import google.generativeai as genai

    genai.configure(api_key=gemini_api_key())
    model = genai.GenerativeModel(MODEL_NAME)

    prompt = prompt_path.read_text(encoding="utf-8")
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    response = model.generate_content([prompt, image])
    text = (response.text or "").strip()
    # Bersihkan pagar markdown kalau ada.
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text, "parse_error": True}
