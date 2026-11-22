"""Bandingkan keluaran VLM dengan label manual (confusion, akurasi, biaya)."""

from __future__ import annotations

from collections import Counter


def compare(predictions: list[dict], labels: list[dict], field: str) -> dict:
    """Akurasi exact match untuk satu field."""
    if len(predictions) != len(labels):
        raise ValueError("jumlah prediksi dan label berbeda")
    correct = sum(
        1 for p, l in zip(predictions, labels)
        if p.get(field) == l.get(field)
    )
    return {
        "field": field,
        "n": len(labels),
        "accuracy": correct / len(labels) if labels else 0.0,
    }


def confusion_matrix(predictions, labels, field):
    matrix = Counter()
    for p, l in zip(predictions, labels):
        matrix[(p.get(field), l.get(field))] += 1
    return dict(matrix)
