"""Kitakarási stílusok: fill (tömör kitöltés), blur, pixel."""

from __future__ import annotations

import cv2
import numpy as np

STYLES = ("fill", "blur", "pixel")
MIN_PAD_FRAC = 0.003


def expand_box(box, margin: float, width: int, height: int):
    """A dobozt a méretének `margin` arányában mindenfelé megnöveli, képre vágva.

    Minimális pixel-margó is van (a kép szélességének ~0,3%-a): a pár pixeles, távoli
    célok detektált doboza pontatlan, ott az arányos margó kevés lenne.
    """
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    min_pad = MIN_PAD_FRAC * width
    mx, my = max(w * margin, min_pad), max(h * margin, min_pad)
    x1 = int(max(0, np.floor(x1 - mx)))
    y1 = int(max(0, np.floor(y1 - my)))
    x2 = int(min(width, np.ceil(x2 + mx)))
    y2 = int(min(height, np.ceil(y2 + my)))
    return x1, y1, x2, y2


def _blur(roi: np.ndarray) -> np.ndarray:
    h, w = roi.shape[:2]
    k = max(3, (max(h, w) // 2) | 1)  # erős, páratlan kernel
    return cv2.GaussianBlur(roi, (k, k), 0)


def _pixelate(roi: np.ndarray) -> np.ndarray:
    h, w = roi.shape[:2]
    bw, bh = max(1, min(w, 6)), max(1, min(h, 4))  # nagyon kevés "pixel" marad
    small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_masks(frame: np.ndarray, boxes, style: str | dict[str, str] = "fill",
                margins: dict[str, float] | float = 0.2) -> np.ndarray:
    """A képkockán helyben kitakarja a megadott dobozokat. Visszaadja a képkockát.

    `boxes`: (x1, y1, x2, y2[, fajta]) elemek; `margins` és `style`: fajtánkénti (plate/face/head)
    dict vagy közös érték.
    """
    styles = style.values() if isinstance(style, dict) else [style]
    for s in styles:
        if s not in STYLES:
            raise ValueError(f"Ismeretlen stílus: {s}")
    height, width = frame.shape[:2]
    for box in boxes:
        kind = box[4] if len(box) > 4 else None
        margin = margins.get(kind, 0.2) if isinstance(margins, dict) else margins
        style_k = style.get(kind, "fill") if isinstance(style, dict) else style
        x1, y1, x2, y2 = expand_box(box, margin, width, height)
        if x2 <= x1 or y2 <= y1:
            continue
        if style_k == "fill":
            frame[y1:y2, x1:x2] = 0
        else:
            roi = frame[y1:y2, x1:x2]
            frame[y1:y2, x1:x2] = _blur(roi) if style_k == "blur" else _pixelate(roi)
    return frame
