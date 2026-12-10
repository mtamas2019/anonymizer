"""Rendszám- és arcdetektorok (Ultralytics YOLO), opcionális tiling-gal és fej-tartalékkal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_PLATE_MODEL = MODELS_DIR / "plate_yolo11l.pt"
DEFAULT_FACE_MODEL = MODELS_DIR / "face_yolo11x.pt"
DEFAULT_PERSON_MODEL = "yolo11m.pt"  # COCO; az Ultralytics automatikusan letölti

PLATE, FACE, HEAD = "plate", "face", "head"


def plausible_plate(w: float, h: float, width: int, height: int) -> bool:
    """Rendszám-doboznak hihető méret és alak? Az óriás és az álló formájú találatok tévesek
    (épület, tábla, lámpa), nagy bizonyossággal is. A közel négyzetes dobozt megtartjuk,
    mert az erősen oldalról látszó valódi rendszám is ilyen.
    """
    return w >= 0.9 * h and w <= 0.2 * width and h <= 0.08 * height


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    kind: str

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


def _tiles(width: int, height: int, n: int, overlap: float = 0.25):
    """n x n rács átfedéssel; (x0, y0, x1, y1) tile-ok listája."""
    tw = width / (n - (n - 1) * overlap)
    th = height / (n - (n - 1) * overlap)
    out = []
    for iy in range(n):
        for ix in range(n):
            x0 = int(round(ix * tw * (1 - overlap)))
            y0 = int(round(iy * th * (1 - overlap)))
            out.append((x0, y0, min(width, int(round(x0 + tw))), min(height, int(round(y0 + th)))))
    return out


def _precision(half: bool) -> dict:
    """FP16 kapcsoló: az újabb Ultralytics `quantize=16`-ot vár, a `half` elavult."""
    if not half:
        return {}
    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


class _Model:
    def __init__(self, path, kind: str, conf: float, imgsz: int, device, half: bool,
                 classes: list[int] | None = None):
        self.model = YOLO(str(path))
        self.kind = kind
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.half = half
        self.classes = classes

    def run(self, images: Sequence[np.ndarray]):
        """Képenként (N,5) tömb: x1,y1,x2,y2,conf (a képek saját koordinátáiban)."""
        images = list(images)
        # VRAM-védelem: tile-ozásnál/nagy felbontásnál sok kép gyűlne egy inferenciába
        chunk = max(1, int(6 * (1280 / self.imgsz) ** 2))
        results = []
        for i in range(0, len(images), chunk):
            results.extend(self.model.predict(
                images[i:i + chunk], imgsz=self.imgsz, conf=self.conf, iou=0.6, device=self.device,
                classes=self.classes, verbose=False, max_det=300, **_precision(self.half),
            ))
        out = []
        for r in results:
            b = r.boxes
            if b is None or len(b) == 0:
                out.append(np.zeros((0, 5), dtype=np.float32))
            else:
                out.append(torch.cat([b.xyxy, b.conf[:, None]], dim=1).cpu().numpy())
        return out


class Detectors:
    def __init__(
        self,
        plate_model=DEFAULT_PLATE_MODEL,
        face_model=DEFAULT_FACE_MODEL,
        conf_plate: float = 0.2,
        conf_face: float = 0.2,
        imgsz: int = 1280,
        device: str | int | None = None,
        half: bool = False,
        tile: int = 1,
        head_fallback: bool = False,
        person_model=DEFAULT_PERSON_MODEL,
        conf_person: float = 0.3,
    ):
        if device is None:
            device = 0 if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            half = False
        self.tile = max(1, int(tile))
        self.models: list[_Model] = [
            _Model(plate_model, PLATE, conf_plate, imgsz, device, half),
            _Model(face_model, FACE, conf_face, imgsz, device, half),
        ]
        if head_fallback:
            self.models.append(_Model(person_model, HEAD, conf_person, imgsz, device, half, classes=[0]))
        self._tile_cache: dict[tuple[int, int], list] = {}

    def _crops(self, frame: np.ndarray):
        """A teljes képkocka + (ha tile>1) a tile-ok; (kép, x-eltolás, y-eltolás)."""
        h, w = frame.shape[:2]
        crops = [(frame, 0, 0)]
        if self.tile > 1:
            key = (w, h)
            if key not in self._tile_cache:
                self._tile_cache[key] = _tiles(w, h, self.tile)
            for x0, y0, x1, y1 in self._tile_cache[key]:
                crops.append((frame[y0:y1, x0:x1], x0, y0))
        return crops

    @staticmethod
    def _head_from_person(p: np.ndarray) -> np.ndarray:
        """Személy-doboz -> várható fejrégió (a doboz felső ~22%-a, kissé szűkítve)."""
        x1, y1, x2, y2, c = p
        w, h = x2 - x1, y2 - y1
        hh = min(h * 0.22, w * 1.0)
        return np.array([x1 + 0.15 * w, y1, x2 - 0.15 * w, y1 + hh, c], dtype=np.float32)

    def detect(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Képkockánként a detektált rendszámok/arcok/fejek listája."""
        n = len(frames)
        all_dets: list[list[Detection]] = [[] for _ in range(n)]
        # minden modellre: összes crop egy listába, majd vissza-leképezés
        crops, owners = [], []
        for fi, f in enumerate(frames):
            for crop, ox, oy in self._crops(f):
                crops.append(crop)
                owners.append((fi, ox, oy))
        for m in self.models:
            per_crop = m.run(crops)
            merged: list[list[np.ndarray]] = [[] for _ in range(n)]
            for (fi, ox, oy), arr in zip(owners, per_crop):
                if len(arr):
                    arr = arr.copy()
                    arr[:, [0, 2]] += ox
                    arr[:, [1, 3]] += oy
                    merged[fi].append(arr)
            for fi in range(n):
                if not merged[fi]:
                    continue
                arr = np.concatenate(merged[fi], axis=0)
                if len(merged[fi]) > 1:  # tile-ok átfedése: duplikátumok összevonása
                    keep = nms(torch.from_numpy(arr[:, :4]), torch.from_numpy(arr[:, 4]), 0.5).numpy()
                    arr = arr[keep]
                for row in arr:
                    if m.kind == PLATE:
                        height, width = frames[fi].shape[:2]
                        if not plausible_plate(row[2] - row[0], row[3] - row[1], width, height):
                            continue
                    if m.kind == HEAD:
                        row = self._head_from_person(row)
                    all_dets[fi].append(Detection(*map(float, row[:5]), m.kind))
        return all_dets
