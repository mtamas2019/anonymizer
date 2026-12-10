"""Rendszám- és arcdetektorok (Ultralytics YOLO), opcionális tiling-gal és fej-tartalékkal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_PLATE_MODEL = MODELS_DIR / "plate_yolo11l.pt"
DEFAULT_FACE_MODEL = MODELS_DIR / "face_yolo11x.pt"
DEFAULT_PERSON_MODEL = "yolo11m.pt"  # COCO; az Ultralytics automatikusan letölti

DEFAULT_VEHICLE_MODEL = MODELS_DIR / "yolo11m.pt"  # COCO; az Ultralytics automatikusan letölti
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: autó, motor, busz, teherautó

PLATE, FACE, HEAD = "plate", "face", "head"


def plausible_plate(w: float, h: float, width: int, height: int) -> bool:
    """Rendszám-doboznak hihető méret és alak? Az óriás és az álló formájú találatok tévesek
    (épület, tábla, lámpa), nagy bizonyossággal is. A közel négyzetes dobozt megtartjuk,
    mert az erősen oldalról látszó valódi rendszám is ilyen.
    """
    return w >= 0.9 * h and w <= 0.2 * width and h <= 0.08 * height


def looks_like_lamp(crop: np.ndarray) -> bool:
    """Közel négyzetes, erősen telített piros doboz: világító hátsó lámpa, nem rendszám."""
    h, w = crop.shape[:2]
    if h == 0 or w == 0 or w >= 1.4 * h:
        return False
    hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    red = ((hue <= 10) | (hue >= 170)) & (sat > 120) & (val > 90)
    return float(red.mean()) > 0.15


def on_vehicle(box, vehicles, slack: float = 0.1) -> bool:
    """Igaz, ha a doboz közepe valamelyik (kissé megnövelt) jármű-dobozba esik."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(
        x1 - slack * (x2 - x1) <= cx <= x2 + slack * (x2 - x1)
        and y1 - slack * (y2 - y1) <= cy <= y2 + slack * (y2 - y1)
        for x1, y1, x2, y2 in vehicles
    )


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
        vehicle_check: bool = True,
        vehicle_model=DEFAULT_VEHICLE_MODEL,
        conf_vehicle: float = 0.15,  # alacsony: inkább maradjon téves doboz, mint takaratlan rendszám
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
        self.vehicles = (_Model(vehicle_model, "vehicle", conf_vehicle, imgsz, device, half,
                                classes=VEHICLE_CLASSES) if vehicle_check else None)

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
                        x1, y1, x2, y2 = (max(0, int(v)) for v in row[:4])
                        if looks_like_lamp(frames[fi][y1:y2, x1:x2]):
                            continue
                    if m.kind == HEAD:
                        row = self._head_from_person(row)
                    all_dets[fi].append(Detection(*map(float, row[:5]), m.kind))
        if self.vehicles:
            self._drop_off_vehicle(all_dets, crops, owners)
        return all_dets

    def _drop_off_vehicle(self, all_dets, crops, owners):
        """A nem járművön lévő rendszám-találatok eldobása (tábla, korlát, ablak...)."""
        wanted = {fi for fi, ds in enumerate(all_dets) if any(d.kind == PLATE for d in ds)}
        idx = [i for i, (fi, _, _) in enumerate(owners) if fi in wanted]
        if not idx:
            return
        boxes: dict[int, list] = {fi: [] for fi in wanted}
        for i, arr in zip(idx, self.vehicles.run([crops[i] for i in idx])):
            fi, ox, oy = owners[i]
            boxes[fi] += [(r[0] + ox, r[1] + oy, r[2] + ox, r[3] + oy) for r in arr]
        for fi in wanted:
            all_dets[fi] = [d for d in all_dets[fi] if d.kind != PLATE or on_vehicle(d.box, boxes[fi])]
