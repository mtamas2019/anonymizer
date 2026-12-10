"""Egy videó teljes feldolgozása: detektálás -> stabilizálás -> kitakarás -> kódolás."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from .detectors import FACE, HEAD, PLATE, Detectors
from .masking import apply_masks, expand_box
from .tracking import stabilize
from .video_io import VideoWriter, probe, read_frames


@dataclass
class Options:
    style_plate: str = "fill"    # rendszám: tömör kitöltés (visszafejthetetlen)
    style_face: str = "blur"     # arc és fej-tartalék: elmosás
    margin_plate: float = 0.2    # a doboz méretének hányadával nagyobb takarás (rendszám)
    margin_face: float = 0.45    # az arc-doboz szűk (profilból, haj/fül nélkül), ezért nagyobb margó
    margin_head: float = 0.1     # a fej-tartalék doboz eleve bő
    batch: int = 4
    gap_seconds: float = 0.3     # ennyi ideig áthidaljuk a detektor-kimaradást
    pad_after_seconds: float = 0.2   # track vége utáni tartás
    pad_before_seconds: float = 0.1  # track eleje előtti visszamenőleges takarás
    encoder: str = "auto"
    crf: int = 20
    keep_audio: bool = True
    keep_metadata: bool = False
    save_boxes: bool = False
    fps: float | None = None     # nyers .h264-nél a konténer nem ad valódi fps-t: kézi felülírás


def _detect_all(src: Path, detectors: Detectors, batch: int, total: int):
    all_dets, buf = [], []
    with tqdm(total=total or None, desc="  detektálás", unit="kocka", leave=False) as bar:
        for frame in read_frames(src):
            buf.append(frame)
            if len(buf) == batch:
                all_dets.extend(detectors.detect(buf))
                bar.update(len(buf))
                buf = []
        if buf:
            all_dets.extend(detectors.detect(buf))
            bar.update(len(buf))
    return all_dets


def process_video(src: Path, dst: Path, detectors: Detectors, opt: Options) -> dict:
    src, dst = Path(src), Path(dst)
    info = probe(src)
    fps = opt.fps or info.fps

    all_dets = _detect_all(src, detectors, opt.batch, info.frames)
    n = len(all_dets)
    if n == 0:
        raise RuntimeError(f"Nincs dekódolható képkocka: {src}")

    boxes = stabilize(
        all_dets,
        max_gap=max(1, round(opt.gap_seconds * fps)),
        pad_before=round(opt.pad_before_seconds * fps),
        pad_after=round(opt.pad_after_seconds * fps),
    )

    margins = {PLATE: opt.margin_plate, FACE: opt.margin_face, HEAD: opt.margin_head}
    styles = {PLATE: opt.style_plate, FACE: opt.style_face, HEAD: opt.style_face}
    written = 0
    with VideoWriter(src, dst, info.width, info.height, fps, opt.encoder, opt.crf, opt.keep_audio,
                     opt.keep_metadata) as w:
        for fi, frame in enumerate(tqdm(read_frames(src), total=n, desc="  kitakarás", unit="kocka", leave=False)):
            if fi >= n:
                break
            w.write(apply_masks(frame, boxes[fi], styles, margins))
            written += 1
    if written != n:
        raise RuntimeError(f"Eltérő képkockaszám a két menetben ({written} != {n}): {src}")

    stats = {
        "input": str(src), "output": str(dst), "frames": n, "fps": fps,
        "width": info.width, "height": info.height,
        "raw_detections": sum(len(d) for d in all_dets),
        "masked_boxes": sum(len(b) for b in boxes),
    }
    if opt.save_boxes:
        # a ténylegesen kitakart (margóval bővített) dobozok, kiértékeléshez
        out = {
            str(fi): [[*expand_box(b, margins[b[4]], info.width, info.height), b[4]] for b in bs]
            for fi, bs in enumerate(boxes) if bs
        }
        dst.with_suffix(".boxes.json").write_text(json.dumps(
            {"width": info.width, "height": info.height, "fps": fps, "frames": n, "boxes": out}))
    return stats
