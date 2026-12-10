"""Parancssori felület: `python -m anonymizer INPUT -o OUTPUT [opciók]`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .masking import STYLES
from .video_io import VIDEO_EXTS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="anonymizer",
        description="Rendszámok és arcok kitakarása közúti videókon (YOLO alapú detektálás).",
    )
    p.add_argument("input", type=Path, help="videófájl vagy videókat tartalmazó mappa")
    p.add_argument("-o", "--output", type=Path, required=True,
                   help="kimeneti fájl (egy bemenetnél) vagy mappa (mappa bemenetnél)")
    p.add_argument("--recursive", action="store_true", help="mappa bemenetnél almappák bejárása is")
    p.add_argument("--style", choices=STYLES, default=None,
                   help="kitakarás módja mindenre (felülírja a --style-plate és --style-face értékét)")
    p.add_argument("--style-plate", choices=STYLES, default="fill",
                   help="rendszám kitakarása (alap: fill = tömör fekete, visszafejthetetlen)")
    p.add_argument("--style-face", choices=STYLES, default="blur",
                   help="arc/fej kitakarása (alap: blur)")
    p.add_argument("--margin-plate", type=float, default=0.2, help="rendszám-doboz bővítése a méret arányában (alap: 0.2)")
    p.add_argument("--margin-face", type=float, default=0.45, help="arc-doboz bővítése a méret arányában (alap: 0.45)")
    p.add_argument("--conf-plate", type=float, default=0.4,
                   help="rendszám-küszöb (alap: 0.4; alacsonyabb = több rendszám, de több téves találat)")
    p.add_argument("--conf-face", type=float, default=0.3,
                   help="arc-küszöb (alap: 0.3; alacsonyabb = több arc, de több zaj: plakátok, foltok)")
    p.add_argument("--imgsz", type=int, default=1280, help="inferencia-felbontás (alap: 1280)")
    p.add_argument("--tile", type=int, default=1,
                   help="N>1: a képkockát NxN átfedő csempére bontva is detektál (kis/távoli célokra, lassabb)")
    p.add_argument("--head-fallback", action="store_true",
                   help="személydetektálásból becsült fejrégió is takarásra kerül (hátulról/takarva látszó fejek)")
    p.add_argument("--device", default=None, help="pl. 0, 0,1 vagy cpu (alap: első GPU, ha van)")
    p.add_argument("--half", action=argparse.BooleanOptionalAction, default=True,
                   help="FP16 inferencia (alap: be; Pascal GPU-n, pl. GTX 10xx, a --no-half gyorsabb lehet)")
    p.add_argument("--batch", type=int, default=4, help="képkockák száma egy inferenciában (alap: 4)")
    p.add_argument("--plate-model", type=Path, default=None, help="egyedi rendszám-modell (.pt)")
    p.add_argument("--face-model", type=Path, default=None, help="egyedi arc-modell (.pt)")
    p.add_argument("--vehicle-model", type=Path, default=None, help="egyedi jármű-modell (COCO osztályok, .pt)")
    p.add_argument("--vehicle-check", action=argparse.BooleanOptionalAction, default=True,
                   help="rendszám takarása csak járművön (alap: be); kevesebb téves doboz")
    p.add_argument("--gap-seconds", type=float, default=0.3, help="kimaradás-áthidalás másodpercben (alap: 0.3)")
    p.add_argument("--pad-after-seconds", type=float, default=0.2)
    p.add_argument("--pad-before-seconds", type=float, default=0.1)
    p.add_argument("--encoder", default="auto", help="ffmpeg videókódoló (alap: auto = h264_nvenc, ha elérhető, különben libx264)")
    p.add_argument("--crf", type=int, default=20, help="minőség (kisebb = jobb, alap: 20)")
    p.add_argument("--fps", type=float, default=None,
                   help="kimeneti fps felülírása (nyers .h264-nél kötelező pontosítani, a ffmpeg 25-öt feltételez)")
    p.add_argument("--no-audio", action="store_true", help="a hangsáv elhagyása")
    p.add_argument("--keep-metadata", action="store_true",
                   help="a bemenet konténer-metaadatainak (dátum, GPS helyadat) átvétele a kimenetbe")
    p.add_argument("--save-boxes", action="store_true", help="a kitakart dobozok mentése <kimenet>.boxes.json fájlba")
    p.add_argument("--overwrite", action="store_true", help="meglévő kimenet felülírása (alap: kihagyás)")
    return p


def _collect(inp: Path, out: Path, recursive: bool):
    if inp.is_file():
        dst = out / (inp.stem + "_anon.mp4") if out.is_dir() or out.suffix == "" else out
        return [(inp, dst)]
    if not inp.is_dir():
        raise SystemExit(f"A bemenet nem létezik: {inp}")
    it = inp.rglob("*") if recursive else inp.iterdir()
    jobs = []
    for f in sorted(it):
        if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
            rel = f.relative_to(inp).with_suffix(".mp4")
            jobs.append((f, out / rel))
    return jobs


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    jobs = _collect(args.input, args.output, args.recursive)
    if not jobs:
        print("Nem található feldolgozandó videó.", file=sys.stderr)
        return 1

    # a nehéz importok (torch, ultralytics) csak itt, hogy a --help gyors maradjon
    from .detectors import DEFAULT_FACE_MODEL, DEFAULT_PLATE_MODEL, DEFAULT_VEHICLE_MODEL, Detectors
    from .pipeline import Options, process_video

    plate_model = args.plate_model or DEFAULT_PLATE_MODEL
    face_model = args.face_model or DEFAULT_FACE_MODEL
    for m in (plate_model, face_model):
        if not Path(m).exists():
            raise SystemExit(f"Hiányzó modellfájl: {m} (lásd README: modellek letöltése)")

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)
    detectors = Detectors(
        plate_model=plate_model, face_model=face_model,
        conf_plate=args.conf_plate,
        conf_face=args.conf_face,
        imgsz=args.imgsz, device=device, half=args.half, tile=args.tile,
        head_fallback=args.head_fallback, vehicle_check=args.vehicle_check,
        vehicle_model=args.vehicle_model or DEFAULT_VEHICLE_MODEL,
    )
    opt = Options(
        style_plate=args.style or args.style_plate, style_face=args.style or args.style_face,
        margin_plate=args.margin_plate, margin_face=args.margin_face, batch=args.batch,
        gap_seconds=args.gap_seconds, pad_after_seconds=args.pad_after_seconds,
        pad_before_seconds=args.pad_before_seconds, encoder=args.encoder, crf=args.crf,
        keep_audio=not args.no_audio, save_boxes=args.save_boxes, fps=args.fps,
        keep_metadata=args.keep_metadata,
    )

    failures = 0
    for i, (src, dst) in enumerate(jobs, 1):
        if dst.exists() and not args.overwrite:
            print(f"[{i}/{len(jobs)}] kihagyva (már létezik): {dst}")
            continue
        print(f"[{i}/{len(jobs)}] {src} -> {dst}")
        t0 = time.time()
        try:
            st = process_video(src, dst, detectors, opt)
        except Exception as e:  # egy hibás videó ne állítsa le az egész köteget
            failures += 1
            print(f"  HIBA: {e}", file=sys.stderr)
            continue
        dt = time.time() - t0
        print(f"  kész: {st['frames']} kocka, {st['masked_boxes']} kitakart doboz, "
              f"{dt:.1f} s ({st['frames'] / max(dt, 1e-6):.1f} kocka/s)")
    return 1 if failures else 0
