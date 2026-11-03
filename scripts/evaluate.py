#!/usr/bin/env python3
"""Recall-mérés: hány rendszám/arc maradt takaratlanul?

Két mód:

  recall      kézi (vagy más forrású) címkék összevetése az `--save-boxes` kimenettel
  pseudo-gt   címke-generálás egy videóhoz a legérzékenyebb (lassú) beállításokkal; ez
              KÖZELÍTÉS, nem valódi ground truth: a modellek közös hibáit nem fogja meg.
              Kézi ellenőrzéshez/gyors összehasonlításhoz való.

Címke-formátum (JSON):
  {"frames": {"12": [[x1, y1, x2, y2, "plate"], [x1, y1, x2, y2, "face", 0.87]], ...}}  (a 6. elem, a conf, opcionális)

Használat:
  python scripts/evaluate.py pseudo-gt samples/x.mp4 -o samples/x.gt.json
  python -m anonymizer samples/x.mp4 -o out/x.mp4 --save-boxes
  python scripts/evaluate.py recall samples/x.gt.json out/x.boxes.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def cmd_recall(args) -> int:
    gt = json.loads(Path(args.gt).read_text())["frames"]
    pred = json.loads(Path(args.boxes).read_text())
    w, h = pred["width"], pred["height"]
    pboxes = pred["boxes"]
    tot, hit = defaultdict(int), defaultdict(int)
    missed = defaultdict(list)
    for fi, items in gt.items():
        canvas = np.zeros((h, w), dtype=bool)
        for b in pboxes.get(fi, []):
            canvas[b[1]:b[3], b[0]:b[2]] = True
        for x1, y1, x2, y2, kind, *rest in items:
            if rest and rest[0] < args.gt_conf:  # pszeudo-címkénél: csak a biztos találatok számítanak
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cov = canvas[y1:y2, x1:x2].mean()
            tot[kind] += 1
            if cov >= args.min_cover:
                hit[kind] += 1
            else:
                missed[kind].append((int(fi), round(float(cov), 2), [x1, y1, x2, y2]))
    # kitakart terület aránya (a "túlzott takarás" költsége)
    areas = []
    for fi in range(pred["frames"]):
        c = np.zeros((h, w), dtype=bool)
        for b in pboxes.get(str(fi), []):
            c[b[1]:b[3], b[0]:b[2]] = True
        areas.append(c.mean())
    print(f"Képkockák: {pred['frames']}, címkézett képkockák: {len(gt)}, takarási küszöb: {args.min_cover:.0%}")
    ok = True
    for kind in sorted(tot):
        r = hit[kind] / tot[kind]
        print(f"  {kind:6s} recall: {r:6.1%}  ({hit[kind]}/{tot[kind]})")
        ok &= r >= args.target
        for fi, cov, box in sorted(missed[kind])[: args.show_missed]:
            print(f"      kimaradt: kocka {fi}, lefedettség {cov:.0%}, doboz {box}")
    print(f"  átlagos kitakart terület: {np.mean(areas):.2%} (max {np.max(areas):.2%})")
    if not tot:
        print("  nincs kiértékelhető címke", file=sys.stderr)
        return 2
    return 0 if ok else 1


def cmd_pseudo_gt(args) -> int:
    from anonymizer.detectors import Detectors
    from anonymizer.video_io import read_frames

    det = Detectors(conf_plate=args.conf, conf_face=args.conf, imgsz=args.imgsz, tile=args.tile,
                    head_fallback=False)
    frames_out, buf = {}, []  # buf: (képkocka-index, kép)

    def flush():
        nonlocal buf
        for (i, _), d in zip(buf, det.detect([f for _, f in buf])):
            if d:
                frames_out[str(i)] = [[*x.box, x.kind, round(x.conf, 3)] for x in d]
        buf = []

    for i, f in enumerate(read_frames(Path(args.video))):
        if i % args.every == 0:  # csak a címkézett képkockákon detektálunk
            buf.append((i, f))
            if len(buf) == 2:
                flush()
    if buf:
        flush()
    Path(args.output).write_text(json.dumps({"frames": frames_out}))
    n = sum(len(v) for v in frames_out.values())
    print(f"{len(frames_out)} képkocka, {n} pszeudo-címke -> {args.output}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recall", help="címkék vs. kitakart dobozok")
    r.add_argument("gt")
    r.add_argument("boxes", help="az anonymizer --save-boxes által írt .boxes.json")
    r.add_argument("--min-cover", type=float, default=0.9, help="a címke ekkora része legyen takarva (alap: 0.9)")
    r.add_argument("--target", type=float, default=0.99, help="elvárt recall (a kilépési kódhoz)")
    r.add_argument("--gt-conf", type=float, default=0.4,
                   help="a címkék (conf-ot tartalmazó pszeudo-GT) minimális biztonsága (alap: 0.4); az alacsony conf-ú találatok főleg téves pozitívok")
    r.add_argument("--show-missed", type=int, default=10)
    r.set_defaults(fn=cmd_recall)
    g = sub.add_parser("pseudo-gt", help="pszeudo-címkék generálása érzékeny beállításokkal")
    g.add_argument("video")
    g.add_argument("-o", "--output", required=True)
    g.add_argument("--conf", type=float, default=0.1)
    g.add_argument("--imgsz", type=int, default=1920)
    g.add_argument("--tile", type=int, default=3)
    g.add_argument("--every", type=int, default=5, help="minden N-edik képkockát címkéz (alap: 5)")
    g.set_defaults(fn=cmd_pseudo_gt)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
