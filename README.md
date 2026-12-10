# Road video anonymizer (license plates + faces)

A Python CLI that masks **license plates** and **faces** in road videos using YOLO-based detection.
Offline batch processing on the GPU, tuned for high recall.

## How it works

1. **Detection** (pass 1): a license plate detector and a face detector (Ultralytics YOLO) on every frame.
   Optionally tiling (`--tile N`) for small/distant targets, and a head fallback (`--head-fallback`).
   Plate boxes that are huge or upright (buildings, signs, lamps) are discarded as false positives.
   So are squarish, saturated red boxes (lit tail lamps).
   Plates are masked only on a detected vehicle (car, motorcycle, bus, truck); `--no-vehicle-check` turns this off
   (a plate on a vehicle the detector misses, or on a trailer, may otherwise stay visible).
2. **Stabilization**: an IoU-based tracker fills detector dropouts by interpolation and adds persistence at the
   start and end of each track (no flickering, no unmasked frames).
3. **Masking** (pass 2): by default plates get a solid black fill (irreversible, `--style-plate`) and faces/heads
   are blurred (`--style-face blur`); `--style fill|blur|pixel` overrides both.
4. **Encoding**: ffmpeg (NVENC if available, otherwise libx264), keeping the **original audio track**.
   Metadata (e.g. GPS, device info) is **not** copied by default; `--keep-metadata` copies it
   (a GPS track stored in a separate data stream is not copied even then).

## Models used

| Purpose | File in `models/` | Model | Source (Hugging Face) | License |
|---|---|---|---|---|
| License plates | `plate_yolo11l.pt` | YOLOv11 large | `morsetechlab/yolov11-license-plate-detection` | AGPL-3.0 |
| Faces | `face_yolo11x.pt` | YOLOv11 extra-large | `AdamCodd/YOLOv11x-face-detection` | Apache-2.0 |
| Vehicle check (on by default) | `yolo11m.pt` | YOLOv11 medium (COCO: car, motorcycle, bus, truck) | Ultralytics, downloaded automatically | AGPL-3.0 |
| Head fallback (`--head-fallback` only) | `yolo11m.pt` | YOLOv11 medium (COCO, person class) | Ultralytics, downloaded automatically | AGPL-3.0 |

The first three are used by default; you can replace them with `--plate-model` / `--face-model` / `--vehicle-model`.

## Installation

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # RTX 50xx; for older (GTX 10xx) cards: cu126
pip install -r requirements.txt
```

`ffmpeg` and `ffprobe` are required.

### Downloading the models

The models are not part of the repository (`models/*.pt` is ignored):

```bash
python - <<'EOF'
from huggingface_hub import hf_hub_download
import shutil, pathlib
pathlib.Path("models").mkdir(exist_ok=True)
for repo, fn, out in [
    ("morsetechlab/yolov11-license-plate-detection", "license-plate-finetune-v1l.pt", "plate_yolo11l.pt"),  # AGPL-3.0
    ("AdamCodd/YOLOv11x-face-detection", "model.pt", "face_yolo11x.pt"),                                   # Apache-2.0
]:
    shutil.copy(hf_hub_download(repo, fn), f"models/{out}")
EOF
```

Custom models: `--plate-model` / `--face-model`. `--head-fallback` uses the COCO `yolo11m.pt` model
(Ultralytics downloads it automatically).

## Usage

```bash
# a single video
python -m anonymizer input.mp4 -o out/input_anon.mp4

# a folder (including subfolders); the output mirrors the same structure
python -m anonymizer videos/ -o out/ --recursive

# even higher recall: tiling + head fallback + lower threshold
python -m anonymizer input.mp4 -o out/x.mp4 --tile 2 --head-fallback --conf-plate 0.15
```

Main options: `--style-plate` / `--style-face` (`fill|blur|pixel`, default: fill / blur), `--style` (both),
`--conf-plate` (default: 0.4), `--conf-face` (default: 0.3), `--imgsz` (default: 1280),
`--tile`, `--head-fallback`, `--margin-plate`, `--margin-face`, `--device`, `--batch`, `--gap-seconds`,
`--encoder`, `--crf`, `--no-audio`, `--keep-metadata`, `--save-boxes`, `--overwrite`.
Full list: `python -m anonymizer --help` (the help texts are in Hungarian).

Note: FP16 is used by default on the GPU (about 1.7x faster than FP32 on an RTX 5060 Ti). On Pascal-generation
cards (e.g. GTX 10xx) FP16 may be slower; use `--no-half` there.

## Measuring recall

```bash
python -m anonymizer sample.mp4 -o out/sample.mp4 --save-boxes
python scripts/evaluate.py recall sample.gt.json out/sample.boxes.json
```

Label format: `{"frames": {"12": [[x1, y1, x2, y2, "plate"], [x1, y1, x2, y2, "face"]]}}`.
Without manual labels, `python scripts/evaluate.py pseudo-gt VIDEO -o gt.json` generates **approximate** labels
using the most sensitive settings (not true ground truth: it will not catch errors the models share).

## Tests

```bash
pip install pytest && python -m pytest -q tests
```

## Important

- 100% recall cannot be guaranteed with AI. For legal (GDPR) use, the output must be spot-checked by a human.
- The detectors may miss faces/plates seen in profile, partly hidden or far away; `--tile`, `--head-fallback`,
  lower `--conf-plate`/`--conf-face` and a larger `--margin-face` help in such cases.
- Check the license requirements of the AGPL-3.0 license plate model and of Ultralytics (AGPL-3.0)
  before commercial use.
