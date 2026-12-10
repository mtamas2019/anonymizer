# Közúti videó anonimizáló (rendszám + arc)

Python CLI, amely közúti videókon YOLO-alapú detektálással kitakarja a **rendszámokat** és az **arcokat**.
Offline batch feldolgozás, GPU-n, magas recall-ra hangolva.

## Működés

1. **Detektálás** (1. menet): rendszám- és arcdetektor (Ultralytics YOLO) minden képkockán.
   Opcionálisan tiling (`--tile N`) a kis/távoli célokra, és fej-tartalék (`--head-fallback`).
2. **Stabilizálás**: IoU-alapú tracker, a detektor-kimaradások interpolációval kitöltve, a trackek
   elején és végén perzisztencia (nincs villogás / takaratlan képkocka).
3. **Kitakarás** (2. menet): a rendszám alapból tömör fekete kitöltés (visszafejthetetlen, `--style-plate`), az arc/fej elmosás (`--style-face blur`); `--style fill|blur|pixel` mindkettőt felülírja.
4. **Kódolás**: ffmpeg (NVENC, ha elérhető, különben libx264), az **eredeti hangsávval**.
   A metaadatokat (pl. GPS, készülékinfó) alapból **nem** másolja át; `--keep-metadata` kapcsolóval igen
   (a külön adatsávban tárolt GPS-nyomvonalat így sem).

## Használt modellek

| Mire | Fájl a `models/` alatt | Modell | Forrás (Hugging Face) | Licenc |
|---|---|---|---|---|
| Rendszám | `plate_yolo11l.pt` | YOLOv11 large | `morsetechlab/yolov11-license-plate-detection` | AGPL-3.0 |
| Arc | `face_yolo11x.pt` | YOLOv11 extra-large | `AdamCodd/YOLOv11x-face-detection` | Apache-2.0 |
| Fej-tartalék (csak `--head-fallback`) | `yolo11m.pt` | YOLOv11 medium (COCO, személy osztály) | Ultralytics, automatikus letöltés | AGPL-3.0 |

Az első kettő az alapértelmezett; `--plate-model` / `--face-model` kapcsolóval cserélhető.

## Telepítés

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # RTX 50xx; régebbi (GTX 10xx) kártyához: cu126
pip install -r requirements.txt
```

Szükséges az `ffmpeg` és az `ffprobe`.

### Modellek letöltése

A modellek nincsenek a repóban (`models/*.pt` ignorálva):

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

Egyedi modell: `--plate-model` / `--face-model`. A `--head-fallback` a COCO `yolo11m.pt` modellt használja
(az Ultralytics automatikusan letölti).

## Használat

```bash
# egy videó
python -m anonymizer input.mp4 -o out/input_anon.mp4

# mappa (almappákkal együtt), a kimenet ugyanazt a struktúrát követi
python -m anonymizer videok/ -o out/ --recursive

# még nagyobb recall: csempézés + fej-tartalék + alacsonyabb küszöb
python -m anonymizer input.mp4 -o out/x.mp4 --tile 2 --head-fallback --conf-plate 0.15
```

Fontosabb kapcsolók: `--style-plate` / `--style-face` (`fill|blur|pixel`, alap: fill / blur), `--style` (mindkettő), `--conf-plate` (alap: 0.4), `--conf-face` (alap: 0.3), `--imgsz` (alap: 1280),
`--tile`, `--head-fallback`, `--margin-plate`, `--margin-face`, `--device`, `--batch`, `--gap-seconds`,
`--encoder`, `--crf`, `--no-audio`, `--keep-metadata`, `--save-boxes`, `--overwrite`. Teljes lista: `python -m anonymizer --help`.

Megjegyzés: GPU-n alapból FP16 fut (RTX 5060 Ti-n kb. 1,7x gyorsabb az FP32-nél). A Pascal-generációs kártyákon (pl. GTX 10xx) az FP16 lassabb lehet, ott használd a `--no-half` kapcsolót.

## Recall mérése

```bash
python -m anonymizer sample.mp4 -o out/sample.mp4 --save-boxes
python scripts/evaluate.py recall sample.gt.json out/sample.boxes.json
```

Címke-formátum: `{"frames": {"12": [[x1, y1, x2, y2, "plate"], [x1, y1, x2, y2, "face"]]}}`.
Kézi címke hiányában `python scripts/evaluate.py pseudo-gt VIDEO -o gt.json` a legérzékenyebb beállításokkal
generál **közelítő** címkéket (nem valódi ground truth, a modellek közös hibáit nem fogja meg).

## Tesztek

```bash
pip install pytest && python -m pytest -q tests
```

## Fontos

- 100%-os recall AI-val nem garantálható. Jogi (GDPR) felhasználásnál a kimenetet emberi szúrópróbával ellenőrizni kell.
- A detektorok profilból, takarva, távolról látszó arcokat/rendszámokat kihagyhatnak; ilyenkor segít a
  `--tile`, a `--head-fallback`, az alacsonyabb `--conf-plate`/`--conf-face` és a nagyobb `--margin-face`.
- Az AGPL-3.0 licencű rendszám-modell és az Ultralytics (AGPL-3.0) licenckövetelményeit kereskedelmi
  felhasználásnál ellenőrizni kell.
