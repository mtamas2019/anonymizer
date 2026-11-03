"""Időbeli stabilizálás: egyszerű IoU-alapú tracker + hézag-kitöltés és doboz-perzisztencia.

Offline (kétmenetes) működés: az első menetben minden képkockán detektálunk, itt a
detektálásokból trackeket építünk, a hiányzó képkockákat interpoláljuk, a track elejét és
végét pedig röviden kiterjesztjük. Így a pillanatnyi detektor-kimaradások sem hagynak
takaratlan képkockát, de a kitakarás nem is "húzódik" el a céltól:

- a párosítás szigorú (átfedés + hasonló méret), így két különböző jármű nem olvad egy trackbe;
- a perzisztencia csak a doboz helyét viszi tovább (a méretét nem extrapolálja);
- az egyetlen, bizonytalan arc-detektálás (villogó zaj) nem kerül kitakarásra.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detectors import FACE, Detection

# arc-zaj szűrése: az egyetlen találatból álló arc-track csak nagy biztonság mellett marad meg
FACE_SINGLE_HIT_MIN_CONF = 0.45
MIN_AREA_RATIO = 0.5   # a párosított dobozok területaránya legalább ennyi (és legfeljebb 1/ennyi)


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _center(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def _area(b) -> float:
    return max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))


def _shift(box: np.ndarray, d: np.ndarray) -> np.ndarray:
    return box + np.array([d[0], d[1], d[0], d[1]])


@dataclass
class Track:
    kind: str
    obs: dict[int, np.ndarray] = field(default_factory=dict)  # frame -> [x1,y1,x2,y2]
    confs: dict[int, float] = field(default_factory=dict)
    last_frame: int = -1
    last_box: np.ndarray | None = None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))  # a KÖZÉPPONT sebessége (px/kocka)
    missed: int = 0

    def predict(self) -> np.ndarray:
        return _shift(self.last_box, self.velocity * (self.missed + 1))

    def update(self, frame: int, box: np.ndarray, conf: float):
        if self.last_box is not None:
            dt = max(1, frame - self.last_frame)
            v = (_center(box) - _center(self.last_box)) / dt
            self.velocity = v if len(self.obs) < 2 else 0.6 * self.velocity + 0.4 * v
        self.obs[frame] = box
        self.confs[frame] = conf
        self.last_frame = frame
        self.last_box = box
        self.missed = 0


def _match(tracks: list[Track], dets: list[Detection]):
    """Mohó párosítás a predikált dobozzal: kellő átfedés és hasonló méret kell."""
    cands = []
    for ti, t in enumerate(tracks):
        p = t.predict()
        pa = _area(p)
        for di, d in enumerate(dets):
            b = d.box
            ratio = _area(b) / pa
            if not (MIN_AREA_RATIO <= ratio <= 1 / MIN_AREA_RATIO):
                continue
            s = iou(p, b)
            if s < 0.15:
                # gyors mozgásnál az átfedés elvékonyodhat: nagyon közeli középpont még elfogadható
                dist = float(np.linalg.norm(_center(p) - _center(b)))
                ref = max(p[2] - p[0], p[3] - p[1], 1.0)
                if dist < 0.3 * ref:
                    s = 0.15 + 0.05 * (1 - dist / (0.3 * ref))
                else:
                    continue
            cands.append((s, ti, di))
    cands.sort(reverse=True)
    used_t, used_d, pairs = set(), set(), []
    for s, ti, di in cands:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        pairs.append((ti, di))
    return pairs, used_t, used_d


def build_tracks(all_dets: list[list[Detection]], max_age: int) -> list[Track]:
    """Detektálásokból trackek; a track `max_age` kimaradt képkockáig 'él'."""
    tracks: list[Track] = []
    for kind in sorted({d.kind for frame in all_dets for d in frame}):
        active: list[Track] = []
        for fi, frame_dets in enumerate(all_dets):
            dets = [d for d in frame_dets if d.kind == kind]
            pairs, used_t, used_d = _match(active, dets)
            for ti, di in pairs:
                active[ti].update(fi, np.array(dets[di].box, dtype=np.float64), dets[di].conf)
            for ti, t in enumerate(active):
                if ti not in used_t:
                    t.missed += 1
            for di, d in enumerate(dets):
                if di not in used_d:
                    t = Track(kind=kind)
                    t.update(fi, np.array(d.box, dtype=np.float64), d.conf)
                    active.append(t)
                    tracks.append(t)
            active = [t for t in active if t.missed <= max_age]
    return tracks


def _keep(t: Track) -> bool:
    """Az arc-zaj szűrése: az 1 találatos, bizonytalan arc-track eldobva."""
    if t.kind == FACE and len(t.obs) < 2:
        return max(t.confs.values()) >= FACE_SINGLE_HIT_MIN_CONF
    return True


def stabilize(
    all_dets: list[list[Detection]],
    max_gap: int,
    pad_before: int,
    pad_after: int,
) -> list[list[tuple]]:
    """Képkockánként a kitakarandó dobozok: (x1, y1, x2, y2, fajta) – a trackek nyers
    detektálásai + interpoláció + rövid perzisztencia."""
    n = len(all_dets)
    out: list[list[tuple]] = [[] for _ in range(n)]

    for t in build_tracks(all_dets, max_age=max_gap):
        if not _keep(t):
            continue
        frames = sorted(t.obs)
        for f in frames:
            out[f].append((*t.obs[f], t.kind))
        # 1) hézagok kitöltése lineáris interpolációval
        for f1, f2 in zip(frames, frames[1:]):
            if f2 - f1 > 1:
                b1, b2 = t.obs[f1], t.obs[f2]
                for f in range(f1 + 1, f2):
                    a = (f - f1) / (f2 - f1)
                    out[f].append((*((1 - a) * b1 + a * b2), t.kind))
        # perzisztencia: az 1 találatos trackeket csak 1 kockányit tartjuk
        single = len(frames) < 2
        after = min(pad_after, 1) if single else pad_after
        before = min(pad_before, 1) if single else pad_before
        first, last = frames[0], frames[-1]
        # 2) track vége: a doboz helye (méret nélkül extrapolálva), a sebesség csak 2 kockáig számít
        v = t.velocity
        for k in range(1, after + 1):
            f = last + k
            if f >= n:
                break
            out[f].append((*_shift(t.obs[last], v * min(k, 2)), t.kind))
        # 3) track eleje: visszafelé tartás (a detektor késve veheti észre a kis/távoli célt)
        v0 = (_center(t.obs[frames[1]]) - _center(t.obs[first])) / max(1, frames[1] - first) if not single else np.zeros(2)
        for k in range(1, before + 1):
            f = first - k
            if f < 0:
                break
            out[f].append((*_shift(t.obs[first], -v0 * min(k, 2)), t.kind))
    return out
