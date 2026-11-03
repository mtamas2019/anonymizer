"""Időbeli stabilizálás: egyszerű IoU-alapú tracker + hézag-kitöltés és doboz-perzisztencia.

Offline (kétmenetes) működés: az első menetben minden képkockán detektálunk, itt a
detektálásokból trackeket építünk, a hiányzó képkockákat interpoláljuk, a track elejét és
végét pedig kiterjesztjük. Így a pillanatnyi detektor-kimaradások sem hagynak takaratlan
képkockát.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detectors import Detection


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


@dataclass
class Track:
    kind: str
    obs: dict[int, np.ndarray] = field(default_factory=dict)  # frame -> [x1,y1,x2,y2]
    last_frame: int = -1
    last_box: np.ndarray | None = None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    missed: int = 0

    def predict(self) -> np.ndarray:
        return self.last_box + self.velocity * (self.missed + 1)

    def update(self, frame: int, box: np.ndarray):
        if self.last_box is not None:
            dt = max(1, frame - self.last_frame)
            v = (box - self.last_box) / dt
            self.velocity = 0.6 * self.velocity + 0.4 * v if len(self.obs) > 1 else v
        self.obs[frame] = box
        self.last_frame = frame
        self.last_box = box
        self.missed = 0


def _match(tracks: list[Track], dets: list[Detection]):
    """Mohó párosítás: IoU a predikált dobozzal, vagy középpont-közelség."""
    cands = []
    for ti, t in enumerate(tracks):
        p = t.predict()
        pw, ph = max(1.0, p[2] - p[0]), max(1.0, p[3] - p[1])
        for di, d in enumerate(dets):
            b = d.box
            s = iou(p, b)
            if s < 0.1:
                cx, cy = _center(p)
                dx, dy = _center(b)
                dist = ((cx - dx) ** 2 + (cy - dy) ** 2) ** 0.5
                ref = max(pw, ph)
                if dist < 0.6 * ref:
                    s = 0.1 + 0.1 * (1 - dist / (0.6 * ref))  # gyenge, de elfogadható egyezés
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
                active[ti].update(fi, np.array(dets[di].box, dtype=np.float64))
            for ti, t in enumerate(active):
                if ti not in used_t:
                    t.missed += 1
            for di, d in enumerate(dets):
                if di not in used_d:
                    t = Track(kind=kind)
                    t.update(fi, np.array(d.box, dtype=np.float64))
                    active.append(t)
                    tracks.append(t)
            active = [t for t in active if t.missed <= max_age]
    return tracks


def stabilize(
    all_dets: list[list[Detection]],
    max_gap: int,
    pad_before: int,
    pad_after: int,
) -> list[list[tuple]]:
    """Képkockánként a kitakarandó dobozok: (x1, y1, x2, y2, fajta) – nyers detektálások +
    interpoláció + perzisztencia."""
    n = len(all_dets)
    out: list[list[tuple]] = [[] for _ in range(n)]
    # a nyers detektálások mindig bekerülnek
    for fi, dets in enumerate(all_dets):
        out[fi].extend((*d.box, d.kind) for d in dets)

    for t in build_tracks(all_dets, max_age=max_gap):
        frames = sorted(t.obs)
        # 1) hézagok kitöltése lineáris interpolációval
        for f1, f2 in zip(frames, frames[1:]):
            if f2 - f1 > 1:
                b1, b2 = t.obs[f1], t.obs[f2]
                for f in range(f1 + 1, f2):
                    a = (f - f1) / (f2 - f1)
                    out[f].append((*((1 - a) * b1 + a * b2), t.kind))
        # 2) track vége: tartás (sebességgel extrapolálva, csillapítva)
        first, last = frames[0], frames[-1]
        v = t.velocity
        for k in range(1, pad_after + 1):
            f = last + k
            if f >= n:
                break
            out[f].append((*(t.obs[last] + v * min(k, 3)), t.kind))
        # 3) track eleje: visszafelé tartás (a detektor késve veheti észre a kis/távoli célt)
        if len(frames) > 1:
            v0 = (t.obs[frames[1]] - t.obs[first]) / max(1, frames[1] - first)
        else:
            v0 = np.zeros(4)
        for k in range(1, pad_before + 1):
            f = first - k
            if f < 0:
                break
            out[f].append((*(t.obs[first] - v0 * min(k, 3)), t.kind))
    return out
