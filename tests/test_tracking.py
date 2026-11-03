"""A stabilizálás (hézag-kitöltés, perzisztencia) ellenőrzése szintetikus detektálásokkal."""

from anonymizer.detectors import Detection
from anonymizer.tracking import stabilize


def _moving(frame: int) -> Detection:
    x = 100 + 5 * frame
    return Detection(x, 200, x + 60, 230, 0.9, "plate")


def _covers(boxes, x1, y1, x2, y2) -> bool:
    return any(b[0] <= x1 and b[1] <= y1 and b[2] >= x2 and b[3] >= y2 for b in boxes)


def test_gap_is_interpolated():
    n = 30
    dets = [[_moving(f)] if f not in range(10, 16) else [] for f in range(n)]
    out = stabilize(dets, max_gap=10, pad_before=0, pad_after=0)
    for f in range(10, 16):
        d = _moving(f)
        assert out[f], f"{f}. kocka takaratlan maradt"
        assert _covers(out[f], d.x1 + 2, d.y1 + 2, d.x2 - 2, d.y2 - 2)


def test_persistence_after_and_before():
    n = 40
    dets = [[_moving(f)] if 10 <= f < 20 else [] for f in range(n)]
    out = stabilize(dets, max_gap=10, pad_before=3, pad_after=4)
    assert all(out[f] for f in range(7, 24))
    assert not out[5] and not out[26]


def test_two_objects_stay_separate():
    n = 20
    dets = [[Detection(100, 100, 150, 130, 0.9, "plate"), Detection(500, 300, 560, 330, 0.9, "plate")]
            if f != 8 else [Detection(100, 100, 150, 130, 0.9, "plate")] for f in range(n)]
    out = stabilize(dets, max_gap=5, pad_before=0, pad_after=0)
    assert _covers(out[8], 500, 300, 560, 330)
    assert _covers(out[8], 100, 100, 150, 130)


def test_long_gap_not_bridged():
    n = 60
    dets = [[_moving(f)] if f < 10 or f >= 50 else [] for f in range(n)]
    out = stabilize(dets, max_gap=5, pad_before=0, pad_after=0)
    assert not out[30]
