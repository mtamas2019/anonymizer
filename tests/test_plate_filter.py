"""A mintavideókban látott valódi rendszám- és téves dobozméretek (1920x1080)."""
import pytest

from anonymizer.detectors import on_vehicle, plausible_plate


@pytest.mark.parametrize("w,h", [(128, 33), (21, 7), (15, 13), (39, 33), (48, 51), (300, 70)])
def test_real_plate_shapes_are_kept(w, h):
    assert plausible_plate(w, h, 1920, 1080)


@pytest.mark.parametrize("w,h", [(528, 338), (444, 340), (189, 177), (117, 105), (82, 158), (23, 53), (13, 29)])
def test_huge_or_upright_boxes_are_dropped(w, h):
    assert not plausible_plate(w, h, 1920, 1080)


def test_plate_must_sit_on_a_vehicle():
    car = [(100, 100, 300, 250)]
    assert on_vehicle((180, 200, 220, 215), car)
    assert on_vehicle((295, 240, 325, 252), car)  # a jármű szélén lógó doboz (10% ráhagyás)
    assert not on_vehicle((500, 200, 540, 215), car)
    assert not on_vehicle((180, 200, 220, 215), [])
