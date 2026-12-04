"""Masks to outlines (memory/93): SAM 3's masks kept as polygons."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from beemonitor.detection.outline import mask_to_polygon  # noqa: E402
from beemonitor.detection.sam3_detector import Sam3Detector  # noqa: E402


def disc(h=200, w=300, cx=150, cy=100, r=60):
    yy, xx = np.mgrid[:h, :w]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r


def test_a_disc_becomes_a_polygon_around_it():
    pts = mask_to_polygon(disc())
    assert pts and 8 <= len(pts) <= 64
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    assert 88 <= min(xs) and max(xs) <= 212 and 38 <= min(ys) and max(ys) <= 162


def test_nothing_or_noise_gives_none():
    assert mask_to_polygon(np.zeros((50, 50), bool)) is None
    speck = np.zeros((50, 50), bool)
    speck[10:12, 10:12] = True
    assert mask_to_polygon(speck) is None


def test_the_largest_region_wins_and_points_are_capped():
    m = disc(r=60)
    m[0:5, 0:5] = True
    pts = mask_to_polygon(m, max_points=10)
    assert 3 <= len(pts) <= 10
    assert min(p[0] for p in pts) > 50


def test_the_detector_keeps_outlines_only_when_asked():
    post = {"boxes": np.array([[90.0, 40.0, 210.0, 160.0]]), "scores": np.array([0.9]),
            "masks": [disc()]}
    with_outline = Sam3Detector(outlines=True)._found(post)
    assert len(with_outline[0]) == 6 and with_outline[0][5]
    without = Sam3Detector()._found(post)
    assert without[0][5] is None
