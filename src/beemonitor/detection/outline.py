"""An object's outline from its segmentation mask (memory/93).

SAM 3 (and later a YOLO ``-seg`` model) gives each detection a mask; a label
or a reference keeps it as a polygon, ``[[x, y], ...]`` in image pixels.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

# Most points an outline keeps: enough for a flower's petals, few enough to
# drag by hand in the editor.
MAX_POINTS = 64
# Smallest mask kept, in pixels: anything smaller is noise.
MIN_AREA = 16


def mask_to_polygon(mask, max_points: int = MAX_POINTS) -> Optional[List[List[int]]]:
    """The outline of ``mask`` (H×W, bool or 0/1, numpy or torch): its largest
    region's outer contour, simplified to at most ``max_points`` points.
    None when there is no region worth keeping."""
    import cv2

    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    m = (np.asarray(mask) > 0.5).astype(np.uint8)
    if m.ndim != 2 or not m.any():
        return None
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_AREA:
        return None
    return _simplify(contour, max_points)


def simplify_polygon(points, max_points: int = MAX_POINTS) -> Optional[List[List[int]]]:
    """An outline already given as points (a YOLO ``-seg`` model's
    ``masks.xy``, pixels) simplified the same way: at most ``max_points``.
    None when it has fewer than three points or no area."""
    import cv2

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 3 or cv2.contourArea(pts) < MIN_AREA:
        return None
    return _simplify(pts, max_points)


def _simplify(contour, max_points):
    import cv2

    perimeter = cv2.arcLength(contour, True)
    eps = 0.004 * perimeter
    approx = cv2.approxPolyDP(contour, eps, True)
    while len(approx) > max_points:
        eps *= 1.5
        approx = cv2.approxPolyDP(contour, eps, True)
    if len(approx) < 3:
        return None
    return [[int(round(float(p[0][0]))), int(round(float(p[0][1])))] for p in approx]
