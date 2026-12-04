"""A label's shape: a box, or a polygon outline with its box (memory/93).

A label is ``{x, y, w, h, class, class_id, ...}`` in image pixels. An outline
adds ``points``, ``[[x, y], ...]``; its ``x, y, w, h`` are then the outline's
bounding box, so everything that reads boxes keeps working.
"""

from __future__ import annotations


def _number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError
    return round(float(v), 1)


def clean_points(points):
    """``points`` as ``[[x, y], ...]`` with at least three, or None."""
    if not isinstance(points, list):
        return None
    out = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            return None
        try:
            out.append([_number(p[0]), _number(p[1])])
        except ValueError:
            return None
    return out if len(out) >= 3 else None


def clean_label(box):
    """A label as saved: an outline that isn't one is dropped (the label stays
    a box); a real one sets the box to its bounds."""
    if not isinstance(box, dict):
        return box
    box = dict(box)
    if "points" not in box:
        return box
    points = clean_points(box.pop("points"))
    if points:
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        box.update(points=points, x=round(min(xs)), y=round(min(ys)),
                   w=round(max(xs) - min(xs)), h=round(max(ys) - min(ys)))
    return box
