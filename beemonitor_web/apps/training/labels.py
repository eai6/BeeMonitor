"""A frame's labels as Ultralytics label lines, for a Detect or a Segment job.

Detect: ``class cx cy w h``, normalised; a polygon label trains as its box.
Segment (memory/93): ``class x1 y1 x2 y2 ...``, normalised; a polygon label
is its outline and a box label its rectangle ("a rectangle is just an
outline that is a box").
"""

from __future__ import annotations


def _clip(v):
    return min(1.0, max(0.0, v))


def _outline(box, W, H):
    points = box.get("points")
    if not (isinstance(points, list) and len(points) >= 3):
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        points = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    return " ".join(f"{_clip(px / W):.6f} {_clip(py / H):.6f}" for px, py in points)


def label_lines(ann, class_ids=None, task="detect") -> str:
    """``ann``'s labels as label lines. ``class_ids`` maps a class name to the
    id it trains as; labels of other classes are dropped (None keeps every
    label with its own ``class_id``). A frame with none left gives "", a
    negative example."""
    W, H = ann.image_width, ann.image_height
    lines = []
    for box in ann.boxes or []:
        if class_ids is None:
            cid = box.get("class_id")
        else:
            cid = class_ids.get(box.get("class"))
        if cid is None:
            continue
        if task == "segment":
            lines.append(f"{cid} {_outline(box, W, H)}")
        else:
            cx = (box["x"] + box["w"] / 2) / W
            cy = (box["y"] + box["h"] / 2) / H
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {box['w'] / W:.6f} {box['h'] / H:.6f}")
    return "\n".join(lines)

