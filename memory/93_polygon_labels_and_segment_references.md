# 93 · Polygon labels, segmentation training, segment references

Status: **step 1 built** (2026-12-04): editor polygon tool, SAM 3 outlines.
Step 2 (trainer + pipeline) not started. Design canvas:
https://claude.ai/artifact/PyvAvk75Ghkd5gn2WqQKK8

## The ask

> "I want to annotate these flowers, but the rectangular label picks too much
> from the board itself. Can we have polygon like labeling … fine-tune the
> models for segmentation … then in the pipeline the ROI should be able to use
> segments for the analysis."
> On the pipeline screen: "i just want to be able to use the segments as ROI
> for pipeline. that uses a detector for finding reference objects."

## Decisions (user, 2026-12-04)

- **Boxes in Segment training are kept**: "a rectangle is just an outline that
  is a box". A box label trains as a 4-point outline.
- **Which frames**: the training form's existing "Only frames that contain a
  selected class" (`frames_with_class`) + Classes to train. No new control.
- **Pipeline**: no new node or Reference-node setting. A Detect node (sampled,
  static objects) wired into Events/Interactions' reference port already
  makes references (`executors.detected_reference` / `_sampled_references`);
  with a Segment model those references carry the mask outline (`points`).
  Events, interactions, trips and the overlay already test `points`
  (`ops._inside` / `_in_polygon`, memory/52).
- Two steps: editor + SAM 3 first, then trainer + pipeline.

## Step 1, built

- A label is `{x, y, w, h, class, class_id, …}` px; a polygon adds
  `points: [[x, y], …]` and x/y/w/h are its bounds, so box readers (YOLO detect
  export, review thumbnails) keep working. No migration (`boxes` is JSON).
- `annotations/shapes.py clean_label`: on save, a malformed outline is dropped,
  a real one sets the bounds. `SaveAnnotationView` requires a list.
- Editor (`annotations/editor.html`): Box (B) / Polygon (P) tool; click to add
  points, first point or Enter closes, Backspace takes one back, Esc cancels;
  drag a point; double-click an edge adds one; drag the edge or the selected
  body to move. In Polygon, a click inside an unselected label starts tracing
  (a flower may sit in a big box); select by its edge or the Labels list.
- SAM 3: `beemonitor.detection.outline.mask_to_polygon` (largest contour,
  ≤64 points). `Sam3Detector(outlines=True)` keeps `metadata["points"]`;
  `sagemaker_backend/inference.py` (`_frame_detector`, sample-and-label) adds
  `points` to each box (`_with_points`). Tracking keeps `outlines=False`.
  Needs the GPU image rebuilt and deployed (memory: push, then bump the tag).
  `sagemaker_backend/sam3/inference.py` is the retired separate image: unchanged.

## Open: outlines for every SAM 3 class (2026-12-04)

SAM 3 pre-labelling now outlines **every** class (bees too), deployed as
dde44f9. Detection training is unaffected (it reads each label's box), but for
detection-only labelling the polygons are clutter. The user chose to keep it
as is for now: "we may need to adjust this all polygons in the future". If
asked, the plan was: boxes by default, outlines only for classes chosen in a
project setting ("Classes labelled as outlines"), which step 2 can reuse to
decide what trains as a segment. Needs a web change and a GPU image rebuild.

## Step 2, to build

- Trainer: `task` (detect/segment) on TrainingJob + CustomModel; `-seg` base
  models; YOLO-seg label lines (polygon, or box as 4 points); `(M)` metrics;
  outline previews; export/test split as today.
- Pipeline: GPU sampled Detect with a `-seg` model reads `r.masks.xy` →
  `points`; `_sampled_references` / `ops.count_distinct_objects` carry them;
  `retrack/run.py:134` cache key gains points.
