# 93 · Polygon labels, segmentation training, segment references

Status: **step 1 built** (2026-12-04): editor polygon tool, SAM 3 outlines.
**Step 2a built** (2026-12-05): the Segment trainer. **Step 2b built**
(2026-12-05): a Segment model's outlines as pipeline references. Design canvas:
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

## Step 2a, built: the Segment trainer

- `Task` (detect/segment) on TrainingJob and CustomModel (migration 0017),
  default Detect; a form post without it is Detect.
- Form: Task cards above Base Model. The Base Model list is unchanged;
  Segment uses its `-seg` weights (`views.ultralytics_weights(base, task)`;
  every listed model has one in Ultralytics 8.4). A fine-tune source must
  have learned the same task (the default bee model is Detect): greyed out
  in the select, refused in `clean()`.
- Labels: `training/labels.py label_lines` (polygon → outline, box → its 4
  corners, normalised and kept on the frame); the dataset summary counts
  outlines and boxes, shown under Task on the job page.
- `train.py`: manifest `task`; `mask_*` metrics from `(M)` keys, test
  `r.seg`, epoch `mask_mAP50` (box columns exclude `(m)`); no ONNX copy for
  Segment (the CPU tube counter reads boxes). Val previews draw masks as is.
  Checked locally: a 1-epoch `yolo26n-seg.yaml` run on outline + rectangle
  labels trains and reports exactly these keys.
- Pages: mask cards (validation and test), a Mask mAP50 line in the epoch
  chart, a Segment badge on the model list and page.
- Not done: the annotation project's dataset export zip still writes boxes
  only (`annotations/views.py` `to_yolo_format`).
- Trainer image is `:latest`, so CI's build is enough (no pulumi). A Segment
  job started before that build trains, but without mask metrics.

## Step 2b, built: outlines as references

- GPU (`sagemaker_backend/inference.py` `_frame_detector`, YOLO branch): a
  `-seg` model's `r.masks.xy[k]` → `points` (pixels) via
  `outline.simplify_polygon` (≤64 points). This branch serves both a sampled
  Detect node and project pre-annotation with your own model, so a Segment
  model pre-labels with outlines too. Needs the GPU image (push, bump tag).
- `ops._sampled_shapes` carries points; `sampled_boxes` is unchanged (3-tuples).
  `count_distinct_objects` keeps the best detection's outline per object
  (or the first with one); the count-metric table drops it.
- `executors._sampled_references` scales points to 0..1 beside the box, in
  `nest_layout`; `ops.roi_references` / `_inside` already use them.
- Detect node's model picker: "<name> · Segment (outlines)".
- Only the **sampled** Detect path gives outlines. A full-frame (tracking)
  Detect node used as a reference, and photos, stay boxes.
- Not changed: the re-track key (`retrack/run.py tubes_key`) fingerprints
  boxes only; the tracker keeps a lost track at tube boxes, so outlines
  don't change its result.
