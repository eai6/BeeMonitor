# 86 — Confidence floor on the tracker node

**Status:** built (2026-11-29). Requested by the user: "the node will be set to get all detections, but then filter
with the confidence parameter but keep all the detections … so that the re-tracking can do this on web."

## The idea
- The **detection node's** confidence decides what the GPU saves in `detections.csv` (default 0.4 for video).
- The **tracker node's** new "Track detections from confidence" (`beetrack_min_confidence`, default 0 = all)
  decides which saved detections are tracked. Changing it re-tracks on the web (memory/69), no GPU.
- So: set the detection node low (around 0.1) and choose the threshold on the tracker node, as often as wanted.

## Why the web result equals a GPU run at that threshold
- NMS is greedy by confidence: a lower box never removes a higher one, so NMS-then-filter = filter-then-NMS.
- When YOLO runs depends on motion only (`frames_since_motion`), never on what was detected.
- The filter is applied to each `update()` call after the calls are built, so a frame whose detections all
  fall below the floor is still an empty update, as on the worker.

## How it fits
- Web only: `executors._pipeline_tracker_settings` drops `min_confidence`, so the GPU payload and its cache
  hash don't change. The worker would ignore the key anyway (`video_analyzer.py` keeps known keys only).
- `retrack.run.REPLAYABLE` has the key, so "Update this batch" treats it as a web change.
- `tracked_with` records the GPU's tracks as made at 0; a re-track recorded before this existed counts as 0.
- A run launched with a floor is queued for a recount when it completes (`engine._tracks_from_a_confidence`),
  which re-tracks it once.

## Limits
- Can't go below the detection node's confidence: nothing lower was saved.
- BeeTrack only (the other trackers aren't replayed).
- Species-ID crops are taken on the GPU from its own (unfiltered) tracks and follow the new tracks by box.
