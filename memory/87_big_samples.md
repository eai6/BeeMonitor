# 87 — Big samples: thousands of frames a clip, or a total across clips

**Status:** built (2026-11-29), not deployed. Design canvas: https://claude.ai/artifact/S7Nw3aSmzHTT3pXJ2L95Ay
(artboard 4). Requested by the user: one 34-minute clip gave 20 frames; they want 5k–10k, and "if I want 5k
frames and there is one clip then get it all from it. if i have 1k clips and I want 10k frames, then maybe it
will be 10 or 20 frames per clip".

## Why a clip gave 20 frames
- `SAMPLING_SCAN_SECONDS=60`: one 60-second stretch of each clip was scanned (memory/57).
- `SAMPLING_CANDIDATES=30`: SAM 3 checked at most 30 frames of it; the best "Frames per clip" were kept.
- `params_for` capped "Frames per clip" at 200, though the box took 2,000.

## What changed
- **The panel** (GPU sampling): "How many frames" is **per clip** (as before) or **in total** across the
  selected clips. The total is shared out by `sampling_remote.per_clip`: an even share, the rest from clips
  that can give more when short ones can't. A 0.25 s gap is offered. The estimate shows GPU-hours for a big
  sample.
- **Up to 30 a clip (`SMALL_SAMPLE`)** works as before: one task, a 60-second stretch, 30 candidates.
- **More** (`sampling_remote.plan`): the whole clip is scanned, with `OVERSAMPLE` (2) candidates per frame
  wanted, capped by the clip's length (`duration / min_gap`). It is cut into **pieces**, one task each
  (`solo`, so one GPU call each), of at most `PIECE_CANDIDATES / classes` candidates: SAM 3 is ~0.58 s a frame
  per class (memory/38 §6), so a 1,200-candidate piece is ~12 minutes against the 30-minute invocation limit.
  Each piece carries `start_s`, `end_s`, `candidates`, its share of `max_frames`, and `units` (clip
  equivalents, for the quota estimate and the usage units). Charging is by GPU seconds as always.
- **The worker** (`sample_label.py`): a clip payload may carry `start_s`/`end_s` (`range_s`) and its own
  `candidates`. Past `HOLD_MAX` (60) candidates it runs in **two passes**: motion is scored holding no frames,
  then `frames_at` decodes only the candidates, SAM 3 checks them `DETECT_BATCH` at a time, and frames with
  moving insects are kept as JPEGs. Picks then carry `jpeg`, `w`, `h`; the handler uploads them as they are.
  Memory no longer grows with the candidate count (it held `2 × candidates` full frames).
- **Status:** the project page counts clips, not tasks, so a clip's pieces show as one.
- **Sampling again** adds frames: labelled or reviewed frames are kept (as before); "replace" drops only
  untouched placeholders.

## Deploy order
The worker change is in the SAM 3 GPU image: push the code, then bump the image tag on its own, check the tag
in ECR, and the user runs `pulumi up` (memory: GPU image tag = push head). Until then the old worker ignores a
piece's range and candidates, so every piece would scan the whole clip with 30 candidates: don't ask for more
than 30 a clip before the image is live.

## Limits
- A clip gives at most one frame per gap of its length (34 min at 0.5 s: 4,144), and fewer where nothing moves.
- Pieces split by time, so a busy piece and a quiet one get the same share; the shortfall isn't moved.
