# 90 — Track numbers in a chunked clip

**Status:** built and pushed 2026-12-03 (47a9824).

## What the user asked (2026-12-03)
Track ids like 1000002 on a 35-minute clip: "how could there be 1000002 track number? there
are not that many tracks" → "make the track integers 1, 2 and so on. we can have a column
for tracking which chunk of the video the track is from".

## Why the ids were huge
A long clip is tracked in chunks of at most 20 min (`_CHUNK_LIMIT_SECONDS`, the GPU's 1 h
cap), each chunk's tracker numbering from 1. The merge namespaced chunk i's track n as
i × 1,000,000 + n (`_remap_chunk_track_id`) so the seam join (`chunk_stitch.stitch`) could
tell the chunks apart.

## Decisions (user, 2026-12-03)
- **Numbers continue across chunks** (chunk 1: 1–87, chunk 2: 88 …), unique in the clip;
  a `chunk` column (from 1) says where each track started. Not "restart at 1 per chunk".
- **Old clips renumber when re-tracked** (Update this batch); no bulk rewrite. Until then,
  their `chunk` is read from the old id (1000009 → chunk 2).
- Shorter (10 min) chunks: not done; more seams, more invocations, nothing gained.

## Built
- `chunk_stitch.renumber(rows, renames)` after `stitch` (which now fills `renames`); returns
  the namespaced → new id map. Merge (`_merge_chunk_results`) does tracking first and maps the
  events CSV through it; re-track replay (`retrack/run.replay_clip`) renumbers too and writes
  the `chunk` column.
- `tracks.chunk_of`; `chunk` after `track_id` in TRACK_FIELDS and TRACKING_FIELDS (1 for a
  clip tracked in one piece).
- Tests: `test_chunk_stitch` (RenumberTests, ChunkColumnTests),
  `test_chunking.ChunkedTrackNumbersTest`.
