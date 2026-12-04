# 91 · Review one nest tube over the season

Status: **built** (2026-12-03). Design canvas:
https://claude.ai/artifact/TbmfHEnMfprPoc9nMmzZDq

## The ask

> "I have a user that want to review just activity at a specific nest tube
> overtime … review all events or trips at just one specific nest tube
> throughout the nesting season."

## The design

A **Tube** picker on the review page (`?batch=…&device=…&tube=<reference>`),
beside Unit or site. With a tube picked, the page is that tube's season,
still one day at a time (memory/84):

- **Season strip**: a bar per recorded day of the place, its height the tube's
  events that day, the reviewed (called) share dark; a bar opens its day.
- **Day list and ◀ ▶**: only days with events at the tube, labelled
  "N events at Tube 7 · M reviewed". Opens on the first day with one not called.
- **Clips**: only the day's clips with an event (or an added event) at the tube.
- **Events and Trips**: that tube's only. **Interactions**: greyed out; they
  name no tube.
- **Next unreviewed (U)**: past the day's last open event, goes on to the next
  day with one open (events); in Trips, to the next day.
- **Metrics**: unchanged, the whole batch.

Tube numbers mean the same tube every day (grid, memory/83), so a season per
tube is meaningful.

## Built as

- `period.tube_season`: per tube and clip, the event keys, from the runs' slim
  rows (`batch_runs(light=True)`), plus one `EventReview` and one `AddedEvent`
  query; no clip read whole. `gather_batch(..., tube=)` returns `tubes`,
  `tube`, `season`, and filters days and clips.
- `period_views`: filters events, added events and trips to the tube;
  `_season` (strip bars), `_next_open` (payload `next_open_url`),
  payload `next_day_url`, `tube`, `tube_label`.
- `period_review.html`: Tube select, season strip. `period_review.js`: U across
  days, Interactions disabled with a tube.
- Tests: `TubeSeasonTests` in `apps/pipelines/tests/test_period_review.py`.
