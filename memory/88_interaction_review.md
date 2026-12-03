# 88 — Reviewing interactions

**Status:** built (2026-11-30), not pushed. Clip page, review page (Interactions mode), CSVs, metrics. Design canvas: https://claude.ai/artifact/SGUJhZFaVJS6usj7iRt2PW (boards "Clip page: calling interactions in the player", "Review page: a day's interactions and their metrics").

> Write under any **Feedback:** line. *Proposed* means a starting point, not a decision.

## What the user asked (2026-11-30)
> "I need a way to review interaction data as well. I want to be able to vote on
> interactions. I should be able to vote whether its start and end are correct
> or something."

## What exists (audit)
- **Interactions** are computed, not stored (`primitives.interactions_from_episodes` /
  `_from_proximity`, read through `executors.primitives_for_job(job, "interactions")`).
  A row: `start_frame, end_frame, duration_sec` (detected frames held, not end − start),
  `track_id, with, relation` (`in_reference` | `near`), `min_distance_bl`.
- **The player** gets them as `[start, end, track, with, relation, min_bl]`
  (`views.py` overlay data, ~l.2196) and draws them (Interactions layer). No key, no
  call, no review controls; the side panel lists only "Events near now".
- **Event review** is the model to copy:
  - `EventReview` (run, `event_key`, copied fields, user, verdict, reason), one call per
    event shared by every reviewer (`review.set_event_vote`, memory/74);
  - `EventReviewView` POST `{event_key, verdict, reason}`;
  - Yes / No buttons in "Events near now" (`_track_overlay.html` `renderNear`), progress
    "N of M events reviewed", Mark clip reviewed requires every event called;
  - votes follow events after recounts and re-tracks (`retrack/votes.py`, memory/69);
  - the review page (memory/84) lists a day's events with Yes / No and holds the metrics.
  - Events CSV carries `review, reviewed_by, review_notes`.

## The plan

### 1. What a call on an interaction says
One call per interaction, the team's (as events, memory/74):
- **Real?** Yes / No. No takes a reason: *not an interaction*, *wrong tube / partner*,
  *wrong track*, *can't tell*.
- **Start** and **End**, when it's real, each **Right** or **Fix**. *Fix* pauses on the
  playhead and saves that frame as the true start (or end): "Set start here". So a call
  records how far off each end was, in frames, not just that it was off.
- *Proposed:* both ends default to Right when a reviewer presses Yes, so a correct
  interaction is one click, like an event.

### 2. Where you review
- **Clip page player:** a second list under "Events near now": **Interactions near now**
  (the spells overlapping the 5 s around the playhead), each with Yes / No, and when Yes,
  Start ✓ / ⟲ set here and End ✓ / ⟲ set here. Clicking the row seeks to its start;
  the start/end times are clickable to jump to each end.
- **Keys:** `I` jumps to the next uncalled interaction's start, `[` / `]` set start / end
  at the playhead on the selected one (*proposed*).
- **Review page (memory/84):** the day's interactions listed beside its events, same
  controls (no playhead there: Fix links to the clip at that interaction).
- **Mark clip reviewed** (existing button) also requires every interaction called. No new
  "reviewed" button.

### 3. Storage
`InteractionReview`: run, `interaction_key` (`relation|with|track_id|start_frame|end_frame`),
copied relation / with / track / start / end, user, verdict, reason,
`true_start_frame`, `true_end_frame` (null = Right). Unique (run, key, user), shared calls
across `shared_job_runs`, like `EventReview`.
Votes follow re-tracks: matched to the interaction of the same relation and partner that
overlaps it most (≥ 50 % overlap), when exactly one does (extends `retrack/votes.py`).

### 4. What it gives you
- **Interactions CSV** adds `review, reviewed_by, review_notes, true_start_clip_sec,
  true_end_clip_sec`.
- **Metrics (review page panel only):** precision (real / called); for real ones, the
  share with start right and end right, and the median and 90th-percentile error of
  start, end and duration in seconds. Split by relation (in reference / near).
- Later (not now): missed interactions, i.e. an "interaction" choice in the existing
  **+ Add missed event** dialog, not a new button.

## Decisions (user, 2026-11-30)
- Corrected starts/ends are **review data only**: never change counts, durations or batch totals.
- **Drag on a timeline** as well as Set here.
- Defaults taken without asking: near interactions reviewed too (same controls); Mark clip
  reviewed unchanged (interactions don't block it); missed interactions later.

## Built
- `InteractionReview` (migration 0032): key, copied relation/partner/track/start/end, verdict,
  reason, `true_start_frame`/`true_end_frame` (null = Right), `fps` (so metrics need no run reads).
- `apps/pipelines/interaction_review.py`: `interaction_key`, `set_vote` (one shared call,
  detected frame again = Right), `current_calls`, `summaries`, `review_columns`, `counts`,
  `batch_metrics`, `move_votes` (≥50 % overlap, same relation/partner; called from
  `retrack/votes.move_votes`).
- `InteractionReviewView` POST `/analysis/<job>/interactions/review`.
- Overlay rows gain `[6]` key and `[7]` call; `render_spec` trims to 6 (the GPU renderer unpacks 6).
- Interactions CSV (clip and batch) gains review, reviewed_by, review_notes,
  true_start_clip_sec, true_end_clip_sec (true = detected when called Right).
- Player: "Interactions near now" with Yes/No, reasons, Start/End Right / Set here; a close-up
  strip with drag handles (← → on a focused handle = one frame); keys I, [, ].
- Review page: Interactions review card (all / in a tube / near), and a third mode,
  **Interactions**, beside Events and Trips: one at a time, Play ±1 s, Yes/No (Y/N), reasons,
  Start/End Right / Set here, the same drag strip, Previous/Next/Next unreviewed (U), keys [ ].
  Payload: `period.clip_interactions` → each clip's `interactions` + `ireview_url`.
- **Missed interactions** (2026-11-30, asked): the Add missed dialog (clip page) has an
  "interaction" choice: insect, with a tube or another insect, From (Start here) and Until
  (End here). `AddedInteraction` (migration 0033), kept apart from `AddedEvent` so event
  metrics never see it. Same endpoint with `kind: "interaction"`; a detected one of the same
  relation and partner overlapping it asks first (409 duplicate, `force`). Shown dashed under
  Interactions near now with Remove; Interactions CSV rows with review = added; metrics card
  gains Recall = real / (real + added). Not on the review page's own add form (events only).
- **Interactions-only pipelines** (2026-12-01, user couldn't vote): the clip page gated every
  review control on an Events step, and the review page took only runs with one. Now
  `can_review_interactions` (clip page) and runs with events OR interactions (period.py);
  Add missed offers only what the pipeline has (`data-add-kinds`); Mark clip reviewed stays
  events-only; the review page opens on Interactions when a day has no events.
- **Strip spans the whole clip** (2026-12-01, asked): bar widths in proportion to the clip.
- **Interactions added to a pipeline after it ran** (2026-12-02, user saw "No Interactions step"
  on an events batch): runs keep their own copy of the steps, and Update this batch only
  refreshed steps a run already had. `regroup.applied_steps` now also adds an Events or
  Interactions step the pipeline gained (`GAINED`), when everything it reads is in the run.
- Tests: `apps/pipelines/tests/test_interaction_review.py`; a jsdom drive of the player.

## Open questions (were)
1. Is "Right / Fix (set here)" what you meant by start and end correct, or is a plain
   ✓ / ✗ per end enough (faster, but no size of the error)?
2. Review `near` (insect–insect) interactions too, or only in-reference ones?
3. Should Mark clip reviewed require interactions called, or keep them separate?
4. Missed interactions now or later?
