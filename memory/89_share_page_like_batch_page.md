# 89 — The share page, like the batch page

**Status:** go-ahead 2026-12-03 ("build it"), proposed defaults taken. Design canvas:
https://claude.ai/artifact/GG8jYDi4ANDaYMJPJt5Rt1

> Write under any **Feedback:** line. *Proposed* means a starting point, not a decision.

## What the user asked (2026-12-03)
> "why is the share page this different. I should just be like the batch page."

## Why it's different (audit)
- The share page (`public_views.public_batch`, `batch_public.html`, memory/47, 2026-10-08) was
  written as its own page when batches were mostly interaction studies: three tiles (clips
  analysed, bee–reference interactions, total contact time), a **Contact time by reference**
  table, CSV buttons, and a clip list with Tracks / Contact / Length.
- The batch page has moved on since (memory/60, 65, 72, 73, 83, 84): Outcome card with
  References and tubes, Insect groups, a clip table with **Tracks / Events / Interactions /
  Reviewed / Length / GPU time**, the shared filter, "Download batch data". It removed analyzer
  panels on purpose ("reports what was measured; the CSVs carry it out").
- So an events batch (Ground nesting foraging trip) shows its events nowhere on the share
  page, and contact time instead, which is not what the batch page says.
- They share only `_clip_filter.html` (with `public=True`) and `_clip_viewer.html`.

## The plan
Build the share page from the batch page's own parts, read-only, so the two can't drift again.
1. **Header:** batch name; "<pipeline> pipeline · N clips · recorded <dates>"; units by name,
   no links; location only when the owner shared locations (as now).
2. **Outcome card** (the batch page's, moved to a partial): completed / didn't finish, the bar,
   References, tubes placed. No GPU time, no "spent on failures".
3. ~~Insect groups~~ — **removed by the user on the canvas** (2026-12-03): not on the share page.
4. **Clip table** (the batch page's `_clip_rows.html`, given the share token): Tracks, Events,
   Interactions, Reviewed, Length. No GPU time, no select boxes, no re-run.
   The row opens the clip in the inline player with its tracks, as now (*proposed*).
5. **Downloads:** the batch page's "Download batch data" buttons, pointing at the share's CSVs.
6. **Gone:** the three tiles and the Contact time by reference table (the batch page has
   neither; contact time stays in the Interactions CSV).

Still left out, as memory/47: GPU time, error text and failure causes, re-run, Add clips,
rename, Share / People panels, links into the signed-in app, review controls, locations
unless shared.

## Open questions
1. Clip row: inline player with tracks (now), or a read-only clip page like the signed-in one
   (events list, tables, player)? *Proposed:* inline player now, clip page later.
2. Show the **Reviewed** column (progress only, no reviewer names)? *Proposed:* yes.
3. Drop **Contact time by reference** entirely? *Proposed:* yes, as the batch page has none.

## Built (2026-12-03)
- `public_views.public_batch` now reads what `batch_detail` reads: `aggregate.batch_rows` (with the
  batch's counted review actions), `listing.rows` for tube layouts, `batchstats.totals(..., can_share=False)`
  for downloads and references, `tube_views.summary` (sites dropped unless locations are shared).
- `_batch_outcome.html`: the batch page's Outcome card, included by both; `public` hides GPU time.
- `_clip_rows.html` takes `token` + `share`: links under the share link, thumbnail/time open the
  inline player (a click on the row too), no GPU column, select boxes or error text; failed reads
  "didn't finish". `public_row_attrs`: no file name, reviewers, run/video ids, or site unless shared.
- `_clip_filter.html` with `public`: the batch page's sort and minimums (contact-time ones gone).
- Gone: the three tiles, Contact time by reference, `sharing.contact_by_reference`.
- Tests: `test_batch_share.test_it_is_the_batch_page_read_only`.

## The clip page under the link (2026-12-03, user: "I want them to get here")
- `/s/<token>/clips/<job>/` (`public_views.public_clip`): the signed-in clip page, read-only, from
  `analysis.views.results_context(request, job, run, ctx, share=...)`, which `JobResultsView` uses
  too. Left out: voting, Add missed, Mark clip reviewed, Fix tube positions, rendering and the
  rendered video, GPU time, crops, regrouping. Prev/next: `batches.neighbours(run, share)`.
- `/s/<token>/clips/<job>/<kind>.csv`: `analysis.views.clip_csv_response` (the clip page's CSV
  view uses it too), without site/location columns unless shared.
- The share batch page's rows open this page (the inline player is gone from it).
- **Reviewer names are fine on the share link** (user, 2026-12-03): calls' `by`, `reviewed_by`
  columns and added-by names stay in what the link serves.
