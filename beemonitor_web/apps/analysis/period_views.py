"""Period review: every event of a device or site over hours or days, and the
trips in it (memory/62 §4, §4b). The logic is ``apps.pipelines.period``."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from urllib.parse import quote

from django.contrib.auth.mixins import LoginRequiredMixin
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.urls import reverse
from django.views import View

from apps.pipelines import period
from apps.pipelines import review as event_review

from .models import Job


def _batch_places(videos, batch_id):
    """The units and sites of a batch's clips, most clips first: a clip's place
    is its unit, else its site, else "No unit or site" (``unplaced=1``)."""
    places = {}
    for v in videos:
        if v.device_id:
            key, label = f"device={v.device_id}", v.device.name
        elif v.site_id:
            key, label = f"site_id={v.site_id}", v.site.name
        else:
            key, label = "unplaced=1", "No unit or site"
        place = places.setdefault(key, {"label": label, "clips": 0, "device": v.device,
                                        "site": None if v.device_id else v.site,
                                        "url": f"?batch={batch_id}&{key}"})
        place["clips"] += 1
    return sorted(places.values(), key=lambda p: -p["clips"])


def _place(request):
    """``(device, site, start, end, notes)`` from the request, or Http404.

    ``batch=<uuid>`` fills in what's missing: the batch's one device (or one
    site) and its clips' time range. A batch's clips with no unit and no site
    (``unplaced=1``, or the batch has no other) give neither: ``(None, None)``."""
    from apps.devices.models import Device
    from apps.pipelines.aggregate import batch_video_ids
    from apps.videos.models import Site, Video

    g = request.GET
    device = site = None
    start, end = period.parse_local(g.get("from")), period.parse_local(g.get("to"))
    if g.get("batch"):
        try:
            batch = uuid.UUID(g["batch"])
        except ValueError:
            raise Http404("No such batch.")
        # Its clips from the runs' steps: never every run's results (memory/84).
        vids = [v for v in batch_video_ids(batch) if v]
        videos = list(Video.objects.filter(pk__in=vids).select_related("device", "site"))
        if not videos:
            raise Http404("No such batch.")
        devices = {v.device_id for v in videos}
        sites = {v.site_id for v in videos}
        if g.get("unplaced"):
            pass
        elif len(devices) == 1 and None not in devices:
            device = videos[0].device
        elif len(sites) == 1 and None not in sites:
            site = videos[0].site
        # The range of the place asked for: a batch can mix units from years
        # apart, and its first week may hold none of this one's clips.
        if g.get("device") or g.get("site_id"):
            here = [v for v in videos if str(v.device_id) == g.get("device")
                    or str(v.site_id) == g.get("site_id")]
            videos = here or videos
        elif g.get("unplaced"):
            videos = [v for v in videos if not v.device_id and not v.site_id] or videos
        starts = [s for s in (period.local_start(v) for v in videos) if s]
        if starts and not start:
            start = min(starts).replace(minute=0, second=0, microsecond=0)
        if starts and not end:
            last = max((period.local_start(v) + timedelta(seconds=float(v.duration_seconds or 0)))
                       for v in videos if period.local_start(v))
            end = last.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    if g.get("device"):
        device = get_object_or_404(Device, pk=g["device"])
    elif g.get("site_id"):
        site = get_object_or_404(Site, pk=g["site_id"])
    if device is None and site is None and g.get("batch") and not g.get("unplaced"):
        places = _batch_places(videos, g["batch"])
        device, site = places[0]["device"], places[0]["site"]
    if device is None and site is None and not g.get("batch"):
        raise Http404("Pick a device or a site.")
    if start is None:
        start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    if end is None or end <= start:
        end = start + timedelta(days=1)
    return device, site, start, end


def _gather(request):
    device, site, start, end = _place(request)
    # Opened from a batch: its clips show (and take votes on) the batch's runs.
    if request.GET.get("batch") and not request.GET.get("from") and not request.GET.get("to"):
        try:
            day = datetime.strptime(request.GET.get("day") or "", "%Y-%m-%d").date()
        except ValueError:
            day = None
        data = period.gather_batch(request.user, request.GET["batch"], device=device, site=site,
                                   day=day, tube=request.GET.get("tube") or None)
    else:
        prefer = period.batch_runs(request.GET["batch"]) if request.GET.get("batch") else None
        data = period.gather(request.user, device=device, site=site, start=start, end=end,
                             prefer=prefer)
    if not data["clips"] and not data["skipped"]:
        # Nothing the user can see here: not a page about someone else's unit.
        from apps.devices.models import Device
        if device is not None and not Device.accessible(request.user).filter(pk=device.pk).exists():
            raise Http404("No such device.")
        if site is not None and site.user_id != request.user.pk:
            raise Http404("No such site.")
        if device is None and site is None:
            raise Http404("No such batch.")
    data.update(device=device, site=site)
    return data


def _trip_votes(runs, user):
    """``{(run pk, exit key): {"mine": {...} or None, "accepted", "rejected"}}``.
    ``mine`` is the trip's call, the latest whoever made it (memory/74): any
    reviewer may change it; ``by`` says who."""
    out, when = {}, {}
    for t in event_review.trip_reviews_for(runs):
        k = (t.own_run.pk, t.exit_key, t.entry_key)
        s = out.setdefault(k, {"mine": None, "accepted": 0, "rejected": 0})
        s[t.verdict] += 1
        if k not in when or t.updated_at > when[k]:
            when[k] = t.updated_at
            s["mine"] = {"verdict": t.verdict, "entry_key": t.entry_key, "reason": t.reason,
                         "trip_type": t.trip_type,
                         "by": "you" if t.user_id == user.pk else t.user.username}
    return out


# A batch this big has its metrics worked out in the background (batchstats).
BIG_BATCH = 500


def _metrics(batch_id, user):
    """The batch's review metrics (memory/84): ``{summary, current, actions,
    choices, can_share}``, its own reviews only. A big batch's from the totals
    worked out in the background; a small one's now."""
    from apps.pipelines import batches, batchstats, runsummary, sharing
    from apps.pipelines.models import PipelineRun

    actions = batches.review_actions(batch_id)
    counted = None if len(actions) == len(batches.ACTIONS) else actions
    finished = PipelineRun.objects.filter(batch_id=batch_id, status=PipelineRun.Status.COMPLETED)
    first = finished.select_related("pipeline").only("pk", "pipeline").first()
    if first is None:
        return None
    if finished.count() > BIG_BATCH:
        stats, current = batchstats.stored(batch_id, first.pipeline, counted)
        summary = (stats or {}).get("review_summary")
    else:
        runs = runsummary.use_slim(list(finished.defer("context")))
        summary = event_review.batch_review_summary(
            runs, event_review.batch_review_counts(runs, counted), counted)
        current = True
    from apps.pipelines import interaction_review

    return {"summary": summary, "current": current, "actions": actions,
            "interactions": interaction_review.batch_metrics(batch_id),
            "choices": [("exit", "Exits"), ("enter", "Entries"), ("stay", "Stays")],
            "can_share": sharing.owns_batch(user, batch_id)}


# The season strip's tallest bar, in px.
SEASON_BAR_PX = 80


def _season(season, here, day):
    """The season strip (memory/91): a bar per day of the place, its height
    the tube's events that day, the called share shaded; days with events
    link to themselves. Plus the season's totals."""
    top = max((d["events"] for d in season), default=0) or 1
    bars = []
    for d in season:
        n = d["events"]
        bars.append({**d, "url": f"{here}&day={d['date'].isoformat()}" if n else "",
                     "on": d["date"] == day,
                     "height": max(3, round(SEASON_BAR_PX * n / top)) if n else 2,
                     "called_pct": round(100 * d["called"] / n) if n else 0})
    with_events = [d for d in season if d["events"]]
    return {"bars": bars, "events": sum(d["events"] for d in season),
            "called": sum(d["called"] for d in season), "days": len(with_events),
            "first": with_events[0]["date"] if with_events else None,
            "last": with_events[-1]["date"] if with_events else None}


def _next_open(days, day):
    """The URL of the next day after ``day`` with a tube event nobody has
    called, round to the first; "" with none."""
    at = next((i for i, d in enumerate(days) if d["date"] == day), -1)
    for step in range(1, len(days)):
        d = days[(at + step) % len(days)]
        if d["called"] < d["events"]:
            return d["url"]
    return ""


class PeriodReviewView(LoginRequiredMixin, View):
    def get(self, request):
        from apps.pipelines import review as event_review
        from apps.pipelines.retrack.run import tracks_version

        data = _gather(request)
        tube = data.get("tube")
        clips_json, pairs, hops = [], [], {}
        for ci, c in period.whole_clips(data):
            evs = period.clip_events(c, request.user)
            hops[ci] = period.hops_of(c["run"])
            added = period.added_events(c, event_review.added_rows(c["run"]))
            if tube:
                # One tube over the season (memory/91): its events and trips only.
                evs = [e for e in evs if e["reference"] == tube]
                added = [a for a in added if a["reference"] == tube]
            # The trips to review are those of the events people stand by: not
            # the rejected, and the added (memory/79).
            pairs += [(ci, e) for e in evs if e.get("mine") != "rejected"]
            pairs += [(ci, a) for a in added]
            job, run_q = c["job"], f"?run={c['run'].pk}"
            clips_json.append({
                "job": job.pk, "run": str(c["run"].pk), "title": c["video"].title, "offset": c["offset"],
                "duration": c["duration"], "fps": c["fps"],
                "start": c["start"].isoformat(timespec="seconds"),
                "can_review": c["can_review"], "reviewed": bool(c.get("reviewed")),
                "reviewed_url": reverse("analysis:clip_reviewed", args=[job.pk]) + run_q,
                "overlay_url": (reverse("analysis:track_overlay", args=[job.pk]) + run_q
                                + "&v=" + tracks_version(c["run"])),
                "stream_url": reverse("analysis:period_stream", args=[job.pk]),
                # The run is named so votes land on the run shown here.
                "review_url": reverse("analysis:event_review", args=[job.pk]) + run_q,
                "ireview_url": reverse("analysis:interaction_review", args=[job.pk]) + run_q,
                # Interactions to call (memory/88), one at a time like events.
                # They name no tube, so a tube's review has none.
                "interactions": [] if tube else period.clip_interactions(c, request.user),
                "add_url": reverse("analysis:add_missed_event", args=[job.pk]) + run_q,
                # Events reviewers added as missed (memory/62 §3b), placed on
                # the period's axis like the detected ones.
                "added": added,
                "crops_url": reverse("analysis:track_crops", args=[job.pk, 0]) + run_q,
                "results_url": reverse("analysis:results", args=[job.pk]) + run_q,
                "events": evs,
            })
        votes = _trip_votes([c["run"] for c in data["clips"]], request.user)
        rules = period.trip_rules(data["clips"][0]["run"].pipeline) if data["clips"] else None
        trips = []
        for t in period.suggest_trips(pairs, rules):
            (eci, ee), (nci, ne) = t["exit"], t["entry"]
            run_pk = data["clips"][eci]["run"].pk
            v = (votes.get((run_pk, ee["key"], ne["key"]))
                 or votes.get((run_pk, ee["key"], "")) or {})
            trips.append({
                "exit": {"clip": eci, "key": ee["key"]},
                "entry": {"clip": nci, "key": ne["key"]},
                "reference": ee["reference"], "gap_sec": t["gap_sec"],
                "same_marker": t["same_marker"], "mine": v.get("mine"),
                "accepted": v.get("accepted", 0), "rejected": v.get("rejected", 0),
                "t": ee["t"],
                "auto_type": period.auto_trip_type(ee["key"], ne["key"], hops[eci], hops[nci]),
                "type_reason": period.hop_text(ee["key"], ne["key"], hops[eci], hops[nci]),
                "type_set": (v.get("mine") or {}).get("trip_type", "")})
        span = (data["end"] - data["start"]).total_seconds()
        payload = {"start": data["start"].isoformat(timespec="seconds"), "span": span,
                   "clips": clips_json, "trips": trips,
                   "trip_url": reverse("analysis:trip_review"),
                   "tube": tube or "", "tube_label": period.tube_label(tube) if tube else ""}
        query = request.GET.copy()
        # Opened from a batch: name it and link back (memory/64), and offer its
        # other units and sites.
        batch, places, days, metrics, tubes, season, all_tubes = None, [], [], None, [], None, ""
        if request.GET.get("batch"):
            from apps.pipelines import batches
            from apps.pipelines.aggregate import batch_video_ids
            from apps.pipelines.models import PipelineRun
            from apps.videos.models import Video
            first = (PipelineRun.objects.filter(batch_id=request.GET["batch"])
                     .select_related("pipeline").first())
            if first is not None:
                batch = {"name": batches.title(first.batch_id, first.pipeline), "id": first.batch_id,
                         "url": reverse("pipelines:batch_detail", args=[first.batch_id])}
                places = _batch_places(
                    Video.objects.filter(pk__in=batch_video_ids(first.batch_id))
                    .select_related("device", "site"), first.batch_id)
                for place in places:
                    place["on"] = (place["device"] == data["device"]
                                   and place["site"] == (None if data["device"] else data["site"]))
                here = next((p["url"] for p in places if p["on"]), "")
                # A tube's season (memory/91): the place's tubes, and the tube
                # picked stays on as the days change.
                tubes = [{**t, "url": f"{here}&tube={quote(t['reference'])}",
                          "on": t["reference"] == tube} for t in data.get("tubes") or []]
                all_tubes = here
                if tube:
                    here = f"{here}&tube={quote(tube)}"
                # One day at a time (memory/84): the place's days, to step through.
                for d in data.get("days") or []:
                    d["url"] = f"{here}&day={d['date'].isoformat()}"
                    d["on"] = d["date"] == data.get("day")
                days = data.get("days") or []
                if tube:
                    season = _season(data["season"], here, data.get("day"))
                    payload["next_open_url"] = _next_open(days, data.get("day"))
                metrics = _metrics(first.batch_id, request.user)
        on = next((i for i, d in enumerate(days) if d["on"]), None)
        if on is not None and on + 1 < len(days):
            payload["next_day_url"] = days[on + 1]["url"]
        return render(request, "analysis/period_review.html", {
            "batch": batch, "places": places, "days": days, "metrics": metrics,
            "tubes": tubes, "tube": tube, "all_tubes_url": all_tubes, "tube_label": payload["tube_label"], "season": season,
            "day": data.get("day"),
            "previous_day": days[on - 1] if on else None,
            "next_day": days[on + 1] if on is not None and on + 1 < len(days) else None,
            "data": data, "payload": payload,
            "any_review": any(c["can_review"] for c in data["clips"]),
        })


class PeriodStreamView(LoginRequiredMixin, View):
    """The raw clip for a job the user may open — invited batch members too,
    whom the Videos page's stream link doesn't admit."""

    def get(self, request, pk):
        from apps.videos.views import stream_redirect

        from .views import clip_access

        job = get_object_or_404(Job.objects.for_viewer(request.user).filter(
            clip_access(request.user)).select_related("video"), pk=pk)
        return stream_redirect(job.video)


class TripReviewView(LoginRequiredMixin, View):
    """Record, change or take back one reviewer's call on a suggested trip.

    JSON ``{exit_job, exit_key, entry_job|null, entry_key, verdict, reason,
    relinked, trip_type}``, or ``{exit_job, exit_key, entry_key, set_type: true,
    trip_type}`` to change only a called trip's type. Only reviewers of the exit's run; the entry must be a clip
    they can see."""

    def post(self, request):
        from .views import clip_access

        try:
            body = json.loads(request.body or b"{}")
            exit_job = get_object_or_404(Job, pk=int(body["exit_job"]))
        except (KeyError, ValueError, TypeError):
            return JsonResponse({"ok": False, "error": "exit_job is required"}, status=400)
        exit_run = event_review.run_for_review(exit_job, body.get("exit_run"))
        if exit_run is None or not event_review.can_review(request.user, exit_run):
            raise Http404("You can't review this clip.")
        entry_run = None
        if body.get("entry_job"):
            entry_job = Job.objects.filter(clip_access(request.user), pk=body["entry_job"]).first()
            entry_run = (event_review.run_for_review(entry_job, body.get("entry_run"))
                         if entry_job else None)
            if entry_run is None:
                raise Http404("No such entry.")
        try:
            if body.get("set_type") or "note" in body:
                keys = (exit_run, str(body.get("exit_key", "")), str(body.get("entry_key") or ""))
                if body.get("set_type"):
                    period.set_trip_type(*keys, body.get("trip_type") or "")
                if "note" in body:
                    period.set_trip_note(*keys, body.get("note"))
                return JsonResponse({"ok": True})
            verdict = period.set_trip_vote(
                request.user, exit_run, str(body.get("exit_key", "")), entry_run,
                str(body.get("entry_key") or ""), body.get("verdict"), body.get("reason", ""),
                bool(body.get("relinked")), bool(body.get("before_review", True)),
                body.get("trip_type"))
        except ValueError as e:
            return JsonResponse({"ok": False, "error": str(e)}, status=400)
        return JsonResponse({"ok": True, "verdict": verdict})


