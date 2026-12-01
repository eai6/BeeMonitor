"""Reviewers' calls on detected interactions (memory/88).

A call says whether an interaction is real and, when it is, whether its start
and end were right: a reviewer who saw the insect arrive or leave at another
frame saves that frame (``true_start_frame`` / ``true_end_frame``). It is
review data only, as with events (memory/62): the detected interaction, its
counts and its duration never change. The Interactions CSV carries the call
beside the row, and the review page's metrics say how far off the ends were.

An interaction has one call, the team's (memory/74): any reviewer may make it,
change one someone else made, or take it back.
"""

from __future__ import annotations

from . import primitives

REASONS = ("not an interaction", "wrong tube or insect", "wrong track", "can't tell")


def interaction_key(row) -> str:
    """``relation|with|track_id|start_frame|end_frame`` for a saved interaction row."""
    row = primitives.normalize_interaction(row)
    return "|".join(str(row.get(k) if row.get(k) is not None else "")
                    for k in ("relation", "with", "track_id", "start_frame", "end_frame"))


def _split(key):
    relation, partner, track, start, end = (str(key).split("|") + [""] * 5)[:5]
    return relation, partner, track, _int(start), _int(end)


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def run_fps(run):
    """The clip's frame rate, from the GPU's result (a re-track keeps it)."""
    from .retrack.run import gpu_result

    try:
        return float(((gpu_result(run) or {}).get("summary_stats") or {}).get("video_fps") or 0) or None
    except (TypeError, ValueError, KeyError):
        return None


def interaction_rows(run):
    from .aggregate import analyzer_outputs

    return [r for k, o in analyzer_outputs(run) if k == "interactions"
            for r in (o.get("rows") or [])]


def _same_interaction(run):
    from .review import shared_job_runs

    return list(shared_job_runs([run], "interaction_reviews"))


# ── Calls ────────────────────────────────────────────────────────────────────

def set_vote(run, user, key, verdict, reason="", true_start=None, true_end=None, fps=None):
    """Make, change or (``verdict`` None) take back the interaction's call,
    whoever made it before. ``true_start`` / ``true_end``: the frames the
    reviewer says it really started or ended at (None: the detected one was
    right); only with accepted. Returns the stored call as a dict, or None.
    Raises ValueError on a bad request."""
    from .models import InteractionReview

    same = InteractionReview.objects.filter(run_id__in=_same_interaction(run), interaction_key=key)
    if verdict in (None, "", "none"):
        same.delete()
        return None
    if verdict not in InteractionReview.Verdict.values:
        raise ValueError("verdict must be accepted or rejected")
    reason = (reason or "").strip().lower()
    if reason and reason not in REASONS:
        raise ValueError("unknown reason")
    relation, partner, track, start, end = _split(key)
    if start is None or end is None:
        raise ValueError("not an interaction key")
    if verdict == "rejected":
        true_start = true_end = None
    else:
        reason = ""
        true_start, true_end = _frame(true_start), _frame(true_end)
        # The detected frame again means "right": store nothing.
        if true_start == start:
            true_start = None
        if true_end == end:
            true_end = None
        if (true_start if true_start is not None else start) > (true_end if true_end is not None else end):
            raise ValueError("the start must come before the end")
    same.exclude(run=run, user=user).delete()
    r, _ = InteractionReview.objects.update_or_create(
        run=run, interaction_key=key, user=user,
        defaults={"verdict": verdict, "reason": reason, "relation": relation,
                  "partner": partner, "track_id": track, "start_frame": start,
                  "end_frame": end, "true_start_frame": true_start,
                  "true_end_frame": true_end, "fps": fps or run_fps(run)})
    return _call(r, user)


def _frame(v):
    if v in (None, ""):
        return None
    f = _int(v)
    if f is None or f < 0:
        raise ValueError("a frame must be a whole number from 0")
    return f


def _call(r, user=None):
    uid = getattr(user, "pk", None) if user is not None else None
    return {"verdict": r.verdict, "reason": r.reason or "",
            "by": "you" if uid is not None and r.user_id == uid else r.user.username,
            "true_start": r.true_start_frame, "true_end": r.true_end_frame}


def _latest(run):
    """``{interaction_key: InteractionReview}``: the latest call on each."""
    from .models import InteractionReview

    out = {}
    for r in (InteractionReview.objects.filter(run=run).select_related("user")
              .order_by("updated_at", "pk")):
        out[r.interaction_key] = r
    return out


def current_calls(run, user=None):
    """``{interaction_key: call dict}`` (see ``_call``), "you" for ``user``."""
    if run is None:
        return {}
    return {k: _call(r, user) for k, r in _latest(run).items()}


def summaries(run):
    """``{interaction_key: {review, reviewed_by, review_notes, true_start_frame,
    true_end_frame}}``: what the CSV reads."""
    if run is None:
        return {}
    return {k: {"review": r.verdict, "reviewed_by": r.user.username,
                "review_notes": r.reason or "",
                "true_start_frame": r.true_start_frame, "true_end_frame": r.true_end_frame}
            for k, r in _latest(run).items()}


def summaries_for_job(job):
    from .review import run_for_job

    return summaries(run_for_job(job))


def review_columns(summaries_, key, row, fps):
    """The Interactions CSV's review columns for one row. A true start or end
    is the reviewer's frame when they fixed it, the detected one when they said
    it was right, blank when nobody called it or it was rejected."""
    s = summaries_.get(key) or {}
    out = {"review": s.get("review", ""), "reviewed_by": s.get("reviewed_by", ""),
           "review_notes": s.get("review_notes", ""),
           "true_start_clip_sec": "", "true_end_clip_sec": ""}
    if s.get("review") == "accepted":
        def sec(frame, detected_sec):
            if frame is None:
                return detected_sec
            return round(frame / float(fps), 3) if fps else ""
        out["true_start_clip_sec"] = sec(s.get("true_start_frame"), row.get("start_clip_sec", ""))
        out["true_end_clip_sec"] = sec(s.get("true_end_frame"), row.get("end_clip_sec", ""))
    return out


def counts(run, rows=None):
    """``{interactions, reviewed, accepted, rejected, start_fixed, end_fixed,
    added}`` over the run's current interactions."""
    from .models import AddedInteraction

    rows = interaction_rows(run) if rows is None else rows
    keys = {interaction_key(r) for r in rows}
    current = [r for k, r in _latest(run).items() if k in keys]
    return {"interactions": len(keys), "reviewed": len(current),
            "accepted": sum(r.verdict == "accepted" for r in current),
            "rejected": sum(r.verdict == "rejected" for r in current),
            "start_fixed": sum(r.true_start_frame is not None for r in current),
            "end_fixed": sum(r.true_end_frame is not None for r in current),
            "added": AddedInteraction.objects.filter(run=run).count()}


# ── Missed interactions ──────────────────────────────────────────────────────

class Duplicate(Exception):
    """A detected interaction of the same kind and partner overlaps the one
    being added; ``row`` is it."""

    def __init__(self, row):
        super().__init__("The system already has an interaction there.")
        self.row = row


def add_interaction(run, user, *, start_frame, end_frame, relation, partner, track_id="",
                    note="", fps=None, force=False):
    """Record an interaction the system missed. Raises ValueError on a bad
    request and Duplicate when a detected one of the same relation and partner
    overlaps it (unless ``force``)."""
    from .models import AddedInteraction

    if relation not in (primitives.IN_REFERENCE, primitives.NEAR):
        raise ValueError("relation must be in_reference or near")
    partner = str(partner or "").strip()
    if relation == primitives.IN_REFERENCE:
        partner = primitives.reference_id(partner) or ""
    if not partner:
        raise ValueError("pick the tube" if relation == primitives.IN_REFERENCE else "pick the other insect")
    start, end = _int(start_frame), _int(end_frame)
    if start is None or end is None or start < 0:
        raise ValueError("an interaction needs a start and an end")
    if end < start:
        raise ValueError("the end must come at or after the start")
    track_id = str(track_id or "").strip()[:32]
    if relation == primitives.NEAR and track_id == partner:
        raise ValueError("an insect can't be near itself")
    if not force:
        for raw in interaction_rows(run):
            r = primitives.normalize_interaction(raw)
            s, e = _int(r.get("start_frame")), _int(r.get("end_frame"))
            if (s is not None and e is not None and r.get("relation") == relation
                    and str(r.get("with")) == partner and s <= end and start <= e):
                raise Duplicate(r)
    return AddedInteraction.objects.create(
        run=run, user=user, start_frame=start, end_frame=end, relation=relation,
        partner=partner[:100], track_id=track_id, note=(note or "")[:200],
        fps=fps or run_fps(run))


def remove_added(run, user, pk):
    """Anyone who may review the run may take one back, whoever added it."""
    from .models import AddedInteraction
    from .review import can_review

    if not can_review(user, run):
        return False
    return AddedInteraction.objects.filter(run=run, pk=pk).delete()[0] > 0


def added_rows(run):
    """The run's added interactions as dicts the pages and CSVs read."""
    from .models import AddedInteraction

    if run is None:
        return []
    return [{"id": a.pk, "start_frame": a.start_frame, "end_frame": a.end_frame,
             "relation": a.relation, "with": a.partner, "track_id": a.track_id,
             "user": a.user.username, "user_id": a.user_id, "note": a.note}
            for a in AddedInteraction.objects.filter(run=run).select_related("user")]


def added_for_job(job):
    from .review import run_for_job

    return added_rows(run_for_job(job))


# ── Metrics (the review page, memory/88 §4) ─────────────────────────────────

def _quantile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 3)


def _pct(part, whole):
    return round(100.0 * part / whole, 1) if whole else None


def _summary(calls, added=0):
    accepted = [c for c in calls if c.verdict == "accepted"]
    rejected = len(calls) - len(accepted)
    out = {"called": len(calls), "accepted": len(accepted), "rejected": rejected,
           "added": added, "precision": _pct(len(accepted), len(calls)),
           # Found among the interactions confirmed or added as missed.
           "recall": _pct(len(accepted), len(accepted) + added)}
    errors = {"start": [], "end": [], "duration": []}
    right = {"start": 0, "end": 0, "both": 0}
    for c in accepted:
        fps = c.fps or 0
        ds = (c.true_start_frame - c.start_frame) if c.true_start_frame is not None else 0
        de = (c.true_end_frame - c.end_frame) if c.true_end_frame is not None else 0
        right["start"] += ds == 0
        right["end"] += de == 0
        right["both"] += ds == 0 and de == 0
        if fps:
            errors["start"].append(abs(ds) / fps)
            errors["end"].append(abs(de) / fps)
            errors["duration"].append(abs(de - ds) / fps)
    n = len(accepted)
    for k in ("start", "end", "both"):
        out[f"{k}_right"] = _pct(right[k], n)
    for k, xs in errors.items():
        out[f"{k}_median"] = _quantile(xs, 0.5)
        out[f"{k}_p90"] = _quantile(xs, 0.9)
    return out


def batch_metrics(batch_id):
    """The batch's interaction calls (its own, memory/84) as metrics: precision
    (real / called, %), the share with each end right (%), and the median and 90th
    percentile error of start, end and duration in seconds, for every
    interaction and by relation. Read from the calls alone, so it is cheap on
    any batch. None when nothing is called."""
    from .models import InteractionReview

    from .models import AddedInteraction

    calls = list(InteractionReview.objects.filter(run__batch_id=batch_id))
    added = list(AddedInteraction.objects.filter(run__batch_id=batch_id)
                 .values_list("relation", flat=True))
    if not calls and not added:
        return None
    out = {"all": _summary(calls, len(added))}
    for rel in (primitives.IN_REFERENCE, primitives.NEAR):
        out[rel] = _summary([c for c in calls if c.relation == rel], added.count(rel))
    return out


# ── Calls follow their interactions (memory/69) ─────────────────────────────

def move_votes(run, same_tracks=False):
    """After a recount or a re-track, move each call whose interaction is gone
    onto the current interaction of the same relation (and partner, unless the
    partner is another track that a re-track renumbered) that overlaps it most,
    at least half of the shorter one, when exactly one does. Calls saved on
    another run of the same GPU job are copied. ``{moved, gone}``."""
    from .models import InteractionReview
    from .review import shared_job_runs

    rows = {interaction_key(r): primitives.normalize_interaction(r) for r in interaction_rows(run)}
    owners = shared_job_runs([run], "interaction_reviews")
    moved = gone = 0
    for v in InteractionReview.objects.filter(run_id__in=list(owners)):
        if owners[v.run_id].pk != run.pk or v.interaction_key in rows:
            continue
        hit = _match(v, rows, same_tracks)
        if hit is None:
            gone += 1
            continue
        key, row = hit
        fields = {"interaction_key": key, "track_id": str(row.get("track_id") or ""),
                  "partner": str(row.get("with") if row.get("with") is not None else ""),
                  "start_frame": _int(row.get("start_frame")),
                  "end_frame": _int(row.get("end_frame"))}
        taken = InteractionReview.objects.filter(run=run, interaction_key=key, user_id=v.user_id)
        if v.run_id == run.pk:
            if taken.exclude(pk=v.pk).exists():
                continue
            InteractionReview.objects.filter(pk=v.pk).update(**fields)
        elif not taken.exists():
            InteractionReview.objects.create(
                run=run, relation=v.relation, user_id=v.user_id, verdict=v.verdict,
                reason=v.reason, true_start_frame=v.true_start_frame,
                true_end_frame=v.true_end_frame, fps=v.fps, **fields)
        moved += 1
    return {"moved": moved, "gone": gone}


def _match(v, rows, same_tracks):
    if v.start_frame is None or v.end_frame is None:
        return None
    near = v.relation == primitives.NEAR
    hits = []
    for key, r in rows.items():
        if r.get("relation") != v.relation:
            continue
        if not (near and not same_tracks) and str(r.get("with")) != str(v.partner):
            continue
        s, e = _int(r.get("start_frame")), _int(r.get("end_frame"))
        if s is None or e is None:
            continue
        overlap = min(e, v.end_frame) - max(s, v.start_frame) + 1
        shorter = min(e - s, v.end_frame - v.start_frame) + 1
        if overlap > 0 and overlap * 2 >= shorter:
            hits.append((key, r))
    if same_tracks:
        own = [h for h in hits if str(h[1].get("track_id")) == str(v.track_id)]
        if len(own) == 1:
            return own[0]
    return hits[0] if len(hits) == 1 else None
