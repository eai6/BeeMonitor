"""Re-track one run's clip on the web and point the run at the new tracks
(memory/69).

The GPU's own result is never changed: one GPU result can serve several
batches. The new tracking table, crop votes and crop index are written beside
it under ``retrack/<run>/`` and the run's copy of the result points to them;
``gpu_result`` keeps the GPU's, which every later re-track starts from. Pages
that read a clip through its job get the run's view with ``effective_result``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import tempfile

logger = logging.getLogger(__name__)

# A crop goes to the new track whose box overlaps its old one at least this much.
CROP_IOU = 0.5


class NotReplayable(Exception):
    """The clip can't be re-tracked on the web (it needs the GPU once)."""


def _job(run):
    from apps.analysis.models import Job

    from ..aggregate import run_job_id

    job_id = run_job_id(run)
    return Job.objects.filter(pk=job_id).select_related("video").first() if job_id else None


def tracking_outputs(run):
    """Step ids of the run's outputs that carry the tracking result."""
    return [sid for sid, out in (run.context or {}).items()
            if isinstance(out, dict) and isinstance(out.get("result"), dict)
            and (out["result"].get("tracking_csv_path") or out.get("gpu_result"))]


def gpu_result(run):
    """The GPU's own result for the run's clip (before any re-track)."""
    for sid in tracking_outputs(run):
        out = run.context[sid]
        return dict(out.get("gpu_result") or out["result"])
    return None


def mot_step(run):
    for s in run.steps or []:
        if s.get("block_type") == "track.mot":
            return s
    return None


# The lost-track rules behind "Follows its speed" and "stays at that tube":
# 2 = the heading cone and the nearest tube (memory/72). Tracks made with
# either setting on under older rules differ from today's though the settings
# read the same, so the rules are part of the settings compared.
LOST_RULES = 2


def versioned(params):
    """``params`` with the lost-track rules they run under, when they matter."""
    if params.get("lost_search") == "speed" or params.get("stay_in_reference"):
        return {**params, "lost_rules": LOST_RULES}
    return params


# The GPU has tracked under LOST_RULES since image 08993f3: its first instance
# came up 2026-11-01 19:19 UTC, so a job created after 20:00 UTC ran on it.
# Results from 81 on also say so (summary_stats "lost_rules"); jobs before
# either are taken as older rules, and re-tracked once (memory/81).
GPU_RULES_SINCE = "2026-11-01T20:00:00+00:00"
_first_job_on_rules = []


def _first_job_id_on_rules():
    """The first Job id created after GPU_RULES_SINCE (ids only grow), looked
    up once a process: the batch page asks this of every clip."""
    if not _first_job_on_rules:
        from django.utils.dateparse import parse_datetime

        from apps.analysis.models import Job

        first = (Job.objects.filter(created_at__gte=parse_datetime(GPU_RULES_SINCE))
                 .order_by("pk").values_list("pk", flat=True).first())
        if first is None:
            return None             # nothing since: ask again next time
        _first_job_on_rules.append(first)
    return _first_job_on_rules[0]


def gpu_lost_rules(run):
    """The lost-track rules the run's GPU tracks were made under, or None
    when older than LOST_RULES."""
    stats = (gpu_result(run) or {}).get("summary_stats") or {}
    if stats.get("lost_rules") is not None:
        return stats["lost_rules"]
    first = _first_job_id_on_rules()
    job_id = getattr(run, "gpu_job_id", None)
    if job_id is None:
        from ..aggregate import run_job_id
        job_id = run_job_id(run)
    if first is not None and job_id is not None and int(job_id) >= first:
        return LOST_RULES
    return None


def settings_of(run):
    """The BeeTracker settings the run's MOT node asks for now. With "stays at
    that tube" on, the tubes it tracks against are part of them (``tubes``):
    a day whose tubes were fixed, or detected, is tracked again (memory/82)."""
    from .. import executors
    from .replay import tracker_params

    step = mot_step(run)
    params = versioned(tracker_params(executors.tracker_settings((step or {}).get("config") or {})))
    if params.get("stay_in_reference"):
        params["tubes"] = tubes_now(run)
    return params


def tubes_key(roi):
    """A short fingerprint of a reference's tube boxes, or None with no tubes."""
    from .. import ops

    boxes = sorted([round(float(v), 4) for v in r["box"]] for r in ops.roi_references(roi))
    return hashlib.sha1(json.dumps(boxes).encode()).hexdigest()[:12] if boxes else None


def tubes_now(run):
    """The fingerprint of the tubes the run's Events step counts against (the
    ones a re-track keeps a lost track at, ``_reference_boxes``)."""
    from .. import executors

    steps = run.steps or []
    for i, step in enumerate(steps):
        if step.get("block_type") == "analyze.events":
            return tubes_key(executors.find_reference(steps, i, run.context or {}, run))
    return None


def _gpu_tubes(run):
    """The fingerprint of the tubes the GPU job was sent (its ``nest_layout``)."""
    job = _job(run)
    return tubes_key({"nest_layout": ((job.config or {}) if job else {}).get("nest_layout")})


# Where "Update this batch" keeps the MOT settings the GPU tracked with, when
# it changes the run's MOT node (regroup.applied_steps).
GPU_MOT_KEY = "_gpu_mot"
# The MOT settings the web can change by re-tracking (BeeTrack's time windows).
REPLAYABLE = ("beetrack_max_age_seconds", "beetrack_min_hits_seconds",
              # What is tracked of the saved detections (memory/86).
              "beetrack_min_confidence",
              # How a lost track searches (memory/71).
              "beetrack_lost_search", "beetrack_stay_in_reference",
              "beetrack_match_distance_multiplier")


def tracked_with(run):
    """The settings the run's current tracks were made with: a re-track's, else
    the GPU's — as recorded when the MOT node was changed, else the node's own
    (unchanged since the GPU ran)."""
    from .. import executors
    from .replay import tracker_params

    for sid in tracking_outputs(run):
        retracked = (run.context[sid].get("result") or {}).get("retracked")
        if retracked:
            done = dict(retracked["settings"])
            # Re-tracked before the confidence floor existed: every detection.
            done.setdefault("min_confidence", 0.0)
            if done.get("stay_in_reference") and "tubes" not in done:
                # Re-tracked before the tubes were recorded: taken as the
                # ones it counts with now, so there is no wave of re-tracks.
                done["tubes"] = tubes_now(run)
            return done
    step = mot_step(run)
    cfg = (step or {}).get("config") or {}
    if isinstance(cfg.get(GPU_MOT_KEY), dict):
        params = tracker_params(executors.tracker_settings(cfg[GPU_MOT_KEY]))
    else:
        # Unchanged since the GPU ran: its settings.
        params = {k: v for k, v in settings_of(run).items() if k not in ("lost_rules", "tubes")}
    # The worker tracks every detection it saved, whatever the node says.
    params["min_confidence"] = 0.0
    # Under the rules its image had: a clip tracked before memory/72 is
    # re-tracked once; one tracked since already has today's tracks.
    rules = gpu_lost_rules(run)
    params = versioned(params) if rules == LOST_RULES else params
    if params.get("stay_in_reference"):
        params["tubes"] = _gpu_tubes(run)
    return params


def needs_retrack(run) -> bool:
    """Whether the run's MOT settings differ from those its tracks were made
    with. Only BeeTrack is replayed; a run with no MOT node never is."""
    step = mot_step(run)
    if step is None or ((step.get("config") or {}).get("tracker") or "beetrack") != "beetrack":
        return False
    return settings_of(run) != tracked_with(run)


def retrack_reason(run):
    """Why the run tracks again: "tubes" when only the tubes it stays at
    changed, "rules" when only the lost-track rules did, else "settings";
    None when it doesn't."""
    now, done = settings_of(run), tracked_with(run)
    if now == done:
        return None
    rest = lambda p, *keys: {k: v for k, v in p.items() if k not in keys}  # noqa: E731
    if rest(now, "tubes") == rest(done, "tubes"):
        return "tubes"
    if rest(now, "tubes", "lost_rules") == rest(done, "tubes", "lost_rules"):
        return "rules"
    return "settings"


# ── Reading and writing ─────────────────────────────────────────────────────

def _rows(path):
    from .. import ops

    df = ops._read_csv(path or "")
    if df is None:
        return None
    return df.where(df.notna(), None).to_dict("records")


def _store(base_path, name, rows, fieldnames):
    """Write rows as CSV beside the GPU result: a local file when the result is
    local (tests, development), else the processed bucket."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    folder = base_path.rsplit("/", 1)[0] if "/" in base_path else ""
    if os.path.exists(base_path):
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as fh:
            fh.write(buf.getvalue())
        return path
    from config.storage import get_s3_client

    key = f"{folder}/{name}" if folder else name
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write(buf.getvalue())
        local = fh.name
    try:
        get_s3_client().upload_file("processed", key, local)
    finally:
        os.unlink(local)
    return key


# ── Clip and chunks ─────────────────────────────────────────────────────────

def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _frame_range(run, job, fps, detections, params):
    """First and last frame analysed. When the clip's length is unknown the
    replay runs until every track could have been lost."""
    from .. import executors

    first, last = executors._frames_analysed(run, fps, getattr(job, "video", None))
    if last is None:
        frames = [_int(d.get("frame")) for d in detections]
        frames = [f for f in frames if f is not None]
        last = (max(frames) if frames else first) + int(fps * params["max_age_seconds"]) + 2
    return first, last


def _chunks(job):
    """``[(index, start, end_exclusive)]`` for a clip the worker split, else []."""
    chunks = ((job.config or {}).get("chunks") or []) if job else []
    starts = [_int(ch.get("start_frame")) for ch in chunks]
    if not chunks or None in starts:
        return []
    # A chunk ends where the next begins (analysis/views.py plans them so).
    return [(_int(ch.get("i")) if ch.get("i") is not None else i, starts[i],
             starts[i + 1] if i + 1 < len(starts) else None)
            for i, ch in enumerate(chunks)]


def replay_clip(run, job, base, params):
    """New tracking rows for the run's clip: the whole clip, or each chunk
    with its own tracker, then joined as the GPU merge joins them."""
    from .replay import replay

    detections = _rows(base.get("detections_csv_path"))
    if detections is None:
        raise NotReplayable("no saved detections for this clip")
    stats = base.get("summary_stats") or {}
    fps = float(stats.get("video_fps") or 0) or None
    if not fps:
        from .. import ops
        fps = ops.fps_with_source(base, getattr(job, "video", None))[0] or 25.0
    video = getattr(job, "video", None)
    height = getattr(video, "height", None)
    log = _rows(stats.get("update_log_csv")) if stats.get("update_log_csv") else None
    refs = _reference_boxes(run, video) if params.get("stay_in_reference") else None

    chunks = _chunks(job)
    if not chunks:
        first, last = _frame_range(run, job, fps, detections, params)
        return replay(detections, fps, height, params, first, last, log, refs), bool(log)

    from apps.analysis import chunk_stitch
    from apps.analysis.views import _remap_chunk_track_id

    rows, boundaries = [], []
    for i, start, end in chunks:
        part = [d for d in detections if start <= (_int(d.get("frame")) or -1)
                and (end is None or (_int(d.get("frame")) or 0) < end)]
        part_log = [e for e in (log or []) if start <= (_int(e.get("frame")) or -1)
                    and (end is None or (_int(e.get("frame")) or 0) < end)] or None
        last = (end - 1) if end is not None else _frame_range(run, job, fps, part, params)[1]
        for r in replay(part, fps, height, params, start, last, part_log, refs):
            r["track_id"] = _remap_chunk_track_id(r["track_id"], i)
            rows.append(r)
        if end is not None:
            boundaries.append(end)
    chunk_stitch.stitch(rows, boundaries)
    # Numbered 1, 2, 3 … across the chunks, each row with its chunk (memory/90).
    chunk_stitch.renumber(rows)
    return rows, bool(log)


def _reference_boxes(run, video):
    """The run's references (its Events step's) as boxes in pixels."""
    from .. import executors

    steps = run.steps or []
    for i, step in enumerate(steps):
        if step.get("block_type") != "analyze.events":
            continue
        roi = executors.find_reference(steps, i, run.context or {}, run)
        from .. import ops
        w, h = getattr(video, "width", None), getattr(video, "height", None)
        if not (w and h):
            return None
        return [(r["box"][0] * w, r["box"][1] * h, r["box"][2] * w, r["box"][3] * h)
                for r in ops.roi_references(roi)]
    return None


# ── Crops and species follow the new tracks ────────────────────────────────

def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _boxes(rows):
    """``{(track, frame): box}`` for detected rows."""
    out = {}
    for r in rows:
        if str(r.get("detected", 1)) in ("0", "0.0", "False"):
            continue
        t, f = str(_int(r.get("track_id")) if _int(r.get("track_id")) is not None
                   else r.get("track_id")), _int(r.get("frame"))
        try:
            out[(t, f)] = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        except (TypeError, ValueError, KeyError):
            continue
    return out


def crop_mapping(old_rows, new_rows):
    """``{(old track, frame): new track}``: each detected box of the old
    tracks, given to the new track whose box at that frame overlaps it most
    (at least CROP_IOU)."""
    old = _boxes(old_rows)
    new_by_frame = {}
    for (t, f), box in _boxes(new_rows).items():
        new_by_frame.setdefault(f, []).append((t, box))
    out = {}
    for (t, f), box in old.items():
        best, score = None, CROP_IOU
        for nt, nbox in new_by_frame.get(f, []):
            s = _iou(box, nbox)
            if s >= score:
                best, score = nt, s
        if best is not None:
            out[(t, f)] = best
    return out


def _tid(value):
    i = _int(value)
    return str(i) if i is not None else str(value)


def remap_votes(votes, mapping):
    """Crop vote rows with their new track ids; crops no new track took are
    left out."""
    out = []
    for v in votes or []:
        new = mapping.get((_tid(v.get("track_id")), _int(v.get("frame"))))
        if new is not None:
            out.append({**v, "track_id": new})
    return out


def vote_tracks(votes):
    """Each new track's species call from its crops' readings, as the worker
    votes them (identification/track_vote.py)."""
    from beemonitor.identification.species import SpeciesVote
    from beemonitor.identification.track_vote import _summary

    by_track = {}
    for v in votes:
        by_track.setdefault(str(v["track_id"]), []).append(v)
    out = {}
    for tid, rows in by_track.items():
        vote = SpeciesVote()
        for r in rows:
            if r.get("species"):
                vote.add(str(r["species"]), float(r.get("species_confidence") or 0.0))
        out[tid] = {"crops": len(rows), **_summary("taxon", vote, len(rows))}
    return out


def _with_species(rows, by_track):
    for r in rows:
        call = by_track.get(str(r["track_id"]))
        if call and call.get("taxon"):
            r["taxon"] = call["taxon"]
            r["taxon_confidence"] = call.get("taxon_confidence")
        r["taxon_votes"] = (call or {}).get("taxon_votes", 0)
        r["taxon_vote_share"] = (call or {}).get("taxon_vote_share", 0.0)
        r["taxon_crops"] = (call or {}).get("taxon_crops", 0)
    return rows


def remap_manifest(manifest, crops_rows, mapping):
    """The crop index (``{track: [crop keys]}``) for the new tracks."""
    by_key = {}
    for c in crops_rows or []:
        by_key[str(c.get("crop_key"))] = (_tid(c.get("track_id")), _int(c.get("frame")))
    out = {}
    for old_tid, keys in (manifest or {}).items():
        for key in keys or []:
            where = by_key.get(str(key))
            new = mapping.get(where) if where else None
            if new is not None:
                out.setdefault(str(new), []).append(key)
    return out


# ── The whole job ───────────────────────────────────────────────────────────

def retrack_run(run) -> dict:
    """Re-track the run's clip with its MOT node's current settings and point
    the run's outputs at the new tracks. Returns ``{tracks, exact}``. Raises
    NotReplayable when the clip has no saved detections."""
    from django.utils import timezone

    from .replay import TRACKING_COLUMNS

    base = gpu_result(run)
    if not base or not base.get("tracking_csv_path"):
        raise NotReplayable("this run has no tracking result")
    job = _job(run)
    params = settings_of(run)
    new_rows, exact = replay_clip(run, job, base, params)

    old_rows = _rows(base.get("tracking_csv_path")) or []
    mapping = crop_mapping(old_rows, new_rows)
    stats = dict(base.get("summary_stats") or {})
    # A folder of its own each time: the player's boxes are stored beside the
    # tracking CSV and keyed on its path, so a second re-track into the same
    # folder left the boxes on the old track numbers while the events took
    # the new ones (track 21 on screen, track 25 in the review).
    folder = f"retrack/{run.pk}/{timezone.now():%Y%m%dT%H%M%S%f}"
    votes = remap_votes(_rows(stats.get("track_votes_csv")) or [], mapping)
    by_track_votes = vote_tracks(votes) if votes else {}
    new_rows = _with_species(new_rows, by_track_votes)

    extra = ["chunk"] if any("chunk" in r for r in new_rows[:1]) else []
    tracking_path = _store(base["tracking_csv_path"], f"{folder}/tracking.csv", new_rows,
                           TRACKING_COLUMNS + ["taxon_vote_share", "taxon_crops"] + extra)
    if votes:
        stats["track_votes_csv"] = _store(base["tracking_csv_path"], f"{folder}/track_votes.csv",
                                          votes, list(votes[0].keys()))
    identification = dict(stats.get("identification") or {})
    if by_track_votes:
        keep = ("taxon", "taxon_confidence", "taxon_votes", "taxon_crops", "taxon_vote_share")
        identification["by_track"] = {t: {k: v for k, v in c.items() if k in keep}
                                      for t, c in by_track_votes.items()}
    elif identification.get("by_track"):
        identification["by_track"] = {}
    if identification:
        stats["identification"] = identification
    crops_rows = _rows(base.get("crops_csv_path")) or []
    crops_path = base.get("crops_csv_path")
    if crops_rows:
        moved = [{**c, "track_id": mapping[(_tid(c.get("track_id")), _int(c.get("frame")))]}
                 for c in crops_rows
                 if (_tid(c.get("track_id")), _int(c.get("frame"))) in mapping]
        crops_path = _store(base["tracking_csv_path"], f"{folder}/track_crops.csv", moved,
                            list(crops_rows[0].keys()))
    if stats.get("crops_manifest"):
        manifest = remap_manifest(stats["crops_manifest"], crops_rows, mapping)
        stats["crops_manifest"] = manifest
        stats["crops_per_track"] = {t: len(k) for t, k in manifest.items()}

    tracks = len({r["track_id"] for r in new_rows})
    result = {**base, "tracking_csv_path": tracking_path, "summary_stats": stats,
              "crops_csv_path": crops_path,
              "unique_tracks": tracks,
              "retracked": {"settings": params, "at": timezone.now().isoformat(),
                            "exact": exact, "tracks": tracks,
                            "gpu_tracks": base.get("unique_tracks")}}
    context = dict(run.context or {})
    for sid in tracking_outputs(run):
        out = dict(context[sid])
        out.setdefault("gpu_result", out["result"])
        out["result"] = result
        context[sid] = out
    run.context = context
    type(run).write_context(run.pk, context)
    return {"tracks": tracks, "exact": exact}


def tracks_version(run) -> str:
    """When the run's tracks were last made: the re-track's time, or "gpu".
    Put on the boxes' URL so a browser's copy follows a re-track."""
    for sid in tracking_outputs(run):
        at = ((run.context[sid].get("result") or {}).get("retracked") or {}).get("at")
        if at:
            return "".join(ch for ch in at if ch.isalnum())
    return "gpu"


def effective_result(job, run=None):
    """The clip's result as its run sees it: the run's re-tracked tables when
    it has them, else the job's own JobResult."""
    from .. import executors

    result = getattr(job, "result", None)
    run = run if run is not None else executors._run_for_job(job)
    if run is None or result is None:
        return result
    for sid in tracking_outputs(run):
        mine = run.context[sid].get("result") or {}
        if mine.get("retracked"):
            return _ResultView(result, mine)
    return result


class _ResultView:
    """A JobResult with the run's re-tracked fields over it."""

    _OVER = ("tracking_csv_path", "summary_stats", "unique_tracks", "crops_csv_path")

    def __init__(self, result, over):
        self._result, self._over = result, over

    def __getattr__(self, name):
        if name in self._OVER and name in self._over:
            return self._over[name]
        return getattr(self._result, name)
