"""Change which group a track, species, genus or family counts as, from the
review (memory/65).

The grouping is the pipeline's: a change is written into the Identify Species
node of every run in the batch and of the pipeline itself (when it's yours), so
the next clip added or run is grouped the same way. The clip being reviewed is
recounted at once; the batch's other runs are handed to the recount sweep,
which picks them up within one reconcile pass. No GPU: groups are worked out
from the crop readings already saved.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone as dt_timezone

from django.utils import timezone

logger = logging.getLogger(__name__)

SCOPES = ("track", "name", "genus", "family")


def group_step(run):
    """``(index, step)`` of the run's Identify Species node that grouped its
    tracks, or ``(None, None)``."""
    context = run.context or {}
    for i, step in enumerate(run.steps or []):
        if (step.get("block_type") == "identify.species"
                and "track_groups" in (context.get(step.get("id")) or {})):
            return i, step
    return None, None


def can_regroup(user, run) -> bool:
    """Only the run's launcher: the grouping is part of their pipeline."""
    return bool(user and user.is_authenticated
                and (user.is_superuser or run.user_id == user.pk))


def _rule(run, step, scope, track, group):
    from . import aggregate

    info = ((run.context or {}).get(step["id"]) or {}).get("track_groups", {}).get(str(track))
    if scope == "track":
        if info is None:
            raise ValueError(f"Track {track} has no group in this run.")
        return {"kind": "track", "job": aggregate.run_job_id(run), "track": int(track),
                "group": group}
    if info is None or not info.get("top"):
        raise ValueError(f"Track {track} has no species to make a rule from.")
    if scope == "name":
        value = info["top"]
    else:
        from . import taxon_groups

        value = (taxon_groups.lineages([info["top"]]).get(info["top"]) or {}).get(scope)
        if not value:
            raise ValueError(f"No {scope} is known for {info['top']}.")
    return {"kind": scope, "value": value, "group": group}


def set_group(run, user, scope, track, group) -> dict:
    """Write the rule, recount this run now and queue the batch's others.
    ``group`` empty takes the rule away. Returns ``{rule, track, queued}``."""
    from . import recount
    from .models import Pipeline, PipelineRun

    if scope not in SCOPES:
        raise ValueError("Choose this track, the species, its genus or its family.")
    group = " ".join(str(group or "").split())[:60]
    _i, step = group_step(run)
    if step is None:
        raise ValueError("This run has no Identify Species node grouping its tracks.")
    rule = _rule(run, step, scope, track, group)
    sid = step["id"]

    from . import taxon_groups

    runs = [run]
    if run.batch_id:
        # Only their steps and status: not every clip's whole results (memory/76).
        runs = list(PipelineRun.objects.filter(batch_id=run.batch_id, user_id=run.user_id)
                    .only("pk", "steps", "status"))
    for r in runs:
        steps = [dict(s) for s in r.steps or []]
        hit = False
        for s in steps:
            if s.get("id") == sid and s.get("block_type") == "identify.species":
                s["config"] = taxon_groups.with_rule(s.get("config"), rule)
                hit = True
        if hit:
            PipelineRun.objects.filter(pk=r.pk).update(steps=steps)
    pipeline = Pipeline.objects.filter(pk=run.pipeline_id, user=user).first()
    if pipeline is not None:
        steps = [dict(s) for s in pipeline.steps or []]
        for s in steps:
            if s.get("id") == sid and s.get("block_type") == "identify.species":
                s["config"] = taxon_groups.with_rule(s.get("config"), rule)
                pipeline.steps = steps
                pipeline.save(update_fields=["steps", "updated_at"])
                break

    run.refresh_from_db()
    recount.recount_run(run)
    run.refresh_from_db()
    queued = 0
    if scope != "track":
        others = [r.pk for r in runs if r.pk != run.pk
                  and r.status == PipelineRun.Status.COMPLETED]
        queued = recount.queue(others)
    info = ((run.context or {}).get(sid) or {}).get("track_groups", {}).get(str(track)) or {}
    return {"rule": rule, "track": info, "queued": queued}


# ── Apply the pipeline's grouping to a batch that already ran ──────────────

# Recounted while the launcher waits; the rest go to the recount sweep.
APPLY_NOW = 8
ANALYZERS = ("analyze.events", "analyze.interactions", "analyze.detection_count",
             "analyze.foraging_trips", "analyze.visitation", "analyze.interaction")
# Analyzers a run picks up when the pipeline gains them after it ran.
GAINED = ("analyze.events", "analyze.interactions")


def pipeline_group_step(pipeline):
    """The pipeline's Identify Species step, or None."""
    for step in (pipeline.steps or []) if pipeline else []:
        if step.get("block_type") == "identify.species":
            return step
    return None


def _feeds_analyzers(pipeline, sid):
    """Whether the pipeline wires its Identify Species node into an analyzer's
    tracks (in line), rather than off to the side."""
    return any(s.get("block_type") in ANALYZERS and (s.get("inputs") or {}).get("tracks") == sid
               for s in pipeline.steps or [])


def applied_steps(run_steps, pipeline):
    """``(steps, grouped)``: the run's steps with the pipeline's current
    settings for the steps the web counts with — every analyzer (Events,
    Interactions…, matched by step id) and Identify Species with its wiring.
    ``grouped`` is False when the pipeline groups tracks but the run has no
    Identify Species node: its tracking classified no crops, so there is
    nothing to group without the GPU. None when nothing applies at all.

    The run keeps its own species model: its crops were read with it.
    Analyzers that took the run's tracks straight from MOT take them from
    Identify Species when the pipeline wires it in line, and from MOT again
    when it doesn't."""
    from .retrack.run import GPU_MOT_KEY, REPLAYABLE

    steps = [dict(s) for s in run_steps or []]
    by_id = {s.get("id"): s for s in (pipeline.steps or []) if pipeline}
    changed = False
    # A reference node the pipeline gained (e.g. tubes found by a model in
    # place of the saved layout) runs on the web: it joins the run, and the
    # analyzers take their references from it as the pipeline wires them
    # (memory/82). Its own inputs must be steps the run has.
    have = {s.get("id") for s in steps}
    for src_step in (pipeline.steps or []) if pipeline else []:
        if src_step.get("block_type") != "reference.layout" or src_step.get("id") in have:
            continue
        if all(v in have for v in (src_step.get("inputs") or {}).values()):
            steps.append({k: v for k, v in src_step.items() if k in ("id", "block_type", "config", "inputs")})
            have.add(src_step.get("id"))
            changed = True
    # So does an Events or Interactions step the pipeline gained after the run
    # (e.g. Interactions added to an events pipeline): both are counted from
    # the saved tracks. Only when everything it reads is in the run.
    for src_step in (pipeline.steps or []) if pipeline else []:
        if src_step.get("block_type") not in GAINED or src_step.get("id") in have:
            continue
        if all(v in have for v in (src_step.get("inputs") or {}).values()):
            steps.append({k: v for k, v in src_step.items() if k in ("id", "block_type", "config", "inputs")})
            have.add(src_step.get("id"))
            changed = True
    for s in steps:
        src_step = by_id.get(s.get("id"))
        if s.get("block_type") not in ANALYZERS or src_step is None:
            continue
        rois = (src_step.get("inputs") or {}).get("rois")
        if rois and rois in have and (s.get("inputs") or {}).get("rois") != rois:
            s["inputs"] = {**(s.get("inputs") or {}), "rois": rois}
            changed = True
    for s in steps:
        src_step = by_id.get(s.get("id"))
        if src_step is None or src_step.get("block_type") != s.get("block_type"):
            continue
        if s.get("block_type") in ANALYZERS or s.get("block_type") == "reference.layout":
            # The reference node too: saved layout or detected tubes, and the
            # model that finds them (memory/82). No GPU either way.
            s["config"] = dict(src_step.get("config") or {})
            changed = True
        elif s.get("block_type") == "track.mot":
            # BeeTrack's time windows are re-tracked on the web (memory/69);
            # the rest of the node needs the GPU, so it stays as tracked.
            mine, theirs = dict(s.get("config") or {}), src_step.get("config") or {}
            if (mine.get("tracker") or "beetrack") != "beetrack" or \
                    (theirs.get("tracker") or "beetrack") != "beetrack":
                continue
            cfg = {**mine, **{k: theirs[k] for k in REPLAYABLE if k in theirs}}
            if {k: cfg.get(k) for k in REPLAYABLE} != {k: mine.get(k) for k in REPLAYABLE}:
                cfg.setdefault(GPU_MOT_KEY, {k: v for k, v in mine.items() if k != GPU_MOT_KEY})
                s["config"] = cfg
                changed = True

    src = pipeline_group_step(pipeline)
    mine = next((s for s in steps if s.get("block_type") == "identify.species"), None)
    if src is None or mine is None:
        return (steps, src is None) if changed else None
    model = (mine.get("config") or {}).get("model")
    mine["config"] = {**(src.get("config") or {}), **({"model": model} if model else {})}
    upstream = (mine.get("inputs") or {}).get("tracks")
    in_line = _feeds_analyzers(pipeline, src.get("id"))
    for s in steps:
        if s.get("block_type") not in ANALYZERS or not s.get("inputs"):
            continue
        tracks = s["inputs"].get("tracks")
        if in_line and tracks == upstream:
            s["inputs"] = {**s["inputs"], "tracks": mine["id"]}
        elif not in_line and tracks == mine["id"] and upstream:
            s["inputs"] = {**s["inputs"], "tracks": upstream}
    return steps, True


def apply_pipeline(batch_id, user, now=APPLY_NOW, only=None) -> dict:
    """Give every finished run of the batch its pipeline's current counting
    settings (analyzers, Identify Species and its wiring), then recount them:
    the first ``now`` here, the rest by the sweep within a reconcile pass. No
    GPU: everything is counted from the tracks and crop readings the runs
    already saved. ``{applied, recounted, queued, skipped}``; ``skipped`` are
    runs whose groups couldn't be applied (tracked without Identify Species).
    ``only``: run ids to update (memory/72, e.g. the clips reviewed); the
    others keep their counts and stay behind the pipeline."""
    from . import recount
    from .models import PipelineRun
    from .retrack import run as retrack

    from . import runsummary

    qs = PipelineRun.objects.filter(batch_id=batch_id, user=user,
                                    status=PipelineRun.Status.COMPLETED)
    if only is not None:
        qs = qs.filter(pk__in=list(only))
    # Slim copies (memory/76): only the clips recounted right here need their
    # whole results, and those are read one at a time.
    runs = runsummary.slim_runs(qs.select_related("pipeline").order_by("started_at"))
    out = {"applied": 0, "recounted": 0, "queued": 0, "skipped": 0}
    later = []          # sent to the worker together, after the loop
    for i, run in enumerate(runs):
        applied = applied_steps(run.steps, run.pipeline)
        if applied is None:
            out["skipped"] += 1
            continue
        steps, grouped = applied
        if not grouped:
            out["skipped"] += 1
        PipelineRun.objects.filter(pk=run.pk).update(steps=steps)
        out["applied"] += 1
        run.steps = steps
        tubes = recount.detects_tubes(run)
        if tubes or retrack.needs_retrack(run):
            # Re-tracking takes seconds a clip, finding its tubes half a
            # minute: the worker does it, in the background (memory/69, 82).
            later.append(run.pk)
            if not tubes:
                out["retrack"] = out.get("retrack", 0) + 1
            continue
        if out["recounted"] < now:
            try:
                recount.recount_run(PipelineRun.objects.get(pk=run.pk))
                PipelineRun.objects.filter(pk=run.pk).update(counting_rules=recount.CURRENT_RULES)
                out["recounted"] += 1
                continue
            except Exception:
                logger.exception("apply groups: recount of run %s failed", run.pk)
        later.append(run.pk)
    if later:
        out["queued"] += recount.queue(later)
    return out


# Above this many clips, Update applies the pipeline in the background: a
# 5,930-clip batch took longer than a request may (memory/82).
BACKGROUND_FROM = 500


def _apply_and_queue(batch_id, user, only=None) -> dict:
    """``apply_pipeline`` for a big batch: each finished run's steps updated,
    200 at a time, reading only its steps, and every one queued for the
    recount worker (which re-tracks and finds tubes where needed). Nothing is
    recounted here and nothing per clip is asked of the database."""
    from . import recount
    from .models import Pipeline, PipelineRun

    qs = PipelineRun.objects.filter(batch_id=batch_id, user=user, status=PipelineRun.Status.COMPLETED)
    if only is not None:
        qs = qs.filter(pk__in=list(only))
    first = qs.only("pipeline_id").first()
    pipeline = Pipeline.objects.filter(pk=first.pipeline_id).first() if first else None
    out = {"applied": 0, "queued": 0, "skipped": 0}
    pks, batch = [], []

    def flush():
        PipelineRun.objects.bulk_update(batch, ["steps"])
        batch.clear()

    for run in qs.only("pk", "steps").order_by("started_at").iterator(chunk_size=200):
        applied = applied_steps(run.steps, pipeline)
        if applied is None:
            out["skipped"] += 1
            continue
        steps, grouped = applied
        out["skipped"] += not grouped
        batch.append(PipelineRun(pk=run.pk, steps=steps))
        pks.append(run.pk)
        if len(batch) >= 200:
            flush()
    if batch:
        flush()
    out["applied"] = len(pks)
    if pks:
        out["queued"] = recount.queue(pks)
    return out


def apply_in_background(batch_id, user, only=None):
    """``apply_pipeline`` for a big batch, in a thread of this process, every
    clip queued for the recount worker."""
    import threading

    def work():
        from django.db import connection
        try:
            done = _apply_and_queue(batch_id, user, only)
            logger.info("update of batch %s: %s", batch_id, done)
        except Exception:
            logger.exception("update of batch %s failed", batch_id)
        finally:
            connection.close()

    import sys
    if sys.argv[1:2] == ["test"]:
        work()
        return
    threading.Thread(target=work, name=f"apply-{str(batch_id)[:8]}", daemon=True).start()


def split_by_change(runs, pipeline):
    """``(web, gpu)``: the runs a recount brings up to the pipeline, and the
    ones whose changes need the GPU (a new detector, a new threshold...)."""
    web, gpu = [], []
    for run in runs:
        # Re-tracking is on the web either way: not asked here, which saved a
        # few queries a clip on a 6,000-clip batch (memory/82).
        (gpu if pipeline_changes(run, pipeline, retracks=False)["gpu"] else web).append(run)
    return web, gpu


def _window_of(steps):
    """(start, end or None) of the clip part a run analysed, or None."""
    for step in steps or []:
        if step.get("block_type") == "input.video":
            cfg = step.get("config") or {}
            start, end = cfg.get("start_seconds"), cfg.get("end_seconds")
            if start is not None or end is not None:
                return (float(start or 0), float(end) if end is not None else None)
    return None


# Clips Update starts in its own request; the reconciler starts the rest.
RERUN_NOW = 20


def mark_for_rerun(plans):
    """Reset these runs to run again with ``steps``: every step pending, no
    results, as ``engine.start_run`` leaves a run just before advancing it.
    ``plans`` is ``[(run_pk, steps), ...]``. A few queries per 500 runs, so a
    batch of thousands is marked in seconds and nothing is lost to a restart."""
    from . import listing, runsummary
    from .aggregate import run_job_id
    from .models import PipelineRun

    now = timezone.now()
    rows = []
    for pk, steps in plans:
        run = PipelineRun(pk=pk, steps=steps, context={}, fresh=False, rerun_votes=True,
                          status=PipelineRun.Status.RUNNING, started_at=now,
                          step_status={s["id"]: PipelineRun.STEP_PENDING
                                       for s in steps if s.get("id")})
        run.gpu_job_id = run_job_id(run)
        run.summary = runsummary.build({})
        run.listing = listing.build(run)
        run.results_at = now
        rows.append(run)
    PipelineRun.objects.bulk_update(
        rows, ["steps", "step_status", "context", "status", "started_at", "fresh",
               "rerun_votes", "gpu_job_id", "summary", "listing", "results_at"],
        batch_size=500)


def rerun_on_gpu(runs, pipeline, user) -> int:
    """Run these finished clips again with the pipeline as it is now, in place
    (memory/76): same run, same batch, same part of the clip; the GPU steps
    run again and everything below them. Their review votes follow to the new
    events when each finishes (engine._move_rerun_votes). Raises
    ``accounts.quota.QuotaExceeded`` before starting any when they don't fit.
    Returns how many started."""
    from apps.accounts import quota
    from apps.videos.models import Video

    from . import engine
    from .aggregate import run_video_id

    plans = []
    videos = Video.everything.in_bulk([v for r in runs if (v := run_video_id(r))])
    for run in runs:
        video = videos.get(run_video_id(run))
        if video is None:
            continue
        steps = engine.steps_with_video_steps(pipeline.steps, video.pk, _window_of(run.steps))
        if engine.validate_steps(steps):
            continue
        plans.append((run, steps, video))
    quota.check(user, [w for _r, steps, video in plans
                       for w in quota.pipeline_work(steps, [video])])
    mark_for_rerun([(run.pk, steps) for run, steps, _video in plans])
    # A few start now; the rest are started by the reconciler, which advances
    # any run with steps pending and none running (engine.reconcile_user_runs).
    # Starting thousands here ran for hours inside one request and stopped
    # wherever a deploy or restart cut it off.
    for run, _steps, _video in plans[:RERUN_NOW]:
        try:
            engine.advance_run(run.pk, skip_locked=True)
        except Exception:  # noqa: BLE001 - the reconciler starts it anyway
            logger.exception("rerun: could not start run %s", run.pk)
    if plans:
        try:
            from apps.analysis.views import _drain_queue
            _drain_queue()
        except Exception:  # noqa: BLE001 - the reconciler drains it anyway
            logger.exception("rerun: could not kick the GPU queue")
    return len(plans)


# ── What changed in the pipeline since a batch was counted ─────────────────

def _label(block_type, field_name, value):
    """A setting's value as the editor shows it (a choice's label)."""
    from .registry import get_block

    for f in (get_block(block_type) or {}).get("config_fields") or []:
        if f["name"] == field_name:
            for c in f.get("choices") or []:
                if str(c["value"]) == str(value):
                    return c["label"]
            break
    if value in (None, ""):
        return "default"
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "…"


def _field_label(block_type, field_name):
    from .registry import get_block

    for f in (get_block(block_type) or {}).get("config_fields") or []:
        if f["name"] == field_name:
            return f.get("label") or field_name
    return field_name


def _effective(block_type, config):
    """A step's settings with the registry's defaults filled in, so a field
    saved blank and one never saved compare equal."""
    from .registry import get_block

    out = {}
    for f in (get_block(block_type) or {}).get("config_fields") or []:
        v = (config or {}).get(f["name"])
        out[f["name"]] = f.get("default") if v in (None, "") else v
    return out


# Settings the web counts with; everything else on a GPU step changes tracking.
_GPU_FIELDS = {"identify.species": {"model"}}


def _same_number(a, b) -> bool:
    """Both numbers (or number strings) and equal."""
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def _detected_classes(cfg, model):
    """The classes a YOLO Detect node's label takes from its model's detections,
    as ops.resolve_taxa reads them: the named ones the model has; a one-class
    model's only class whatever the node calls it. None when it can't be told."""
    names = [c.lower() for c in (model or {}).get("classes") or []]
    wanted = {p.strip().lower() for p in str((cfg or {}).get("label") or "").split(",") if p.strip()}
    if not names or not wanted:
        return None
    hit = wanted & set(names)
    return hit or (set(names) if len(names) == 1 else set())


def _same_classes(before_cfg, after_cfg, pipeline) -> bool:
    """A Detect node's label changed, but not what it takes from the model:
    e.g. "insect" saved for another model, now the model's own "insects"
    picked from its dropdown (memory/82). Same model, YOLO, every frame."""
    from apps.training import model_classes

    keys = ("object_model", "model_family", "analyse")
    # With the node's defaults: a step saved before a setting existed has it
    # blank, and blank is the default (memory/82).
    b, a = _effective("detect.objects", before_cfg), _effective("detect.objects", after_cfg)
    if any(str(b.get(k) or "") != str(a.get(k) or "") for k in keys):
        return False
    if (a.get("model_family") or "yolo") != "yolo" or a.get("analyse") == "sampled":
        return False
    # Once a pipeline: a batch asks this of every clip.
    seen = pipeline.__dict__.setdefault("_model_classes", {}) if pipeline is not None else {}
    key = str(a.get("object_model") or "")
    if key not in seen:
        seen[key] = model_classes.resolve(key, getattr(pipeline, "user", None))
    model = seen[key]
    then, now = _detected_classes(b, model), _detected_classes(a, model)
    return then is not None and then == now


def pipeline_changes(run, pipeline, retracks=True) -> dict:
    """``{"web": [...], "gpu": [...]}``: what differs between the steps this
    run was counted with and the pipeline's now. ``web`` changes a recount
    applies (no GPU); ``gpu`` ones need tracking again. Each item is
    ``{step, field, before, after}``."""
    from .registry import get_block
    from .retrack.run import REPLAYABLE

    web, gpu = [], []
    mine = {s.get("id"): s for s in run.steps or []}
    for src in pipeline.steps or []:
        bt = src.get("block_type", "")
        block = get_block(bt) or {}
        step = mine.get(src.get("id"))
        name = block.get("display_name") or bt
        # The Trips node's rules are read live, across clips: nothing to update.
        if bt.startswith("input.") or bt == "analyze.trips":
            continue
        if step is None or step.get("block_type") != bt:
            what = (src.get("config") or {}).get("label") if bt == "detect.objects" else None
            (gpu if block.get("backend") == "gpu" else web).append(
                {"step": name, "field": "", "before": "",
                 "after": f"added, finds {_label(bt, 'label', what)}" if what else "added"})
            continue
        before, after = _effective(bt, step.get("config")), _effective(bt, src.get("config"))
        for key in after:
            # The last three are the retired event classifier's, on older steps.
            if key in ("video_id", "start_seconds", "end_seconds",
                       "ml_scoring", "ml_stay_model", "ml_min_confidence"):
                continue
            if json.dumps(before.get(key), sort_keys=True, default=str) == \
                    json.dumps(after.get(key), sort_keys=True, default=str):
                continue
            if _same_number(before.get(key), after.get(key)):
                continue      # the editor saves 0.4 as "0.4"
            if bt == "detect.objects" and key == "label" and _same_classes(
                    step.get("config"), src.get("config"), pipeline):
                continue
            if key == "leave_out":
                from . import taxon_groups
                b = sorted(taxon_groups.settings(step.get("config"))["leave_out"])
                a = sorted(taxon_groups.settings(src.get("config"))["leave_out"])
                if a == b:
                    continue
                web.append({"step": name, "field": _field_label(bt, key),
                            "before": ", ".join(b) or "none", "after": ", ".join(a) or "none"})
                continue
            if key == "grouping":
                from . import taxon_groups
                if taxon_groups.grouping_of(step.get("config")) == taxon_groups.grouping_of(src.get("config")):
                    continue
                item = {"step": name, "field": "Grouping", "before": "", "after": "edited"}
            else:
                item = {"step": name, "field": _field_label(bt, key),
                        "before": _label(bt, key, before.get(key)),
                        "after": _label(bt, key, after.get(key))}
            gpu_side = (block.get("backend") == "gpu" or key in _GPU_FIELDS.get(bt, set())
                        # MOT: BeeTrack's time windows re-track on the web
                        # (memory/69); its other settings need the GPU.
                        or (bt == "track.mot" and not (
                            key in REPLAYABLE
                            and (after.get("tracker") or "beetrack") == "beetrack"
                            and (before.get("tracker") or "beetrack") == "beetrack")))
            if bt == "track.mot" and not gpu_side:
                item["after"] += " (tracks again on the web)"
            (gpu if gpu_side else web).append(item)
        if (step.get("inputs") or {}) != (src.get("inputs") or {}) and block.get("backend") != "gpu":
            web.append({"step": name, "field": "Wiring", "before": "", "after": "changed"})
        if retracks and bt == "track.mot" and not any(c["step"] == name for c in web + gpu):
            # Same settings, newer lost-track rules (memory/72), or new tubes
            # to stay at (memory/82).
            from .retrack.run import retrack_reason
            why = retrack_reason(run)
            if why == "tubes":
                web.append({"step": "Reference", "field": "Tubes", "before": "",
                            "after": "placed differently now (e.g. numbered as a grid): "
                                     "tracked again on the web, since lost tracks stay at their tube"})
            elif why:
                web.append({"step": name, "field": "Lost-track rules", "before": "",
                            "after": "updated (tracks again on the web)"})
        if bt == "reference.layout" and (src.get("config") or {}).get("source") == "detected" \
                and not any(c["step"] == "Reference" and c["field"] == "Tubes" for c in web) \
                and _numbered_the_old_way(run):
            web.append({"step": "Reference", "field": "Tubes", "before": "",
                         "after": "numbered as the node says now (rows and columns)"})
    if _sampled_refs_numbered_by_top_edge(run):
        web.append({"step": "Detect", "field": "References", "before": "",
                    "after": "numbered in rows, left to right; objects seen on only a "
                             "frame or two left out"})
    # One line for the tubes: re-tracking for them says it all.
    tubes = [c for c in web if c["step"] == "Reference" and c["field"] == "Tubes"]
    if len(tubes) > 1:
        web.remove(next(c for c in tubes if "tracked again" not in c["after"]))
    return {"web": web, "gpu": gpu}


# Sampled Detect references (ops.count_distinct_objects) changed: numbered in
# reading order (2026-12-09 morning), then objects seen on a frame or two left
# out (afternoon). A clip counted before this is recounted on Update. Set past
# the deploy: a clip counted after it and flagged anyway recounts to the same.
SAMPLED_READING_ORDER_SINCE = datetime(2026, 12, 9, 22, 0, tzinfo=dt_timezone.utc)


def _sampled_refs_numbered_by_top_edge(run) -> bool:
    """The run counted against a sampled Detect node's references (flowers,
    flags) before they were numbered in reading order. A recount renumbers
    them from its saved frames, no GPU."""
    done = run.__dict__.get("completed_at")
    if done is None or done >= SAMPLED_READING_ORDER_SINCE:
        return False
    steps = run.steps or []
    wired = {(s.get("inputs") or {}).get("rois") for s in steps}
    return any(s.get("block_type") == "detect.objects" and s.get("id") in wired
               and (s.get("config") or {}).get("analyse") == "sampled" for s in steps)


def _numbered_the_old_way(run) -> bool:
    """The run's model-found tubes were matched to a drawing, or a drawing
    kept (memory/82), not arranged as its node says (memory/83). From its
    listing, so no clip's results are read."""
    listing = run.__dict__.get("listing") or {}
    state = (((listing.get("layout") or {}).get("tubes")) or {}).get("state")
    return state in ("detected", "drawn")


# Clips the quick check reads: the newest finished ones.
QUICK_SAMPLE = 20


def quick_changes(batch_id, pipeline) -> dict | None:
    """The changes card from the batch's newest finished clips, in a fraction
    of a second: for a big batch whose stored totals are being worked out
    again (memory/81), so a pipeline just saved shows at once instead of
    "Up to date" until they're done. ``behind`` is None: not counted. Update
    works the real split out over every clip when pressed."""
    from .models import PipelineRun

    runs = (PipelineRun.objects.filter(batch_id=batch_id, status=PipelineRun.Status.COMPLETED)
            .order_by("-completed_at").only("pk", "steps", "status", "listing", "completed_at")[:QUICK_SAMPLE])
    for run in runs:
        changes = pipeline_changes(run, pipeline, retracks=False)
        if changes["web"] or changes["gpu"]:
            return {**changes, "behind": None}
    return None


def batch_changes(runs, pipeline) -> dict | None:
    """The batch page's "pipeline changed" card: the changes (from the first
    clip that differs) and how many clips are behind. None when every clip
    was counted with the pipeline as it is."""
    first, behind = None, 0
    for run in runs:
        if run.status != run.Status.COMPLETED:
            continue
        changes = pipeline_changes(run, pipeline)
        if changes["web"] or changes["gpu"]:
            behind += 1
            first = first or changes
    if not behind:
        return None
    return {**first, "behind": behind}
