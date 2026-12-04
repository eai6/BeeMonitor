"""
Pipeline execution engine — a resumable state machine.

``advance_run`` runs every step that has become *ready* (all its inputs are done):
local steps execute inline; GPU steps spawn an ``analysis.Job`` and leave the run
parked. When the analysis poller marks a tagged Job finished it calls
``on_job_finished``, which records the step's output and calls ``advance_run`` again.
The same readiness rule (all inputs done) drives both linear pipelines and — later —
the DAG canvas, so the scheduler never needs rewriting for Phase 2.

Design: ``memory/23_pipeline_builder_port_design.md``.
"""

import copy
import hashlib
import json
import logging
import uuid

from django.db import transaction
from django.utils import timezone

from .models import PipelineRun, StepResult
from .registry import get_block, validate_steps
from . import executors

logger = logging.getLogger(__name__)


def _gpu_cache_key(run, step, context, index):
    """Content hash of a GPU step's effective job config (video + ROI + flags).

    Two runs whose track/detect step resolves to the *same* video, ROI/nest layout
    and analysis flags share a key — so the expensive SageMaker result is reused.
    A changed ROI or video yields a different key and re-runs. Returns None when the
    step can't be keyed yet (no upstream video) — then it simply isn't cached.
    """
    built, _err = executors.build_job_config(step, run, context, index)
    if not built:
        return None
    eff = {"video": built.get("video_id"), **_tracking_config(built.get("config"))}
    payload = json.dumps(
        {"u": run.user_id, "b": step.get("block_type", ""), "c": eff},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


# In the job config but not in what tracking produces (memory/65): tracking
# uses only the ROI; the tube positions fed the worker's own events, which
# nothing reads any more (memory/60). Fixing a clip's tubes must not make a
# re-run track it again. The pipeline tags are per-run labels.
NOT_IN_TRACKING = ("nest_layout", "pipeline_run_id", "pipeline_step_id")


def _tracking_config(config):
    return {k: v for k, v in (config or {}).items() if k not in NOT_IN_TRACKING}


def _cached_step(run, step, context, index, key):
    """The cached output for a GPU step: by its key, else the saved result of
    a finished job of this user on the same clip whose config differs only in
    what tracking doesn't use. The second covers results cached before the
    tube positions were left out of the key, and is then saved under the new
    key so the next run finds it directly."""
    from apps.analysis.models import Job

    hit = StepResult.objects.filter(user=run.user, cache_key=key).first()
    if hit is not None:
        return hit
    built, _err = executors.build_job_config(step, run, context, index)
    if not built or not built.get("video_id"):
        return None
    want = json.dumps(_tracking_config(built.get("config")), sort_keys=True, default=str)
    jobs = (Job.objects.filter(user=run.user, video_id=built["video_id"], status="completed")
            .order_by("-created_at").values_list("pk", "config")[:25])
    for job_pk, config in jobs:
        if json.dumps(_tracking_config(config), sort_keys=True, default=str) != want:
            continue
        hit = (StepResult.objects.filter(user=run.user, block_type=step.get("block_type", ""),
                                         output__job_id=job_pk).order_by("-updated_at").first())
        if hit is not None:
            _persist_step_result(run.user, key, hit.block_type, hit.output)
            return hit
    return None


def _empty_photo_result(run, step, context, index, output):
    """A cached photo-detection output with no photo in it — what a worker
    without the detect_photo task returned. Never worth replaying."""
    built, _err = executors.build_job_config(step, run, context, index)
    if not built or (built.get("config") or {}).get("task") != "detect_photo":
        return False
    stats = ((output or {}).get("result") or {}).get("summary_stats") or {}
    return not stats.get("photo")


def _persist_step_result(user, cache_key, block_type, output):
    """Cache a successful step output for cross-run reuse (strips _-prefixed meta)."""
    if not cache_key:
        return
    clean = {k: v for k, v in output.items() if not k.startswith("_")}
    StepResult.objects.update_or_create(
        user=user, cache_key=cache_key,
        defaults={"block_type": block_type, "output": clean},
    )


def steps_with_video_steps(steps, video_id, window=None):
    """A copy of ``steps`` with every ``input.video`` (or ``input.photo``) step
    bound to a clip (or photo) — both are rows of the videos table — and, with
    a ``window`` of (start_seconds, end_seconds or None), to part of the clip."""
    out = copy.deepcopy(steps or [])
    for step in out:
        if step.get("block_type") in ("input.video", "input.photo"):
            cfg = step.setdefault("config", {})
            cfg["video_id"] = str(video_id)
            if window and step.get("block_type") == "input.video":
                cfg["start_seconds"] = window[0]
                if window[1] is not None:
                    cfg["end_seconds"] = window[1]
    return out


def steps_with_video(pipeline, video_id, window=None):
    """A copy of a pipeline's steps with every ``input.video`` step bound to a video.

    Lets one pipeline run across many videos (e.g. from the Processing hub) by
    injecting each video into the input step at launch time.
    """
    return steps_with_video_steps(pipeline.steps, video_id, window)


def clip_window(video, window):
    """``window`` (start_seconds, length_seconds or None for "to the end") cut
    to this clip: (start, end or None), or None when the clip ends before the
    start. A clip with no recorded length gets the window as asked."""
    if not window:
        return (0, None)
    start, length = window
    duration = float(getattr(video, "duration_seconds", 0) or 0)
    if duration and start >= duration:
        return None
    if length is None:
        return (start, None)
    end = start + length
    return (start, None if duration and end >= duration else end)


def launch_batch(pipeline, videos, user, fresh=False, window=None, batch_id=None, steps=None):
    """Start one ``PipelineRun`` per video, all sharing a fresh ``batch_id``.

    The single place a pipeline is launched over a set of videos — used by the
    Processing hub (``pipelines.views.run_on_videos``) and by the per-device
    scheduler (``apps.devices.scheduling``). GPU steps are created QUEUED; the
    caller kicks ``analysis.views._drain_queue`` once so the batch drains in waves
    under the global SageMaker cap instead of flooding the endpoint.

    ``batch_id`` and ``steps`` add clips to an existing batch (memory/64): its
    id, and its own frozen steps (``batch_template``) in place of the
    pipeline's current ones, so every clip in a batch is counted the same way.

    Raises ``accounts.quota.QuotaExceeded`` before starting anything when the
    batch doesn't fit the user's credits — never part of a batch.

    Returns ``(batch_id, launched_video_ids, invalid_count)``.
    """
    from apps.accounts import quota

    template = pipeline.steps if steps is None else steps
    quota.check(user, quota.pipeline_work(template, videos, window))
    batch_id = batch_id or uuid.uuid4()
    launched, invalid = [], 0
    for video in videos:
        part = clip_window(video, window) if window else None
        steps_for_video = steps_with_video_steps(template, video.pk,
                                                 part if part != (0, None) else None)
        if validate_steps(steps_for_video):
            invalid += 1
            continue
        run = PipelineRun.objects.create(
            pipeline=pipeline, user=user, batch_id=batch_id,
        )
        start_run(run, steps=steps_for_video, fresh=fresh, checked=True)
        launched.append(video.pk)
    return batch_id, launched, invalid


def batch_template(batch_id):
    """``(pipeline, steps, window)`` to add clips to a batch with: its first
    run's frozen steps with the clip unbound, and the part of each clip it
    analysed (``(start, length or None)``, or None for the whole clip)."""
    first = (PipelineRun.objects.filter(batch_id=batch_id).select_related("pipeline")
             .order_by("started_at", "id").first())
    if first is None:
        return None, None, None
    steps = copy.deepcopy(first.steps or [])
    window = None
    for step in steps:
        # New clips are tracked on the GPU with the node as it is now: the
        # record of what an earlier GPU pass used doesn't apply (memory/69).
        (step.get("config") or {}).pop("_gpu_mot", None)
        if step.get("block_type") in ("input.video", "input.photo"):
            cfg = step.setdefault("config", {})
            cfg.pop("video_id", None)
            start, end = cfg.pop("start_seconds", None), cfg.pop("end_seconds", None)
            if start is not None or end is not None:
                start = float(start or 0)
                window = (start, float(end) - start if end is not None else None)
    return first.pipeline, steps, window


def check_credits(user, steps):
    """Refuse (``QuotaExceeded``) GPU work these steps would queue that doesn't
    fit the user's credits. The clips are the ones bound to the input steps."""
    from apps.accounts import quota
    from apps.videos.models import Video

    ids = [(s.get("config") or {}).get("video_id") for s in steps or []
           if s.get("block_type") in ("input.video", "input.photo")]
    videos = list(Video.everything.filter(pk__in=[i for i in ids if i]))
    return quota.check(user, quota.pipeline_work(steps, videos))


def start_run(run, steps=None, fresh=False, checked=False):
    """Kick a freshly-created run: freeze steps, init status, advance.

    Checks credits first unless the caller already did for this launch
    (``checked``, as ``launch_batch`` does for the whole batch). When they don't
    fit, the run is deleted and ``QuotaExceeded`` raised: nothing started.

    ``steps`` overrides the pipeline's steps for this run (e.g. with a specific
    video injected); defaults to the pipeline's saved steps.

    ``fresh`` records that this run must not read the GPU result cache. The
    cache is keyed on the clip and the job config, NOT on the analyzer build, so
    a re-run after a GPU-side fix would otherwise return the old result and
    report success — the fix never exercised, and nothing on screen saying so.
    Stored on the run rather than passed down, because ``advance_run`` is
    re-entered later by the poller with no memory of how the run started. It is
    a FIELD, not a context key: context is iterated as {step_id: output} in
    several places, and a non-dict value in there breaks them.
    """
    run.steps = steps if steps is not None else (run.pipeline.steps or [])
    if not checked:
        from apps.accounts import quota
        try:
            check_credits(run.user, run.steps)
        except quota.QuotaExceeded:
            run.delete()
            raise
    run.step_status = {s["id"]: PipelineRun.STEP_PENDING for s in run.steps if s.get("id")}
    run.context = {}
    run.fresh = fresh
    run.status = PipelineRun.Status.RUNNING
    run.started_at = timezone.now()
    run.save(update_fields=["steps", "step_status", "context", "status",
                            "started_at", "fresh"])
    advance_run(run.pk)


def advance_run(run_pk, skip_locked=False):
    """Advance a run as far as it can go right now (transactional + idempotent).

    ``skip_locked``: if another worker is advancing the run right now, leave it
    to them rather than wait (the reconciler, memory/92)."""
    with transaction.atomic():
        run = (PipelineRun.objects.select_for_update(skip_locked=skip_locked)
               .filter(pk=run_pk).first())
        if run is None:
            return
        if run.is_terminal:
            return

        steps = run.steps or []
        status = dict(run.step_status or {})
        context = dict(run.context or {})
        by_index = list(enumerate(steps))

        progressed = True
        while progressed:
            progressed = False
            for index, step in by_index:
                sid = step.get("id")
                if not sid:
                    continue
                state = status.get(sid, PipelineRun.STEP_PENDING)
                if state in (PipelineRun.STEP_DONE, PipelineRun.STEP_FAILED, PipelineRun.STEP_RUNNING):
                    continue

                ups = executors.upstream_ids(step, steps, index)
                # Cascade failure: a failed dependency fails this step.
                if any(status.get(u) == PipelineRun.STEP_FAILED for u in ups):
                    status[sid] = PipelineRun.STEP_FAILED
                    context[sid] = {"error": "Upstream step failed."}
                    progressed = True
                    continue
                # Not ready until every dependency is done.
                if not all(status.get(u) == PipelineRun.STEP_DONE for u in ups):
                    continue

                block = get_block(step.get("block_type", "")) or {}
                backend = block.get("backend", "local")

                if backend == "gpu":
                    # Reuse an identical GPU step's cached output (skips SageMaker),
                    # unless this run was launched fresh — see start_run.
                    key = _gpu_cache_key(run, step, context, index)
                    cached = (_cached_step(run, step, context, index, key)
                              if key and not run.fresh else None)
                    if cached and _empty_photo_result(run, step, context, index, cached.output):
                        cached.delete()     # cached before the worker could do photos
                        cached = None
                    if cached:
                        out = dict(cached.output)
                        out["_cache_key"] = key
                        out["_cached"] = True
                        context[sid] = out
                        status[sid] = PipelineRun.STEP_DONE
                        progressed = True
                        continue

                    result_state, output = executors.submit_gpu_step(run, step, context, index)
                    if key:
                        output["_cache_key"] = key   # so on_job_finished can persist it
                    context[sid] = output
                    if result_state == "submitted":
                        status[sid] = PipelineRun.STEP_RUNNING   # parks the run
                    elif result_state == "done":
                        status[sid] = PipelineRun.STEP_DONE
                        _persist_step_result(run.user, key, step.get("block_type", ""), output)
                    else:
                        status[sid] = PipelineRun.STEP_FAILED
                    progressed = True
                else:
                    output = executors.run_local_step(step, run, context, index)
                    context[sid] = output
                    status[sid] = (
                        PipelineRun.STEP_FAILED if output.get("error") else PipelineRun.STEP_DONE
                    )
                    progressed = True

        run.step_status = status
        run.context = context
        _finalize_if_terminal(run, steps, status)
        run.save()


def cancel_run(run_pk, message):
    """Stop a run where it is: every step not yet done fails with ``message``.

    For a batch cancel (memory/49). Done steps keep their output; a step whose
    GPU job was cancelled already failed through on_job_finished, so this only
    reaches what was still pending. Idempotent.
    """
    with transaction.atomic():
        try:
            run = PipelineRun.objects.select_for_update().get(pk=run_pk)
        except PipelineRun.DoesNotExist:
            return
        if run.is_terminal:
            return
        steps = run.steps or []
        status = dict(run.step_status or {})
        context = dict(run.context or {})
        for step in steps:
            sid = step.get("id")
            if not sid or status.get(sid) in (PipelineRun.STEP_DONE, PipelineRun.STEP_FAILED):
                continue
            status[sid] = PipelineRun.STEP_FAILED
            context[sid] = {**(context.get(sid) or {}), "error": message}
        run.step_status = status
        run.context = context
        _finalize_if_terminal(run, steps, status)
        run.save()


def _finalize_if_terminal(run, steps, status):
    """Mark the run completed/failed once every step reaches a terminal state."""
    states = [status.get(s.get("id"), PipelineRun.STEP_PENDING) for s in steps if s.get("id")]
    if not states:
        run.status = PipelineRun.Status.FAILED
        run.error_message = "Pipeline has no steps."
    elif all(st in (PipelineRun.STEP_DONE, PipelineRun.STEP_FAILED) for st in states):
        any_failed = any(st == PipelineRun.STEP_FAILED for st in states)
        run.status = PipelineRun.Status.FAILED if any_failed else PipelineRun.Status.COMPLETED
    else:
        return  # still has RUNNING/PENDING work — stay RUNNING

    run.completed_at = timezone.now()
    if run.started_at:
        run.execution_time_ms = int(
            (run.completed_at - run.started_at).total_seconds() * 1000
        )
    if run.status == PipelineRun.Status.COMPLETED:
        # Job counts are the pipeline's, never the worker's (memory/60).
        try:
            from .recount import sync_job_counts

            sync_job_counts(run)
        except Exception:  # noqa: BLE001 - a count must never fail a run
            logger.exception("could not copy run %s counts to its job", run.pk)
        if any(isinstance(out, dict) and (out.get("tubes") or {}).get("state") == "pending"
               for out in (run.context or {}).values()):
            # Its tubes are found by the recount worker, which then counts it
            # (memory/82): queued once this run is saved.
            from . import recount
            pk = run.pk
            transaction.on_commit(lambda: recount.queue([pk]))
        elif _tracks_from_a_confidence(run):
            # The worker tracked every detection it saved; the MOT node tracks
            # only those from its confidence up (memory/86). The recount
            # re-tracks it on the web, once this run is saved.
            from . import recount
            pk = run.pk
            transaction.on_commit(lambda: recount.queue([pk]))
    if run.rerun_votes and run.status in (PipelineRun.Status.COMPLETED, PipelineRun.Status.FAILED):
        # Re-run on the GPU by Update (memory/76): its votes were cast on the
        # old tracks, so they follow by time to the new events.
        _move_rerun_votes(run)


def _tracks_from_a_confidence(run) -> bool:
    """Whether a BeeTrack MOT node of the run sets a confidence floor."""
    from .executors import tracker_settings

    return any(s.get("block_type") == "track.mot"
               and (tracker_settings(s.get("config") or {}).get("min_confidence") or 0) > 0
               for s in run.steps or [])


def _move_rerun_votes(run):
    from .aggregate import run_gpu_result
    from .retrack import votes

    PipelineRun.objects.filter(pk=run.pk).update(rerun_votes=False)
    run.rerun_votes = False
    if run.status != PipelineRun.Status.COMPLETED:
        return
    try:
        fps = ((run_gpu_result(run) or {}).get("summary_stats") or {}).get("video_fps")
        votes.move_votes(run, fps, same_tracks=False)
    except Exception:  # noqa: BLE001 - votes stay put (shown as no longer detected)
        logger.exception("could not move votes after the GPU re-run of %s", run.pk)


def reconcile_user_runs(user, limit=50):
    """Re-drive in-flight runs whose GPU jobs already resolved.

    A run only advances when the job poller fires ``on_job_finished`` at the
    moment of transition — a missed notification (deploy restart mid-poll, a
    job cancelled/failed before the hook handled it) left the run "Running"
    forever. This replays the hook for any running step whose Job is terminal,
    and fails steps whose Job row vanished. Idempotent; never raises.

    A run with steps pending and none running was stopped between saving its
    GPU step and running the steps after it on the web (a worker killed or
    restarted, memory/92): nothing else would ever pick it up, so it is
    advanced here.
    """
    from apps.analysis.models import Job

    from . import runsummary

    try:
        # Only each running step's job id is read: the slim copy (memory/76).
        # Oldest first: a big batch's newest runs are all still queued, and the
        # ones with a job to finish are the ones that started first.
        runs = runsummary.slim_runs(PipelineRun.objects.filter(
            user=user,
            status__in=[PipelineRun.Status.PENDING, PipelineRun.Status.RUNNING],
        ).order_by("started_at")[:limit])
        for run in runs:
            states = [run.step_state(s.get("id")) for s in (run.steps or []) if s.get("id")]
            if PipelineRun.STEP_PENDING in states and PipelineRun.STEP_RUNNING not in states:
                try:
                    advance_run(run.pk, skip_locked=True)
                except Exception:  # one run must not stop the others
                    logger.exception("could not advance stalled run %s", run.pk)
                continue
            for step in (run.steps or []):
                sid = step.get("id")
                if run.step_state(sid) != PipelineRun.STEP_RUNNING:
                    continue
                out = (run.context or {}).get(sid) or {}
                job_pk = out.get("job_id")
                if not job_pk:
                    continue  # local step mid-execution / job not yet spawned
                job = Job.objects.filter(pk=job_pk).first()
                if job is None:
                    _fail_step(run.pk, sid, "The analysis job for this step no longer exists.")
                elif job.status in ("completed", "failed", "cancelled"):
                    on_job_finished(job)
    except Exception:  # reconciliation must never break the caller
        logger.exception("reconcile_user_runs failed for user %s", getattr(user, "pk", "?"))


def _fail_step(run_pk, step_id, message):
    """Mark one step failed and let the state machine finish the run."""
    with transaction.atomic():
        try:
            run = PipelineRun.objects.select_for_update().get(pk=run_pk)
        except PipelineRun.DoesNotExist:
            return
        status = dict(run.step_status or {})
        context = dict(run.context or {})
        context[step_id] = {"error": message}
        status[step_id] = PipelineRun.STEP_FAILED
        run.step_status = status
        run.context = context
        run.save(update_fields=["step_status", "context"])
    advance_run(run_pk)


def on_job_finished(job):
    """Poller hook: an ``analysis.Job`` tagged with a pipeline run has finished.

    Records the step's output from the job result and advances the run. Safe to call
    for every finished job — it no-ops for non-pipeline jobs. Never raises into the
    poller.
    """
    try:
        config = getattr(job, "config", None) or {}
        run_id = config.get("pipeline_run_id")
        step_id = config.get("pipeline_step_id")
        if not run_id or not step_id:
            return

        with transaction.atomic():
            try:
                run = PipelineRun.objects.select_for_update().get(pk=run_id)
            except PipelineRun.DoesNotExist:
                return

            status = dict(run.step_status or {})
            context = dict(run.context or {})
            job_status = getattr(job, "status", "")
            # Only the job this step is waiting on (memory/76). The run page's
            # poll calls this for every finished job of the run, every few
            # seconds: an applied one rewrote the whole run each time, and a
            # clip run again in place has its old job too, whose result must
            # never land on the new step.
            if (status.get(step_id) != PipelineRun.STEP_RUNNING
                    or (context.get(step_id) or {}).get("job_id") != job.pk):
                return

            result = _job_result_summary(job) if job_status == "completed" else {}
            if (job_status == "completed" and config.get("task") == "detect_photo"
                    and not (result.get("summary_stats") or {}).get("photo")):
                # A worker without the detect_photo task treats the photo as a
                # clip and "completes" with nothing. Caching that would serve the
                # empty answer to every rerun, so it is a failure instead.
                job_status = "failed"
                job.error_message = ("The GPU worker returned no photo result — it is "
                                     "running an image without photo detection. Deploy "
                                     "the current GPU image, then rerun.")

            if job_status == "completed":
                out = dict(context.get(step_id, {}))
                out.update({"result": result, "pending": False, "job_id": job.pk})
                context[step_id] = out
                status[step_id] = PipelineRun.STEP_DONE
                # Cache the (expensive) GPU output for reuse by future runs.
                block_type = next((s.get("block_type", "") for s in (run.steps or [])
                                   if s.get("id") == step_id), "")
                _persist_step_result(run.user, out.get("_cache_key"), block_type, out)
            elif job_status in ("failed", "cancelled"):
                context[step_id] = {
                    "error": getattr(job, "error_message", "") or "GPU job failed.",
                    "job_id": job.pk,
                }
                status[step_id] = PipelineRun.STEP_FAILED
            else:
                return  # not a terminal job status; ignore

            run.step_status = status
            run.context = context
            run.save(update_fields=["step_status", "context"])

        # Continue the state machine outside the first transaction.
        advance_run(run.pk)
    except Exception:  # the poller must never break on a pipeline hook
        logger.exception("on_job_finished hook failed for job %s", getattr(job, "pk", "?"))


def _job_result_summary(job):
    """Pull the JobResult fields a downstream step might read into a plain dict."""
    from apps.analysis.models import JobResult

    result = JobResult.objects.filter(job_id=job.pk).first()
    if result is None:
        return {}
    fields = (
        "foraging_trip_count", "avg_trip_duration_sec", "foraging_trips_csv_path",
        "tracking_csv_path", "detections_csv_path",
        "events_csv_path", "unique_tracks", "entry_count",
        "exit_count", "nest_count", "total_events", "interaction_count",
        "interactions_csv_path", "crops_csv_path",
        "annotated_video_path", "summary_stats",
    )
    return {f: getattr(result, f, None) for f in fields}
