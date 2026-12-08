"""Frame sampling on the GPU endpoint: dispatch batches, collect results.

With ``SAMPLING_BACKEND=sagemaker`` sampled clips never decode in the web
process. Queued ``FrameSamplingTask`` rows are claimed into ``SamplingBatch``es
and sent to the SAM 3 endpoint's ``sample_label`` task, which samples and
pre-labels each clip in one pass (sagemaker_backend/inference.py,
memory/38_sampling_on_sagemaker.md). The reconciler tick drives it all:
``dispatch`` → ``collect`` → ``recover``.

Safe with several web processes (every gunicorn worker runs the reconciler,
App Runner runs several instances, deploys overlap them):

* tasks are claimed with a conditional UPDATE (QUEUED → PROCESSING, batch set),
  so each task lands in exactly one batch;
* a batch is collected only by the process that moves it INVOKED → COLLECTING;
* each task's results are applied only while it is still PROCESSING in *that*
  batch — a cancelled or superseded task is skipped, and collecting twice
  changes nothing.

The in-flight cap is soft: two processes may overshoot it by a batch each.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from .models import Annotation, FrameSamplingTask, SamplingBatch

logger = logging.getLogger(__name__)

METHOD = "sample_label"
INVOCATION_TIMEOUT_S = 1800          # SageMaker writes a failure record past this
REQUEST_TTL_S = 3 * 3600             # …or if the request waited in the queue this long
NEVER_INVOKED_AFTER = timedelta(minutes=10)
NO_ANSWER_AFTER = timedelta(seconds=REQUEST_TTL_S + INVOCATION_TIMEOUT_S) + timedelta(minutes=30)
MAX_ATTEMPTS = 2
ARCHIVED_MESSAGE = ("This clip is archived in cold storage and can't be read until it "
                    "is restored.")

# A big sample (memory/87). Up to SMALL_SAMPLE frames a clip is the usual
# pass: one stretch of the clip, SAMPLING_CANDIDATES candidates. More scans the
# whole clip with about OVERSAMPLE times as many candidates as frames wanted
# (not every candidate has a moving insect), cut into pieces small enough for
# one GPU call: SAM 3 takes ~0.58 s a frame per class (memory/38 §6), so a
# piece of 1,200 one-class candidates is ~12 minutes against a 30-minute limit.
SMALL_SAMPLE = 30
MAX_FRAMES_PER_CLIP = 10000
OVERSAMPLE = 2
PIECE_CANDIDATES = 1200


def enabled() -> bool:
    return getattr(settings, "SAMPLING_BACKEND", "local") == "sagemaker"


def params_for(classes, max_frames=20, min_gap_s=0.5, roi="device", replace=True,
               labeler=None) -> dict:
    """Task params for GPU sample-and-pre-label (method ``sample_label``).

    ``labeler`` is ``labelers.from_post``'s result. A YOLO labeler replaces
    ``classes`` with the project classes its map lands on, and carries the
    model and the map (memory/57)."""
    params = {"method": METHOD, "classes": [c for c in (classes or []) if c],
              "max_frames": max(1, min(int(max_frames), MAX_FRAMES_PER_CLIP)),
              "min_gap_s": float(min_gap_s), "roi": "frame" if roi == "frame" else "device",
              "replace": bool(replace),
              "scan_seconds": max(0, int(getattr(settings, "SAMPLING_SCAN_SECONDS", 60)))}
    if labeler and labeler.get("labeler") == "yolo":
        class_map = labeler["class_map"]
        params.update(detector="yolo", model_key=labeler.get("model_key") or "",
                      model_name=labeler.get("model_name") or "", class_map=class_map,
                      classes=sorted(set(class_map.values())))
    return params


def most_frames(video, min_gap_s) -> int | None:
    """The most frames a clip can give at ``min_gap_s`` apart, or None when
    its length isn't known."""
    seconds = float(getattr(video, "duration_seconds", 0) or 0)
    return max(1, int(seconds / max(float(min_gap_s), 0.04))) if seconds > 0 else None


def per_clip(total, videos, min_gap_s) -> int:
    """Frames per clip for ``total`` across ``videos``: an even share, more
    from the clips that can give more when short ones can't take theirs."""
    videos = list(videos)
    if not videos:
        return 0
    caps = sorted(most_frames(v, min_gap_s) or MAX_FRAMES_PER_CLIP for v in videos)
    left, n = int(total), len(caps)
    for i, cap in enumerate(caps):
        share = -(-left // (n - i))
        if cap >= share:
            return min(share, MAX_FRAMES_PER_CLIP)
        left -= cap
    return min(caps[-1], MAX_FRAMES_PER_CLIP)


def plan(video, params) -> list:
    """The task params for sampling ``video``: one task as always, or — for a
    big sample — one per piece of the clip, each its own GPU call (``solo``)
    with its share of the frames, the candidates for them and its seconds."""
    want = int(params.get("max_frames") or 20)
    cap = most_frames(video, params.get("min_gap_s", 0.5))
    if cap is not None:
        want = min(want, cap)
    if want <= SMALL_SAMPLE:
        return [{**params, "max_frames": want}]
    classes = max(1, len(params.get("classes") or []))
    candidates = want * OVERSAMPLE
    per_piece = max(100, PIECE_CANDIDATES // classes)
    pieces = -(-candidates // per_piece)
    seconds = float(getattr(video, "duration_seconds", 0) or 0)
    if seconds <= 0:
        pieces = 1                       # length unknown: one pass over the whole clip
    out = []
    for i in range(pieces):
        frames = want // pieces + (1 if i < want % pieces else 0)
        out.append({**params, "max_frames": frames, "candidates": -(-candidates // pieces),
                    "scan_seconds": 0, "solo": True, "piece": [i + 1, pieces],
                    "start_s": round(seconds * i / pieces, 3) if seconds > 0 else 0.0,
                    "end_s": (round(seconds * (i + 1) / pieces, 3)
                              if seconds > 0 and i + 1 < pieces else None),
                    # Clip-equivalents of GPU work, for the estimate (quota).
                    "units": round(-(-candidates // pieces) * classes / settings.SAMPLING_CANDIDATES, 2)})
    return out


def units(task_params) -> float:
    """What a task counts as in the sampling estimate: a usual clip is 1."""
    return float(task_params.get("units") or 1)


def without_roi(videos) -> list:
    """Names of the sites (or units, or clips) among ``videos`` with no ROI
    drawn: their motion is scored on the whole frame, where leaves and
    shadows move too."""
    from apps.devices.layouts import layout_for_video
    from apps.videos.models import Layout

    videos = list(videos)
    own = set(Layout.objects.filter(video__in=[v.pk for v in videos])
              .values_list("video_id", flat=True))
    seen, missing = {}, []
    for v in videos:
        key = ("clip", v.pk) if v.pk in own else ("site", v.site_id, v.device_id)
        if key not in seen:
            layout = layout_for_video(v)
            seen[key] = bool(layout.get("roi_override") or layout.get("roi_polygon"))
            if not seen[key]:
                name = (v.site.name if v.site_id else
                        (v.device.name if v.device_id else v.title))
                if name not in missing:
                    missing.append(name)
    return missing


def labeler_note(params) -> str:
    """"bee, wasp" for SAM 3; "Model X (bee → insect)" for a YOLO model."""
    if (params or {}).get("detector") == "yolo":
        from . import labelers
        return labelers.describe({"labeler": "yolo", "model_name": params.get("model_name"),
                                  "class_map": params.get("class_map") or {}})
    return ", ".join((params or {}).get("classes") or [])


def start(tasks) -> None:
    """Hand newly created tasks to whichever backend samples them."""
    from . import sampling
    for task in tasks:
        if (task.params or {}).get("method") == METHOD:
            continue            # stays QUEUED; the reconciler's dispatch() sends it
        sampling.spawn_sampling_async(task.pk)


def supersede(project, video_ids) -> int:
    """A clip being sampled again cancels its older queued tasks."""
    return FrameSamplingTask.objects.filter(
        project=project, video_id__in=list(video_ids),
        status=FrameSamplingTask.Status.QUEUED,
    ).update(status=FrameSamplingTask.Status.CANCELLED, completed_at=timezone.now())


# ── dispatch ────────────────────────────────────────────────────────────────

def _in_flight() -> int:
    return SamplingBatch.objects.filter(status__in=[
        SamplingBatch.Status.CLAIMED, SamplingBatch.Status.INVOKED,
        SamplingBatch.Status.COLLECTING]).count()


def _claim_batch():
    """Reserve one batch of queued tasks sharing the same params, or None."""
    queued = FrameSamplingTask.objects.filter(
        status=FrameSamplingTask.Status.QUEUED, params__method=METHOD)
    first = queued.order_by("created_at").first()
    if first is None:
        return None, []
    size = 1 if (first.params or {}).get("solo") else max(1, settings.SAMPLING_BATCH_CLIPS)
    same = queued.filter(params=first.params).order_by("created_at")
    ids = list(same.values_list("pk", flat=True)[:size])
    batch = SamplingBatch.objects.create(
        batch_id=f"sl-{uuid.uuid4().hex[:16]}", params=first.params or {})
    batch.result_key = f"sampling-results/{batch.batch_id}.json"
    batch.save(update_fields=["result_key"])
    claimed = FrameSamplingTask.objects.filter(
        pk__in=ids, status=FrameSamplingTask.Status.QUEUED,
    ).update(status=FrameSamplingTask.Status.PROCESSING, batch=batch,
             started_at=timezone.now())
    tasks = list(FrameSamplingTask.objects.filter(batch=batch)
                 .select_related("video", "video__device").order_by("created_at", "pk"))
    if not claimed or not tasks:
        SamplingBatch.objects.filter(pk=batch.pk).update(
            status=SamplingBatch.Status.FAILED, error="nothing claimed",
            finished_at=timezone.now())
        return None, []
    return batch, tasks


def _clip_payload(task) -> dict | None:
    """The GPU's view of one clip, or None if the GPU can't read it."""
    from apps.devices.layouts import layout_for_video

    video = task.video
    blob = video.storage_key or ""
    if not blob or blob.startswith("s3://"):
        FrameSamplingTask.objects.filter(pk=task.pk).update(
            status=FrameSamplingTask.Status.FAILED, completed_at=timezone.now(),
            error_message=("This video still lives in an external bucket. Open it in "
                           "the editor once to ingest it, then sample."))
        return None
    roi = polygon = None
    if (task.params or {}).get("roi") == "device":   # its clip, site or unit layout
        layout = layout_for_video(video)
        roi, polygon = layout["roi_override"], layout["roi_polygon"]
    params = task.params or {}
    clip = {"task_id": task.pk, "video_blob_path": blob,
            "max_frames": params.get("max_frames", 20),
            "roi": roi, "polygon": polygon}
    if params.get("piece"):
        # One piece of a big sample (plan): its seconds and its candidates.
        clip.update(start_s=params.get("start_s", 0.0), end_s=params.get("end_s"),
                    candidates=params.get("candidates"))
    return clip


def _invoke(batch, clips) -> None:
    import boto3
    from botocore.config import Config

    from . import labelers

    params = batch.params or {}
    payload = {
        "task": METHOD, "batch_id": batch.batch_id, "job_id": batch.batch_id,
        "result_bucket": settings.SAGEMAKER_OUTPUT_BUCKET, "result_key": batch.result_key,
        "classes": params.get("classes") or ["bee"],
        "confidence": labelers.SAM3_CONFIDENCE, "candidates": settings.SAMPLING_CANDIDATES,
        "min_gap_s": params.get("min_gap_s", 0.5), "clips": clips,
        "scan_seconds": params.get("scan_seconds", 0),
    }
    if params.get("detector") == "yolo":
        # YOLO keeps boxes of the model's own classes; _write_frames renames
        # them onto the project's through the map.
        payload.update(detector_kind="yolo", classes=list(params.get("class_map") or {}),
                       confidence=labelers.YOLO_CONFIDENCE)
        if params.get("model_key"):
            payload["custom_bee_model_path"] = params["model_key"]
    region = getattr(settings, "AWS_REGION", "us-east-1")
    cfg = Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2})

    def _invoke_sagemaker():
        key = f"sampling/{batch.batch_id}.json"
        boto3.client("s3", region_name=region, config=cfg).put_object(
            Bucket=settings.SAGEMAKER_INPUT_BUCKET, Key=key,
            Body=json.dumps(payload).encode("utf-8"), ContentType="application/json")
        resp = boto3.client("sagemaker-runtime", region_name=region, config=cfg).invoke_endpoint_async(
            EndpointName=settings.SAGEMAKER_SAM3_ENDPOINT_NAME,
            InputLocation=f"s3://{settings.SAGEMAKER_INPUT_BUCKET}/{key}",
            ContentType="application/json", InferenceId=batch.batch_id,
            InvocationTimeoutSeconds=INVOCATION_TIMEOUT_S, RequestTTLSeconds=REQUEST_TTL_S)
        out = resp["OutputLocation"]
        return out, resp.get("FailureLocation") or out.replace(".out", ".failure")

    from apps.analysis import gpu_transport
    sent = gpu_transport.send(
        batch.batch_id, payload, settings.SAGEMAKER_SAM3_ENDPOINT_NAME, _invoke_sagemaker,
        sm_invoke={"InvocationTimeoutSeconds": INVOCATION_TIMEOUT_S,
                   "RequestTTLSeconds": REQUEST_TTL_S})
    SamplingBatch.objects.filter(pk=batch.pk, status=SamplingBatch.Status.CLAIMED).update(
        status=SamplingBatch.Status.INVOKED, invoked_at=timezone.now(),
        output_uri=sent.output_uri, failure_uri=sent.failure_uri,
        params={**params, "gpu": sent.record})


def dispatch() -> int:
    """Send queued clips to the GPU in batches, up to the in-flight cap."""
    if not enabled() or not settings.SAGEMAKER_SAM3_ENDPOINT_NAME:
        return 0
    sent = 0
    room = settings.SAMPLING_MAX_BATCHES_IN_FLIGHT - _in_flight()
    while room > 0:
        with transaction.atomic():
            batch, tasks = _claim_batch()
        if batch is None:
            break
        clips = [c for c in (_clip_payload(t) for t in tasks) if c]
        if not clips:
            SamplingBatch.objects.filter(pk=batch.pk).update(
                status=SamplingBatch.Status.FAILED, error="no readable clips",
                finished_at=timezone.now())
            continue
        try:
            _invoke(batch, clips)
            sent += 1
            room -= 1
        except Exception as exc:
            # Left CLAIMED: recover() re-queues it after NEVER_INVOKED_AFTER.
            logger.exception("sampling batch %s invoke failed", batch.batch_id)
            SamplingBatch.objects.filter(pk=batch.pk).update(error=str(exc)[:500])
            break
    return sent


# ── collect ─────────────────────────────────────────────────────────────────

def _read(s3, uri_or_key, bucket=None):
    from urllib.parse import urlparse
    from botocore.exceptions import ClientError

    if bucket is None:
        u = urlparse(uri_or_key)
        bucket, key = u.netloc, u.path.lstrip("/")
    else:
        key = uri_or_key
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as e:
        if e.response.get("Error", {}).get("Code", "") in ("NoSuchKey", "404", "NotFound"):
            return None
        raise


def _friendly(error: str) -> str:
    if "InvalidObjectState" in (error or "") or "storage class" in (error or "").lower():
        return ARCHIVED_MESSAGE
    return error or "Sampling failed."


def _write_frames(task, clip) -> int:
    """Upsert the clip's pre-labelled frames. Frames a person reviewed or
    labelled keep their boxes; only a missing image path is filled in."""
    classes = task.project.classes or []
    class_id = {c: i for i, c in enumerate(classes)}
    picked = {f["n"] for f in clip.get("frames", [])}
    if (task.params or {}).get("replace"):
        (Annotation.objects.filter(project=task.project, video=task.video, sampled_only=True,
                                   reviewed=False, boxes=[])
         .exclude(frame_number__in=picked).delete())
    from . import labelers

    class_map = (task.params or {}).get("class_map") or {}
    written = 0
    for f in clip.get("frames", []):
        boxes = [{**b, "class_id": class_id[b["class"]]}
                 for b in labelers.map_boxes(f.get("boxes", []), class_map)
                 if b.get("class") in class_id]
        existing = Annotation.objects.filter(project=task.project, video=task.video,
                                             frame_number=f["n"]).first()
        if existing and (existing.reviewed or existing.boxes):
            if not existing.frame_image_path:
                Annotation.objects.filter(pk=existing.pk).update(frame_image_path=f["key"])
            written += 1
            continue
        if existing:
            Annotation.objects.filter(pk=existing.pk).update(
                boxes=boxes, frame_image_path=f["key"], image_width=f.get("w", 1920),
                image_height=f.get("h", 1080), sampled_only=False)
        else:
            Annotation.objects.create(
                project=task.project, video=task.video, frame_number=f["n"], boxes=boxes,
                frame_image_path=f["key"], image_width=f.get("w", 1920),
                image_height=f.get("h", 1080), sampled_only=False)
        written += 1
    return written


def _apply(batch, clip) -> bool:
    """Apply one clip's result if its task still belongs to this batch.
    Returns True when the clip completed (only those are charged)."""
    task_id = clip.get("task_id")
    with transaction.atomic():
        task = (FrameSamplingTask.objects.select_for_update()
                .select_related("project", "video", "user")
                .filter(pk=task_id, batch=batch, status=FrameSamplingTask.Status.PROCESSING)
                .first())
        if task is None:
            return False          # cancelled, superseded, or already collected
        if clip.get("error"):
            FrameSamplingTask.objects.filter(pk=task.pk).update(
                status=FrameSamplingTask.Status.FAILED, completed_at=timezone.now(),
                error_message=_friendly(clip["error"])[:500])
            return False
        written = _write_frames(task, clip)
        FrameSamplingTask.objects.filter(pk=task.pk).update(
            status=FrameSamplingTask.Status.COMPLETED, completed_at=timezone.now(),
            frames_written=written, motion=clip.get("motion"), timing=_timing(clip))
    return True


def _timing(clip) -> dict:
    t = {k: v for k, v in (clip.get("seconds") or {}).items() if isinstance(v, (int, float))}
    if clip.get("total_frames") is not None:
        t["frames_decoded"] = clip["total_frames"]
    if clip.get("candidates") is not None:
        t["candidates"] = clip["candidates"]
    return t


def _clip_seconds(clip) -> float:
    """A clip's own wall time on the GPU: download, scan and detect, upload."""
    return float(sum(v for v in (clip.get("seconds") or {}).values() if isinstance(v, (int, float))))


def shares(result) -> tuple:
    """``(batch_seconds, {task_id: seconds})``: the batch's handler time
    (memory/58), split across its clips by their own wall time. Clips run
    three at a time on one GPU, so their wall times overlap and add up to more
    than the batch; the handler's ``execution_seconds`` is what the instance
    was held for. A result without it (older images) bills the clips' summed
    scan time, as before."""
    clips = result.get("clips") or []
    weights = {c.get("task_id"): _clip_seconds(c) for c in clips}
    total = result.get("execution_seconds")
    if not total:
        total = sum(float((c.get("seconds") or {}).get("scan_and_detect") or 0) for c in clips)
    total = float(total or 0)
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        even = total / len(clips) if clips else 0.0
        return total, {tid: even for tid in weights}
    return total, {tid: total * w / weight_sum for tid, w in weights.items()}


def _charge(batch, seconds_by_owner, clips_by_owner=None) -> None:
    """One charge per (user, project) in the batch."""
    from apps.accounts import quota
    for (user_id, project_id), secs in seconds_by_owner.items():
        if secs <= 0:
            continue
        try:
            quota.charge(user_id, "sampling", secs, quota.SAM3_INSTANCE, "sampling_batch",
                         f"{batch.batch_id}:{user_id}:{project_id}",
                         units=(clips_by_owner or {}).get((user_id, project_id), 0),
                         project=project_id)
        except Exception:
            logger.exception("sampling batch %s credit charge failed", batch.batch_id)


def _retry_or_fail(batch, reason: str) -> None:
    """The whole batch failed: each clip goes back alone, up to MAX_ATTEMPTS."""
    for task in FrameSamplingTask.objects.filter(batch=batch, status=FrameSamplingTask.Status.PROCESSING):
        if task.attempts + 1 < MAX_ATTEMPTS:
            FrameSamplingTask.objects.filter(pk=task.pk, batch=batch).update(
                status=FrameSamplingTask.Status.QUEUED, batch=None, attempts=task.attempts + 1,
                params={**(task.params or {}), "solo": True})
        else:
            FrameSamplingTask.objects.filter(pk=task.pk, batch=batch).update(
                status=FrameSamplingTask.Status.FAILED, attempts=task.attempts + 1,
                completed_at=timezone.now(), error_message=_friendly(reason)[:500])
    SamplingBatch.objects.filter(pk=batch.pk).update(
        status=SamplingBatch.Status.FAILED, error=reason[:1000], finished_at=timezone.now())


def _fail_over(batch) -> bool:
    """Stranded on EC2 with no capacity: move the batch to the SAM 3 endpoint
    (memory/94). True when its record changed."""
    from apps.analysis import gpu_transport

    params = batch.params or {}
    try:
        moved = gpu_transport.fail_over_if_due(params.get("gpu"))
    except Exception:  # noqa: BLE001
        logger.exception("sampling batch %s failover failed", batch.batch_id)
        return False
    if moved is None:
        return False
    upd = {"params": {**params, "gpu": moved.record}}
    if moved.output_uri:
        upd.update(output_uri=moved.output_uri, failure_uri=moved.failure_uri)
    SamplingBatch.objects.filter(pk=batch.pk, status=SamplingBatch.Status.INVOKED).update(**upd)
    return True


def collect(limit: int = 20) -> int:
    """Write the results of finished batches. Idempotent; never raises."""
    import boto3
    from botocore.config import Config

    batches = list(SamplingBatch.objects.filter(status=SamplingBatch.Status.INVOKED)
                   .order_by("invoked_at")[:limit])
    if not batches:
        return 0
    s3 = boto3.client("s3", region_name=getattr(settings, "AWS_REGION", "us-east-1"),
                      config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}))
    done = 0
    for batch in batches:
        try:
            body = (_read(s3, batch.result_key, settings.SAGEMAKER_OUTPUT_BUCKET)
                    or (_read(s3, batch.output_uri) if batch.output_uri else None))
            failure = None if body else (_read(s3, batch.failure_uri) if batch.failure_uri else None)
            if body is None and failure is None:
                if _fail_over(batch):
                    continue
                if batch.invoked_at and timezone.now() - batch.invoked_at > NO_ANSWER_AFTER:
                    if SamplingBatch.objects.filter(pk=batch.pk, status=SamplingBatch.Status.INVOKED).update(
                            status=SamplingBatch.Status.COLLECTING):
                        _retry_or_fail(batch, "No result from the GPU endpoint.")
                        done += 1
                continue
            if not SamplingBatch.objects.filter(pk=batch.pk, status=SamplingBatch.Status.INVOKED).update(
                    status=SamplingBatch.Status.COLLECTING):
                continue        # another process has it
            if failure is not None:
                _retry_or_fail(batch, failure.decode("utf-8", "replace"))
                done += 1
                continue
            result = json.loads(body)
            batch_secs, share = shares(result)
            seconds_by_owner, clips_by_owner = {}, {}
            owners, task_units, applied = {}, {}, 0
            for pk, uid, proj, tparams in FrameSamplingTask.objects.filter(
                    batch=batch).values_list("pk", "user_id", "project_id", "params"):
                owners[pk], task_units[pk] = (uid, proj), units(tparams or {})
            for clip in result.get("clips") or []:
                tid = clip.get("task_id")
                if not _apply(batch, clip) or tid not in owners:
                    continue      # failed or skipped clips: their share isn't billed
                secs = share.get(tid, 0.0)
                FrameSamplingTask.objects.filter(pk=tid).update(gpu_seconds=secs)
                owner = owners[tid]
                seconds_by_owner[owner] = seconds_by_owner.get(owner, 0.0) + secs
                clips_by_owner[owner] = clips_by_owner.get(owner, 0) + task_units[tid]
                applied += 1
            # Clips the GPU never mentioned (shouldn't happen): back in the queue.
            _retry_or_fail_leftovers(batch)
            SamplingBatch.objects.filter(pk=batch.pk).update(
                status=SamplingBatch.Status.COLLECTED, finished_at=timezone.now(),
                gpu_seconds=batch_secs,
                clips_completed=applied)
            _charge(batch, seconds_by_owner, clips_by_owner)
            done += 1
        except Exception:
            logger.exception("collecting sampling batch %s failed", batch.batch_id)
    return done


def _retry_or_fail_leftovers(batch) -> None:
    left = FrameSamplingTask.objects.filter(batch=batch, status=FrameSamplingTask.Status.PROCESSING)
    if left.exists():
        _retry_or_fail(batch, "The GPU returned no result for this clip.")


# ── recover ─────────────────────────────────────────────────────────────────

def recover() -> int:
    """Batches claimed but never invoked (a crash between the two) re-queue."""
    stale = SamplingBatch.objects.filter(status=SamplingBatch.Status.CLAIMED,
                                         claimed_at__lt=timezone.now() - NEVER_INVOKED_AFTER)
    n = 0
    for batch in stale:
        if SamplingBatch.objects.filter(pk=batch.pk, status=SamplingBatch.Status.CLAIMED).update(
                status=SamplingBatch.Status.FAILED, error=batch.error or "never invoked",
                finished_at=timezone.now()):
            FrameSamplingTask.objects.filter(batch=batch, status=FrameSamplingTask.Status.PROCESSING).update(
                status=FrameSamplingTask.Status.QUEUED, batch=None)
            n += 1
    return n


def tick() -> dict:
    """One reconciler pass. Collect always runs, so switching back to the
    local backend still drains batches already on the GPU."""
    out = {"collected": 0, "recovered": 0, "dispatched": 0}
    try:
        out["collected"] = collect()
        if enabled():
            out["recovered"] = recover()
            out["dispatched"] = dispatch()
    except Exception:
        logger.exception("sampling tick failed")
    return out


def project_status(project) -> dict:
    """Counts for the project page's sampling status line."""
    qs = FrameSamplingTask.objects.filter(project=project)
    latest_ids = (qs.order_by("video_id", "-created_at").distinct("video_id").values("pk")
                  if _supports_distinct_on() else None)
    # By clip: a big sample is several tasks (pieces) of one clip.
    counts = {s: qs.filter(status=s).values("video_id").distinct().count()
              for s in ("queued", "processing", "failed")}
    empty_qs = qs.filter(status=FrameSamplingTask.Status.COMPLETED, frames_written=0)
    if latest_ids is not None:
        empty_qs = empty_qs.filter(pk__in=latest_ids)
    counts["no_activity"] = empty_qs.count()
    return counts


def _supports_distinct_on() -> bool:
    from django.db import connection
    return connection.features.can_distinct_on_fields


__all__ = ["enabled", "params_for", "start", "supersede", "dispatch", "collect",
           "recover", "tick", "project_status"]
