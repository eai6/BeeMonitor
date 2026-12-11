import json
import logging
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.mixins import LoginRequiredMixin
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse, reverse_lazy
from django.http import Http404, HttpResponse, JsonResponse
from django.views import View
from django.views.generic import DetailView, FormView, ListView, TemplateView

from apps.videos.models import Site, Video
from config.storage import get_s3_client

from .forms import JobCreateForm
from .models import Job, JobResult, GPU_TIERS
from .pricing import price_run
from . import gpu_transport  # EC2 Batch or SageMaker (memory/94)

logger = logging.getLogger(__name__)

# The video filter and the review workspace live in apps.videos.workspace, so
# the annotation project's clip picker uses the same one rather than growing a
# second, subtly different copy. Re-exported here because the hub, the pipeline
# runner, the API and the tests all import them from this module.
from apps.videos.workspace import (  # noqa: F401
    VIDEO_FILTER_KEYS,
    _sanitize_site,
    _unsanitize_site,
    _values,
    apply_video_filters,
)

def _generate_presigned_url(blob_path: str, container: str = "processed") -> str:
    """Time-limited URL for a blob in S3. Empty string on any error."""
    if not blob_path:
        return ""
    try:
        return get_s3_client().generate_presigned_url(container, blob_path)
    except Exception as e:
        logger.error("Failed to presign %s/%s: %s", container, blob_path, e)
        return ""


def _ingest_external_s3_to_storage(video, tag="") -> str:
    """A key in our raw-videos bucket for this clip, for the GPU to read.

    A clip kept in the user's own bucket (memory/54) gets a temporary copy for
    this run, streamed and removed a day later; the clip stays in their bucket.
    """
    from apps.sources.copying import ensure_readable

    return ensure_readable(video, tag or uuid.uuid4().hex[:10])


# ---------------------------------------------------------------------------
# SageMaker Async Inference spawn (Phase 4)
# ---------------------------------------------------------------------------
# The Job model's ``modal_*`` fields are repurposed (no migration needed):
#   modal_job_id  -> our own UUID, passed through as SageMaker InferenceId.
#                    Also the key under which payload + output land in S3.
#   modal_call_id -> the s3:// URI of the expected output JSON. PollJobsView
#                    head_objects this URI to detect completion.


def _boto_config(read_timeout: int = 60):
    """Shared boto3 Config for the SageMaker-spawn hot path: bounded timeouts +
    adaptive retries. Adaptive mode adds client-side rate-limiting/backoff, so a
    throttled invoke waits and retries instead of failing the job outright — the
    thing that mass-failed jobs during a large pipeline launch. Spawns now run in
    the pool/reconciler (not the request path), so a longer worst-case call is fine.
    """
    from botocore.config import Config
    return Config(connect_timeout=10, read_timeout=read_timeout,
                  retries={"mode": "adaptive", "max_attempts": 5})


def _sagemaker_runtime():
    """Boto3 sagemaker-runtime client, region-aware, with adaptive retries."""
    import boto3
    return boto3.client(
        "sagemaker-runtime",
        region_name=getattr(settings, "AWS_REGION", "us-east-1"),
        config=_boto_config(),
    )


# Bounded pool for single-job SageMaker spawns. A burst of uploads (e.g. a Pi
# video backlog draining over WiFi) previously started one thread per upload,
# each holding a DB connection across a multi-second SageMaker call — enough to
# exhaust the database's connection slots. Cap the concurrency instead.
_SPAWN_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="gpu-spawn")


def spawn_gpu_job_async(job_pk: int) -> None:
    """Queue a single-job SageMaker spawn on the bounded pool (non-blocking)."""
    _SPAWN_POOL.submit(_spawn_gpu_job, job_pk)


def gpu_in_flight_cap() -> int:
    """How many GPU jobs may be in flight at once. SageMaker async throttles
    past ~6; EC2 Batch requests wait in SQS for the lane's workers, so many
    more can be out without harm (memory/94)."""
    if getattr(settings, "GPU_PRIMARY_BACKEND", "sagemaker") == "ec2_batch":
        return getattr(settings, "GPU_EC2_MAX_IN_FLIGHT", 32)
    return getattr(settings, "SAGEMAKER_MAX_CONCURRENT", 6)


def _drain_queue() -> int:
    """Promote QUEUED GPU jobs to PROCESSING (spawn them) while under the global
    SageMaker concurrency cap, oldest first. Jobs are created QUEUED and drained
    here so a large pipeline launch trickles onto the endpoint in waves instead of
    flooding it (which mass-failed jobs on throttling). Returns the count spawned.

    Safe to call from any worker/instance and from a request path: each job is
    claimed with an atomic compare-and-swap (filter(status=QUEUED).update(...) — a
    single SQL UPDATE) so it spawns exactly once even if several drains overlap.
    Best-effort; callers wrap request-path calls in try/except.
    """
    from django.utils import timezone
    cap = gpu_in_flight_cap()
    active = Job.objects.filter(status=Job.Status.PROCESSING).count()
    slots = max(0, cap - active)
    if slots <= 0:
        return 0
    spawned = 0
    for job in Job.objects.filter(status=Job.Status.QUEUED).order_by("created_at")[:slots]:
        claimed = Job.objects.filter(pk=job.pk, status=Job.Status.QUEUED).update(
            status=Job.Status.PROCESSING, started_at=timezone.now())
        if claimed:  # 1 = this worker won the row; 0 = another already took it
            spawn_gpu_job_async(job.pk)
            spawned += 1
    return spawned


def _pipelines_for(kind, pipelines):
    """The pipelines that can run on clips (Video Input) or photos (Photo Input)."""
    from apps.pipelines.registry import pipeline_input_kind
    want = "photo" if kind == "photo" else "video"
    return [p for p in pipelines if pipeline_input_kind(p.steps) == want]


def _candidate_taxa(video) -> list:
    """Species recorded near the video's device, for BioCLIP. ``[]`` (the
    worker then uses the whole Tree of Life) when there is no location or the
    lookup fails — an ID is never blocked on it."""
    # A unit's own location first, else the upload's saved site (memory/44).
    place = None
    for candidate in (getattr(video, "device", None), getattr(video, "site", None)):
        if candidate is not None and candidate.lat is not None and candidate.lon is not None:
            place = candidate
            break
    if place is None:
        return []
    try:
        from apps.monitor.priors import region_taxa
        month = video.recorded_at.month if video.recorded_at else None
        return region_taxa(place.lat, place.lon, month)
    except Exception:
        logger.exception("candidate taxa lookup failed for video %s", video.pk)
        return []


def _spawn_gpu_job(job_pk: int) -> None:
    """Invoke the SageMaker Async endpoint for a single job.

    Steps:
      1. External-S3 ingested videos are copied into our raw-videos bucket
         (the GPU container only reads from there).
      2. Payload JSON is written to the SM input bucket.
      3. ``invoke_endpoint_async`` returns immediately with an ``OutputLocation``
         — that s3:// URI is stashed on the job so PollJobsView can detect
         completion by HEAD-ing it.
    """
    import django
    django.setup()
    from django.db import connection

    try:
        job = Job.objects.select_related("video", "video__source").get(pk=job_pk)
        user_id = str(job.user_id)
        video = job.video
        blob_path = video.storage_key
    except Job.DoesNotExist:
        connection.close()
        return
    except Exception as e:
        Job.objects.filter(pk=job_pk).update(status="failed", error_message=str(e))
        connection.close()
        return

    # Release the DB connection during the slow S3/SageMaker round-trips so we
    # never hold a pooled connection across a multi-second network call.
    connection.close()

    try:
        if blob_path.startswith("s3://"):
            blob_path = _ingest_external_s3_to_storage(video, job.modal_job_id)

        payload = {
            "job_id": job.modal_job_id,
            "user_id": user_id,
            "video_blob_path": blob_path,
            "detection_mode": job.config.get("detection_mode", "yolo"),
            "confidence_threshold": job.config.get("confidence_threshold", 0.25),
            # Annotated-video rendering is opt-in: it writes + uploads every
            # frame, which roughly doubles runtime and can blow the async time
            # cap on long clips. Tracking/events don't need it.
            "visualize": bool(job.config.get("visualize", False)),
        }
        if job.config.get("custom_nest_model_path"):
            payload["custom_nest_model_path"] = job.config["custom_nest_model_path"]
        if job.config.get("custom_bee_model_path"):
            payload["custom_bee_model_path"] = job.config["custom_bee_model_path"]
        # Device hotel ROI + nest tubes (set via "use device ROI") → worker uses
        # them; the nest model is the backup.
        if job.config.get("hotel_roi"):
            payload["hotel_roi"] = job.config["hotel_roi"]
        if job.config.get("hotel_polygon"):
            payload["hotel_polygon"] = job.config["hotel_polygon"]
        if job.config.get("nest_layout"):
            payload["nest_layout"] = job.config["nest_layout"]
        payload["run_tracking"] = bool(job.config.get("run_tracking", True))
        # Detector: SAM 3 text-prompt tracking, else YOLO.
        # Sampled detection (static objects: nest tubes, flowers) runs the
        # worker's pre_annotate task over a handful of frames instead of the
        # full tracking pass — a different task with a different result shape.
        if job.config.get("task") == "detect_photo":
            # Tiled detection on one photo (memory/45); species keys follow below.
            payload["task"] = "detect_photo"
            payload["classes"] = job.config.get("classes") or ["bee"]
        if job.config.get("task") == "pre_annotate":
            payload["task"] = "pre_annotate"
            for k in ("classes", "sample_interval", "max_frames", "selection"):
                if job.config.get(k) is not None:
                    payload[k] = job.config[k]

        if job.config.get("detector_kind") == "sam3":
            payload["detector_kind"] = "sam3"
            payload["text_prompt"] = job.config.get("text_prompt", "") or "bee"
        # Species / marker identity: the worker votes every crop of each track
        # after tracking. These keys are in the hashed job config; the
        # candidate list below is not — it comes from iNaturalist/GBIF and
        # drifts, and a re-run should not be forced by that.
        if job.config.get("identify_species"):
            payload["identify_species"] = True
            classifier = job.config.get("species_classifier") or "beemachine"
            payload["species_classifier"] = classifier
            if job.config.get("species_model_key"):
                payload["species_model_key"] = job.config["species_model_key"]
            if classifier == "bioclip":
                payload["candidate_taxa"] = _candidate_taxa(video)
        # MOT algorithm + its settings (memory/43). BeeTrack with no changed
        # settings sends nothing, exactly as before.
        if (job.config.get("tracker") or "beetrack") != "beetrack" or job.config.get("tracker_params"):
            payload["tracker"] = job.config.get("tracker") or "beetrack"
            if job.config.get("tracker_params"):
                payload["tracker_params"] = job.config["tracker_params"]
        if job.config.get("identify_markers"):
            payload["identify_markers"] = True
            payload["marker_type"] = job.config.get("marker_type") or "auto"
        # Recording start metadata → event timestamps; no filename convention needed.
        if video.recorded_at:
            payload["recorded_at"] = video.recorded_at.isoformat()
        # The worker runs the bee-hotel nest model only when asked (memory/60).
        if job.config.get("detect_nests"):
            payload["detect_nests"] = True
        # Part of the clip (memory/53): turned into frames by _launch_gpu.
        for key in ("start_seconds", "end_seconds"):
            if job.config.get(key) not in (None, ""):
                payload[key] = job.config[key]

        modal_call_id, extra_cfg = _launch_gpu(payload, video, job.modal_job_id)
        if extra_cfg:
            job.config.update(extra_cfg)
            Job.objects.filter(pk=job_pk).update(modal_call_id=modal_call_id, config=job.config)
        else:
            Job.objects.filter(pk=job_pk).update(modal_call_id=modal_call_id)
        logger.info("Job %s spawned on %s: %s", job_pk,
                    "EC2 Batch" if gpu_transport.primary() == gpu_transport.EC2 else "SageMaker",
                    modal_call_id)

    except Exception as e:
        Job.objects.filter(pk=job_pk).update(status="failed", error_message=str(e))
        logger.exception("Job %s spawn failed", job_pk)
    finally:
        connection.close()


def _spawn_gpu_batch(jobs_data: list, detection_mode: str, confidence: float,
                     custom_nest_model_path: str = "", custom_bee_model_path: str = "") -> None:
    """Spawn each job in the batch individually.

    BeeMonitor's SageMaker endpoint processes one video per invocation —
    the chunked-Modal pattern (one container handling many videos) is gone
    because the SageMaker pricing model doesn't reward it: scale-to-zero +
    per-instance billing means parallelism happens via the endpoint's own
    autoscaling, not by packing videos into one call.
    """
    import django
    django.setup()
    from django.db import connection

    try:
        # Clips kept in a user's bucket get a temporary copy, so the GPU only
        # reads our buckets (memory/54).
        blob_for = {}
        for jd in jobs_data:
            video = jd["video"]
            try:
                blob_for[jd["job_pk"]] = _ingest_external_s3_to_storage(video, jd["job_id"])
            except Exception as e:
                from apps.sources.s3 import friendly
                Job.objects.filter(pk=jd["job_pk"]).update(
                    status="failed", error_message=f"Couldn't read the clip from your storage: {friendly(e)}",
                )

        for jd in jobs_data:
            video = jd["video"]
            if jd["job_pk"] not in blob_for:
                continue  # its copy failed; already marked failed above
            try:
                payload = {
                    "job_id": jd["job_id"],
                    "user_id": jd["user_id"],
                    "video_blob_path": blob_for[jd["job_pk"]],
                    "detection_mode": detection_mode,
                    "confidence_threshold": confidence,
                    "visualize": bool((jd.get("config") or {}).get("visualize", False)),
                }
                if custom_nest_model_path:
                    payload["custom_nest_model_path"] = custom_nest_model_path
                if custom_bee_model_path:
                    payload["custom_bee_model_path"] = custom_bee_model_path
                # Per-video device hotel ROI + nest tubes (model is the backup).
                vcfg = jd.get("config") or {}
                if vcfg.get("hotel_roi"):
                    payload["hotel_roi"] = vcfg["hotel_roi"]
                if vcfg.get("hotel_polygon"):
                    payload["hotel_polygon"] = vcfg["hotel_polygon"]
                if vcfg.get("nest_layout"):
                    payload["nest_layout"] = vcfg["nest_layout"]
                if vcfg.get("detect_nests"):
                    payload["detect_nests"] = True
                payload["run_tracking"] = bool(vcfg.get("run_tracking", True))
                if vcfg.get("detector_kind") == "sam3":
                    payload["detector_kind"] = "sam3"
                    payload["text_prompt"] = vcfg.get("text_prompt", "") or "bee"
                # Recording start metadata → event timestamps; no filename convention needed.
                if video.recorded_at:
                    payload["recorded_at"] = video.recorded_at.isoformat()

                modal_call_id, extra_cfg = _launch_gpu(payload, video, jd["job_id"])
                if extra_cfg:
                    vcfg.update(extra_cfg)
                    Job.objects.filter(pk=jd["job_pk"]).update(
                        modal_call_id=modal_call_id, config=vcfg)
                else:
                    Job.objects.filter(pk=jd["job_pk"]).update(modal_call_id=modal_call_id)
                logger.info("Job %s spawned: %s", jd["job_pk"], modal_call_id)
            except Exception as e:
                Job.objects.filter(pk=jd["job_pk"]).update(
                    status="failed", error_message=str(e),
                )
                logger.exception("Job %s batch-spawn failed", jd["job_pk"])

        logger.info("Batch spawn complete: %d jobs", len(jobs_data))

    except Exception as e:
        logger.exception("Batch spawn failed: %s", e)
        job_pks = [jd["job_pk"] for jd in jobs_data]
        Job.objects.filter(pk__in=job_pks, status="processing").update(
            status="failed", error_message=f"Spawn error: {e}",
        )
    finally:
        connection.close()


def _put_inference_payload(job_id: str, payload: dict) -> str:
    """Write the SageMaker request payload to the SM input bucket. Returns s3:// URI."""
    import json as _json
    bucket = settings.SAGEMAKER_INPUT_BUCKET
    if not bucket:
        raise RuntimeError("SAGEMAKER_INPUT_BUCKET is not configured")
    key = f"{job_id}.json"
    # Direct boto3 PUT; the input bucket isn't one of the 4 we wrap in S3StorageClient.
    import boto3
    s3 = boto3.client("s3", region_name=getattr(settings, "AWS_REGION", "us-east-1"),
                      config=_boto_config())
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=_json.dumps(payload).encode("utf-8"),
        ContentType="application/json",
    )
    return f"s3://{bucket}/{key}"


def _tracking_endpoint(detector_kind: str) -> str:
    """Which endpoint a tracking job runs on.

    SAM 3 is heavy and needs the A10G/g5 SAM 3 endpoint; YOLO stays on the
    default g4dn. A missing SAM 3 endpoint used to fall back to the default —
    which silently sent SAM 3 to the T4 that, per this docstring's own warning,
    OOMs on it. The run burned GPU minutes and failed deep inside inference with
    an error that said nothing about routing. Refusing at submit says what is
    actually wrong, and costs nothing.
    """
    if detector_kind == "sam3":
        sam3 = getattr(settings, "SAGEMAKER_SAM3_ENDPOINT_NAME", "")
        if not sam3:
            raise RuntimeError(
                "SAM 3 needs its own endpoint (A10G/g5) — the default endpoint "
                "is a T4 and runs out of memory on it. Set "
                "SAGEMAKER_SAM3_ENDPOINT_NAME, or run this pipeline with YOLO.")
        return sam3
    return settings.SAGEMAKER_ENDPOINT_NAME


def _invoke_endpoint_async(job_id: str, input_uri: str, endpoint: str = "") -> tuple[str, str]:
    """Call invoke_endpoint_async. Returns (output_uri, failure_uri) — the s3://
    URIs where the result / a platform-level failure (container crash, request
    expiry) will land. failure_uri is "" unless the endpoint config has an
    S3FailurePath. ``endpoint`` defaults to the main (YOLO/g4dn) endpoint."""
    endpoint = endpoint or settings.SAGEMAKER_ENDPOINT_NAME
    if not endpoint:
        raise RuntimeError("SAGEMAKER_ENDPOINT_NAME is not configured")
    response = _sagemaker_runtime().invoke_endpoint_async(
        EndpointName=endpoint,
        InputLocation=input_uri,
        ContentType="application/json",
        InferenceId=job_id,
        # Platform default is 15 MINUTES — long clips (e.g. continuous-mode
        # 10-min videos) blow past it and die as "Timed out uploading object".
        # 3600 is the async platform maximum.
        InvocationTimeoutSeconds=3600,
    )
    # OutputLocation = s3://<output-bucket>/<inference-id>.out  (typical layout)
    return response["OutputLocation"], response.get("FailureLocation", "") or ""


# ── Chunked tracking for long videos ─────────────────────────────────────────
# The async platform hard-caps one invocation at 1 h. Long videos are split
# into frame ranges, one invocation each, and the CSVs merged when all land.
# Chunk sizes keep worst-case per-chunk GPU time comfortably under the cap
# (SAM 3 runs a heavy transformer on EVERY frame, hence the tiny chunks).
#
# GATED behind BEEMONITOR_CHUNK_TRACKING=1: the GPU image must support
# start_frame/end_frame first — an older image would silently ignore them and
# process the WHOLE video once per chunk (duplicated results, N× cost). Flip
# the env on only after the endpoint runs the range-aware image.
_CHUNK_LIMIT_SECONDS = {"yolo": 1200.0, "sam3": 60.0}


def _window_frames(config, video):
    """The part of the clip to analyse, as (start_frame, end_frame or None),
    from a job config's ``start_seconds`` / ``end_seconds`` (memory/53). None
    for the whole clip."""
    from apps.pipelines import ops

    start, end = config.get("start_seconds"), config.get("end_seconds")
    if start in (None, "") and end in (None, ""):
        return None
    fps = ops.fps_of(video=video)
    return (int(float(start or 0) * fps), int(float(end) * fps) if end not in (None, "") else None)


def _chunk_ranges(video, detector_kind, window=None):
    """[(start_frame, end_frame_or_None), ...] for a long video, else None.

    Built from duration/fps metadata. Boundaries are shared (chunk i's end ==
    chunk i+1's start) so coverage has no gap or overlap even if the fps
    estimate is off, and the LAST chunk runs to EOF so an imprecise duration
    can never truncate the tail. With a ``window`` (part of the clip), the
    chunks cover just that part, and the last one stops at its end."""
    import math

    from apps.pipelines import ops

    if os.environ.get("BEEMONITOR_CHUNK_TRACKING") != "1":
        return None
    limit = _CHUNK_LIMIT_SECONDS["sam3" if detector_kind == "sam3" else "yolo"]
    fps = ops.fps_of(video=video)
    dur = float(getattr(video, "duration_seconds", 0) or 0)
    first, last = (window or (0, None))
    if window:
        dur = ((last / fps) if last is not None else dur) - first / fps
    if dur <= limit:
        return None  # fits one invocation (also: unknown duration -> unchunked)
    total_frames = int(dur * fps)
    n = math.ceil(dur / limit)
    per = math.ceil(total_frames / n)
    return [(first + i * per, first + (i + 1) * per if i < n - 1 else last) for i in range(n)]


def _launch_gpu(payload, video, mid):
    """Fire one invocation — or N chunked ones for a long video.

    Returns (modal_call_id, cfg_updates): cfg_updates carries either the
    single invocation's failure_location or the chunk manifest the poller
    drives to completion."""
    detector_kind = payload.get("detector_kind", "yolo")
    endpoint = _tracking_endpoint(detector_kind)  # SAM 3 tracking → g5, YOLO → g4dn
    window = _window_frames(payload, video)
    # A photo task is one image: never chunked.
    ranges = None if payload.get("task") == "detect_photo" else _chunk_ranges(video, detector_kind, window)
    if not ranges:
        if window:
            # Part of the clip in one invocation: the worker reads only these
            # frames and reports times in the whole clip.
            payload = {**payload, "start_frame": window[0]}
            if window[1] is not None:
                payload["end_frame"] = window[1]
        sent = gpu_transport.send(
            mid, payload, endpoint,
            lambda: _invoke_endpoint_async(mid, _put_inference_payload(mid, payload), endpoint))
        cfg = {"gpu": sent.record}
        if sent.failure_uri:
            cfg["failure_location"] = sent.failure_uri
        return sent.output_uri, cfg

    chunks = []
    for i, (start, end) in enumerate(ranges):
        cp = dict(payload)
        cp["job_id"] = f"{mid}-c{i}"
        cp["start_frame"] = start
        if end is not None:
            cp["end_frame"] = end
        cp["visualize"] = False  # a merged annotated video isn't supported
        sent = gpu_transport.send(
            cp["job_id"], cp, endpoint,
            lambda cp=cp: _invoke_endpoint_async(
                cp["job_id"], _put_inference_payload(cp["job_id"], cp), endpoint))
        # start_frame is kept so the merge knows where the seams are and can
        # rejoin tracks the boundary cut in half.
        chunks.append({"i": i, "output_uri": sent.output_uri, "start_frame": start,
                       "failure_uri": sent.failure_uri, "result": None,
                       "gpu": sent.record})
    logger.info("job %s: video %.0fs chunked into %d invocations",
                mid, float(video.duration_seconds or 0), len(chunks))
    return chunks[0]["output_uri"], {"chunks": chunks}


ACTIVE_JOB_STATUSES = [
    Job.Status.QUEUED, Job.Status.INGESTING,
    Job.Status.PROCESSING, Job.Status.POST_PROCESSING,
]


class JobCancelView(LoginRequiredMixin, View):
    """Cancel an in-flight job.

    SageMaker async has no API to abort a request, so this marks the Job
    cancelled, fails any pipeline step waiting on it, and leaves a marker the
    worker watches for: a queued clip is skipped, a running one stops within
    about 20 seconds (memory/49). GPU time already spent still bills.
    """

    def post(self, request, pk):
        from django.shortcuts import redirect

        from .cancelling import cancel_jobs

        job = get_object_or_404(Job, pk=pk, user=request.user)
        if cancel_jobs([job]):
            messages.info(request, f"Cancelled analysis of '{job.video.title}'.")
        else:
            messages.warning(request, "That job already finished.")
        return redirect(request.META.get("HTTP_REFERER") or "analysis:processing")


class JobCancelAllView(LoginRequiredMixin, View):
    """Cancel every in-flight job for this user."""

    def post(self, request):
        from django.shortcuts import redirect

        from .cancelling import cancel_jobs

        n = cancel_jobs(Job.objects.filter(user=request.user, status__in=ACTIVE_JOB_STATUSES))
        messages.info(request, f"Cancelled {n} job(s).")
        return redirect("analysis:processing")


# Per-hotel dot colours for the review grid. Distinct hues at similar
# lightness so no hotel reads as more important than another; brand green first
# because a single-hotel view should look like the rest of the product.
from apps.videos import workspace  # noqa: E402
from apps.videos.workspace import DEVICE_DOTS  # noqa: E402,F401


def _add_batch(request):
    """The batch the Processing hub is adding clips to (``?add_to=``), or None:
    ``{id, name, count, pipeline, changed, video_ids}``. Only its launcher."""
    import json as _json
    import uuid as _uuid

    from apps.pipelines import batches, engine, sharing
    from apps.pipelines.aggregate import batch_video_ids
    from apps.pipelines.models import PipelineRun

    try:
        batch_id = _uuid.UUID(request.GET.get("add_to") or "")
    except ValueError:
        return None
    if not sharing.owns_batch(request.user, batch_id):
        return None
    pipeline, template, _window = engine.batch_template(batch_id)
    runs = PipelineRun.objects.filter(batch_id=batch_id)
    current = engine.steps_with_video_steps(pipeline.steps, 0)
    frozen = engine.steps_with_video_steps(template, 0)
    return {"id": batch_id, "name": batches.title(batch_id, pipeline), "count": runs.count(),
            "pipeline": pipeline,
            # The pipeline was edited since: added clips still use the batch's version.
            "changed": _json.dumps(current, sort_keys=True) != _json.dumps(frozen, sort_keys=True),
            "video_ids": batch_video_ids(batch_id)}


class ProcessingHubView(LoginRequiredMixin, View):
    """Phase 0 'Processing' hub — the home of video processing.

    Pick a video and run analysis with one click, then jump to the ecological
    outputs it produces (tracking, foraging trips, interactions, species ID).
    Wraps the existing Job pipeline + analytics; the visual workflow builder
    grows from here (see memory/19_processing_workflow_builder_design).
    """

    template_name = "analysis/processing.html"
    MODES = {"detect_and_track", "detect_only", "count_only"}

    def get(self, request):
        from urllib.parse import urlencode
        from django.db.models import Count, OuterRef, Subquery
        from django.http import QueryDict
        from apps.devices.models import Device
        from apps.training.models import CustomModel
        from apps.pipelines.models import Pipeline

        # Own videos + videos from devices shared with me (viewer or manager).
        # Clips, or — with kind=photo — the periodic full-resolution photos
        # (a motion burst's photos stay with their clip, on its page).
        kind = "photo" if request.GET.get("kind") == "photo" else "video"
        if kind == "photo":
            user_videos = Video.accessible(request.user, photos=True).filter(
                kind=Video.Kind.PHOTO, parent__isnull=True)
        else:
            user_videos = Video.accessible(request.user)
        qs = user_videos

        # Comprehensive filter: device · site · year · month · day · hour · date
        # range · confirmation · title. `f` mirrors the GET params for the form +
        # the CSV download links; apply_video_filters does the actual filtering
        # (shared with the pipeline "run on all filtered" path).
        f = {k: request.GET.get(k, "") for k in VIDEO_FILTER_KEYS}
        # `device` is multi-valued now — several hotels reviewed side by side.
        selected_devices = _values(request.GET, "device")
        f["device"] = selected_devices
        f["site_id"] = _values(request.GET, "site_id")
        qs = apply_video_filters(qs, request.GET)

        latest = (Job.objects.for_viewer(request.user).filter(video=OuterRef("pk"))
                  .order_by("-id").values("status")[:1])
        latest_id = (Job.objects.for_viewer(request.user).filter(video=OuterRef("pk"))
                     .order_by("-id").values("id")[:1])
        videos = (qs.annotate(job_status=Subquery(latest), job_id=Subquery(latest_id))
                  .select_related("device")
                  .order_by("-recorded_at", "-uploaded_at")[:200])
        recent_jobs = (Job.objects.for_viewer(request.user).filter(video__in=Video.accessible(request.user))
                       .select_related("video").order_by("-id")[:8])

        devices = list(Device.accessible(request.user).order_by("name"))
        roi_devices = [d.name for d in devices if d.roi_override and d.nest_layout]

        # Per-hotel counts under the OTHER filters, so a count answers "what
        # would ticking this add" rather than "what is showing now". A hotel
        # with nothing in range shows 0 instead of vanishing, so you can see it
        # exists and widen the range.
        others = QueryDict(request.GET.urlencode(), mutable=True)
        others.setlist("device", [])
        others.setlist("site_id", [])
        without_device = apply_video_filters(user_videos, others)
        per_device = dict(without_device.exclude(device=None)
                          # .order_by() clears Video.Meta.ordering — Django folds
                          # a model's default ordering into the GROUP BY, which
                          # would count per (device, uploaded_at) and give every
                          # hotel a count of 1.
                          .order_by()
                          .values_list("device_id")
                          .annotate(n=Count("id"))
                          .values_list("device_id", "n"))
        device_rows = workspace.device_rows(devices, selected_devices, per_device)
        dot_by_device = workspace.dots_by_device(device_rows)
        site_rows = workspace.site_rows(
            Site.objects.filter(user=request.user).order_by("name"), f["site_id"],
            dict(without_device.exclude(site=None).order_by()
                 .values_list("site_id").annotate(n=Count("id")).values_list("site_id", "n")))

        # Triage counts — "never analyzed" is what a run is usually for. The
        # confirmed/unconfirmed/untagged buckets went with on-device bee
        # confirmation: nothing tags a clip either way any more.
        triage = {
            "unanalyzed": qs.exclude(
                pk__in=Job.objects.for_viewer(request.user).filter(status="completed")
                .values("video_id")).count(),
        }
        models = CustomModel.objects.filter(user=request.user, is_active=True)

        # Dropdown options from the user's actual videos.
        opts = workspace.filter_options(user_videos)
        # Query string for the CSV downloads — the download views filter on these.
        dl = {k: f[k] for k in ("device", "site", "year", "month", "day", "hour",
                                "hfrom", "hto", "from", "to") if f[k]}
        download_qs = ("?" + urlencode(dl)) if dl else ""

        # Everything currently in flight, with GPU-slot usage — cancellable to
        # free slots for new runs.
        from apps.accounts.models import UserProfile
        profile, _ = UserProfile.objects.get_or_create(user=request.user)
        active_jobs = list(
            Job.objects.for_viewer(request.user).filter(video__in=Video.accessible(request.user),
                                                        status__in=ACTIVE_JOB_STATUSES)
            .select_related("video").order_by("started_at", "id")
        )

        video_days = workspace.group_by_day(videos, dot_by_device)

        return render(request, self.template_name, {
            # Adding clips to an existing batch (memory/64).
            "add_batch": _add_batch(request),
            "kind": kind,
            "videos": videos,
            "recent_jobs": recent_jobs,
            "active_jobs": active_jobs,
            "video_count": qs.count(),
            "devices": devices,
            "roi_devices": roi_devices,
            "f": f, "opts": opts, "download_qs": download_qs,
            "has_filter": any(f.values()),
            # "Their clips" from the platform dashboard: whose clips these are.
            "owner_user": (get_user_model().objects.filter(pk=f["owner"]).first()
                           if request.user.is_superuser and f["owner"].isdigit() else None),
            # Pure viewers (manage no videos) see a read-only hub: no run controls.
            "can_manage_any": Video.manageable(request.user).exists(),
            "custom_nest_models": models.filter(model_type__in=["nest_detection", "custom"]),
            "custom_bee_models": models.filter(model_type__in=["bee_tracking", "custom"]),
            "device_rows": device_rows,
            "site_rows": site_rows,
            # The rail's date strip: the whole recorded span under the other filters.
            "date_overview": workspace.date_overview(
                apply_video_filters(user_videos, workspace.without_dates(request.GET))),
            "triage": triage,
            "video_days": video_days,
            # Per-launch cap the run bar shows — mirrors the server enforcement in
            # pipelines.run_on_videos so the button label can't diverge from it.
            # 0/None means "no cap" (the template treats it as unlimited).
            "pipeline_max_batch": getattr(settings, "PIPELINE_MAX_BATCH", 50000),
            # Pipelines to run on the selected videos (replaces the fixed recipe).
            # Only pipelines that start from the matching input (memory/45).
            "pipelines": _pipelines_for(kind, Pipeline.objects.filter(user=request.user, is_template=False).order_by("title")),
            "pipeline_templates": _pipelines_for(kind, Pipeline.objects.filter(is_template=True).order_by("title")),
            # Others' published pipelines run as they are (memory/59).
            "pipeline_published": _pipelines_for(kind, Pipeline.public().select_related("user").exclude(user=request.user)
                                                 .filter(is_template=False).order_by("title")),
        })

    def post(self, request):
        """One-click: run analysis on a video (creates a Job + spawns it)."""
        from django.utils import timezone
        # Owner or device-manager may run analysis; the Job is billed to the
        # runner (request.user). Viewers are excluded by Video.manageable.
        video = get_object_or_404(
            Video.manageable(request.user), pk=request.POST.get("video"))
        mode = request.POST.get("mode", "detect_and_track")
        if mode not in self.MODES:
            mode = "detect_and_track"
        from apps.accounts import quota
        try:
            quota.check(request.user, [quota.video_work(video)])
        except quota.QuotaExceeded as e:
            messages.error(request, e.message)
            return redirect(request.META.get("HTTP_REFERER") or "analysis:processing")
        job = Job.objects.create(
            user=request.user, video=video,
            config={"detection_mode": mode, "confidence_threshold": 0.25},
            status=Job.Status.QUEUED,
            modal_job_id=f"modal_{uuid.uuid4().hex[:12]}",
        )
        # Drain inline (best-effort): starts immediately if a slot is free, else
        # the reconciler picks it up. Never let a drain hiccup break the request.
        try:
            _drain_queue()
        except Exception:
            logger.exception("inline drain after one-click job %s failed", job.pk)
        messages.info(
            request,
            f"Analysis #{job.pk} started on “{video.title}”. It runs on the GPU; "
            "the job page auto-refreshes with results.")
        return redirect("analysis:detail", pk=job.pk)


class JobListView(LoginRequiredMixin, ListView):
    template_name = "analysis/list.html"
    context_object_name = "jobs"
    paginate_by = 50

    def get_queryset(self):
        qs = (Job.objects.for_viewer(self.request.user).filter(video__in=Video.accessible(self.request.user))
              .select_related("video"))

        # Filters
        status = self.request.GET.get("status", "")
        site = self.request.GET.get("site", "")
        year = self.request.GET.get("year", "")
        month = self.request.GET.get("month", "")
        day = self.request.GET.get("day", "")
        hour = self.request.GET.get("hour", "")

        if status:
            qs = qs.filter(status=status)
        if site:
            qs = qs.filter(video__site_name=_unsanitize_site(site))
        if year:
            try:
                qs = qs.filter(video__year=int(year))
            except (ValueError, TypeError):
                pass
        if month:
            try:
                qs = qs.filter(video__month=int(month))
            except (ValueError, TypeError):
                pass
        if day:
            try:
                qs = qs.filter(video__day=int(day))
            except (ValueError, TypeError):
                pass
        if hour:
            try:
                qs = qs.filter(video__hour=int(hour))
            except (ValueError, TypeError):
                pass

        return qs

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        user_videos = Video.accessible(self.request.user)

        ctx["site_names"] = sorted(set(
            _sanitize_site(s) for s in
            user_videos.exclude(site_name="").values_list("site_name", flat=True)
        ))
        ctx["years"] = sorted(set(
            user_videos.exclude(year=None).values_list("year", flat=True)
        ))
        ctx["months"] = sorted(set(
            user_videos.exclude(month=None).values_list("month", flat=True)
        ))
        ctx["days"] = sorted(set(
            user_videos.exclude(day=None).values_list("day", flat=True)
        ))
        ctx["hours"] = sorted(set(
            user_videos.exclude(hour=None).values_list("hour", flat=True)
        ))
        ctx["statuses"] = Job.Status.choices

        ctx["current_status"] = self.request.GET.get("status", "")
        ctx["current_site"] = self.request.GET.get("site", "")
        ctx["current_year"] = self.request.GET.get("year", "")
        ctx["current_month"] = self.request.GET.get("month", "")
        ctx["current_day"] = self.request.GET.get("day", "")
        ctx["current_hour"] = self.request.GET.get("hour", "")

        return ctx


class JobDetailView(LoginRequiredMixin, DetailView):
    template_name = "analysis/detail.html"
    context_object_name = "job"

    def get_queryset(self):
        # Read scope follows the VIDEO's device shares (viewer/manager see the
        # owner's runs on shared devices), not just who launched the job.
        return (Job.objects.for_viewer(self.request.user)
                .filter(clip_access(self.request.user, photos=True))
                .select_related("video"))


class JobCreateView(LoginRequiredMixin, FormView):
    template_name = "analysis/new.html"
    form_class = JobCreateForm

    def get_form_kwargs(self):
        kwargs = super().get_form_kwargs()
        kwargs["user"] = self.request.user
        return kwargs

    def get_initial(self):
        initial = super().get_initial()
        video_id = self.request.GET.get("video")
        if video_id:
            initial["video"] = video_id
        return initial

    def form_valid(self, form):
        import threading
        from django.utils import timezone

        config = {
            "detection_mode": form.cleaned_data["detection_mode"],
            "confidence_threshold": form.cleaned_data["confidence_threshold"],
        }
        # Resolve custom model paths from POST (not form fields — these come from template selects)
        from apps.training.models import CustomModel
        for key, config_key in [("custom_nest_model", "custom_nest_model_path"), ("custom_bee_model", "custom_bee_model_path")]:
            model_id = self.request.POST.get(key, "")
            if model_id:
                try:
                    cm = CustomModel.objects.get(pk=model_id, user=self.request.user, is_active=True)
                    config[config_key] = cm.storage_key
                except CustomModel.DoesNotExist:
                    pass

        from apps.accounts import quota
        try:
            quota.check(self.request.user, [quota.video_work(form.cleaned_data["video"])])
        except quota.QuotaExceeded as e:
            form.add_error(None, e.message)
            return self.form_invalid(form)

        job = Job.objects.create(
            user=self.request.user,
            video=form.cleaned_data["video"],
            config=config,
            status=Job.Status.PROCESSING,
            started_at=timezone.now(),
            modal_job_id=f"modal_{uuid.uuid4().hex[:12]}",
        )

        # Spawn (non-blocking, bounded pool) — PollJobsView checks for results
        spawn_gpu_job_async(job.pk)

        messages.info(self.request, f"Job #{job.pk} submitted — processing on GPU. This page auto-refreshes.")
        self._job_pk = job.pk
        return super().form_valid(form)

    def get_success_url(self):
        return reverse("analysis:detail", kwargs={"pk": self._job_pk})


class PollJobsView(LoginRequiredMixin, View):
    """HTMX endpoint: check SageMaker for completed jobs and update DB.

    Called every 10s from the Analysis list page. For each in-flight Job,
    HEAD-checks the s3:// URI stored in ``modal_call_id`` (now the
    SageMaker async OutputLocation). If the object exists -> fetch + parse
    + mark complete. Also checks the parallel ``.failure`` location for
    inference errors.
    """

    def get(self, request):
        from django.http import JsonResponse

        # ALL in-flight jobs, however old and even if the spawn never finished
        # (empty modal_call_id) — an age cutoff here previously made jobs older
        # than 4h permanently invisible: forever "Processing" in the UI while
        # their results sat in S3.
        # Share-scoped: a viewer/manager watching a shared device's video keeps
        # driving the owner's in-flight jobs to completion (results/credits
        # still land on the job's owner).
        processing_jobs = list(Job.objects.filter(
            video__in=Video.accessible(request.user),
            status=Job.Status.PROCESSING,
        ).order_by("-started_at")[:200])

        # Re-drive pipeline runs whose jobs already resolved but whose
        # completion notification was missed (restart mid-poll, old cancels).
        try:
            from apps.pipelines import engine as pipeline_engine
            pipeline_engine.reconcile_user_runs(request.user)
        except Exception:
            logger.exception("pipeline run reconciliation failed")

        try:
            poll_annotate_jobs(request.user)
        except Exception:
            logger.exception("annotate poll failed")

        if not processing_jobs:
            return JsonResponse({"checked": 0, "completed": 0, "jobs": []})

        completed = _poll_sagemaker_results(processing_jobs)
        # Post-poll status per video so a page can flip rows live (Processing hub).
        pks = [j.pk for j in processing_jobs]
        # Every in-flight job is driven above; only the viewer's are reported.
        jobs = [{"job_id": s["pk"], "video_id": s["video_id"], "status": s["status"]}
                for s in Job.objects.for_viewer(request.user).filter(pk__in=pks)
                .values("pk", "video_id", "status")]
        return JsonResponse({
            "checked": len(processing_jobs),
            "completed": completed,
            "jobs": jobs,
        })


# SageMaker async caps: 1h max processing + 6h request TTL. Anything still
# unresolved after this many hours can never complete — fail it out.
_JOB_TIMEOUT_HOURS = 8
# Grace period for the spawn thread before we consider a job "never spawned".
_SPAWN_GRACE_MINUTES = 10
# Re-spawns of a job a restart caught mid-submission, before it is failed.
_MAX_RESPAWNS = 3


def _handle_unspawned_job(job, age) -> int:
    """A PROCESSING job with no SageMaker request (empty modal_call_id): the
    spawn thread died before invoking — typically an app restart/deploy between
    Job creation and the invoke. Re-spawn once; fail if that doesn't take."""
    from datetime import timedelta
    from django.utils import timezone

    if age < timedelta(minutes=_SPAWN_GRACE_MINUTES):
        return 0  # spawn may still be in flight
    cfg = dict(job.config or {})
    # A deploy restarts the server; two close together could kill a single
    # re-spawn too, and a user's run must not fail because we shipped code.
    tries = int(cfg.get("respawns") or (1 if cfg.get("respawn_attempted") else 0))
    if tries < _MAX_RESPAWNS:
        cfg["respawns"] = tries + 1
        cfg["respawn_attempted"] = True
        Job.objects.filter(pk=job.pk).update(config=cfg)
        logger.warning("Job %s has no GPU request after %s — re-spawning (%d/%d)",
                       job.pk, age, tries + 1, _MAX_RESPAWNS)
        spawn_gpu_job_async(job.pk)
        return 0
    Job.objects.filter(pk=job.pk).update(
        status="failed",
        error_message=f"Never reached the GPU (the server restarted during submission, "
                      f"and {_MAX_RESPAWNS} re-spawn attempts also failed). Re-run the analysis.",
        completed_at=timezone.now(),
    )
    _notify_pipeline(job.pk)
    return 1


def _fail_over_job(job) -> bool:
    """Apply gpu_transport's failover to a single-invocation Job. True when its
    record changed (moved to SageMaker, or found running on EC2)."""
    cfg = dict(job.config or {})
    moved = gpu_transport.fail_over_if_due(cfg.get("gpu"))
    if moved is None:
        return False
    cfg["gpu"] = moved.record
    if moved.output_uri:
        cfg["failure_location"] = moved.failure_uri
        Job.objects.filter(pk=job.pk).update(modal_call_id=moved.output_uri, config=cfg)
    else:
        Job.objects.filter(pk=job.pk).update(config=cfg)
    return True


def _poll_sagemaker_results(jobs) -> int:
    """Check each job's expected output S3 URI. Update DB on completion.

    Returns the number of jobs newly marked completed/failed in this call.
    """
    import boto3
    import json as _json
    from datetime import timedelta
    from urllib.parse import urlparse
    from django.utils import timezone
    from botocore.exceptions import ClientError

    s3 = boto3.client("s3", region_name=getattr(settings, "AWS_REGION", "us-east-1"),
                      config=_boto_config())
    now = timezone.now()
    n = 0

    for job in jobs:
        age = now - (job.started_at or now)
        if not job.modal_call_id:
            n += _handle_unspawned_job(job, age)
            continue
        # Chunked long videos: N invocations converge into one merged result.
        if (job.config or {}).get("chunks"):
            try:
                n += _poll_chunked_job(job, s3, age)
            except Exception as e:  # noqa: BLE001 - never kill the whole poll
                logger.warning("chunk poll failed for job %s: %s", job.pk, e)
            continue
        try:
            parsed = urlparse(job.modal_call_id)
            bucket = parsed.netloc
            key = parsed.path.lstrip("/")

            # Check for success first.
            try:
                body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
                result = _json.loads(body)
                _apply_result_to_job(job, result)
                n += 1
                continue
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                if code not in {"NoSuchKey", "404", "NotFound"}:
                    raise

            # Then platform-level failure (container crash, request expiry).
            # The real location comes from the invoke response (needs
            # S3FailurePath on the endpoint); the .failure guess is the legacy
            # fallback for jobs spawned before that existed.
            failure_uri = (job.config or {}).get("failure_location", "")
            if failure_uri:
                fparsed = urlparse(failure_uri)
                fbucket, fkey = fparsed.netloc, fparsed.path.lstrip("/")
            else:
                fbucket = bucket
                fkey = key.replace(".out", ".failure") if key.endswith(".out") else key + ".failure"
            try:
                body = s3.get_object(Bucket=fbucket, Key=fkey)["Body"].read()
                Job.objects.filter(pk=job.pk).update(
                    status="failed",
                    error_message=f"SageMaker inference failed: {body.decode('utf-8', errors='replace')[:500]}",
                    completed_at=timezone.now(),
                )
                _notify_pipeline(job.pk)
                n += 1
                continue
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                if code not in {"NoSuchKey", "404", "NotFound"}:
                    raise

            # Neither yet. Stranded on EC2 with no capacity? Move it to
            # SageMaker (memory/94); the next pass polls the new location.
            if _fail_over_job(job):
                continue

            # Neither output nor failure exists. Past the async platform caps
            # (1h processing + 6h queue TTL) it can never complete — fail out
            # instead of showing "Processing" forever.
            if age > timedelta(hours=_JOB_TIMEOUT_HOURS):
                Job.objects.filter(pk=job.pk).update(
                    status="failed",
                    error_message=f"Timed out: no result after {_JOB_TIMEOUT_HOURS}h "
                                  "(the GPU request expired or was lost). Re-run the analysis.",
                    completed_at=timezone.now(),
                )
                _notify_pipeline(job.pk)
                n += 1
        except Exception as e:
            logger.error("Poll error for job %s (%s): %s", job.pk, job.modal_call_id, e)

    return n


def poll_annotate_jobs(user) -> int:
    """Resolve on-demand annotated-video renders (job.config['annotate']).

    Independent of the main analysis lifecycle — the Job is already completed;
    this only fills in annotated_video_path once the render output lands.
    Idempotent; safe to call from the poller and the reconciler.
    """
    import boto3
    import json as _json
    from datetime import timedelta
    from urllib.parse import urlparse
    from django.utils import timezone
    from botocore.exceptions import ClientError

    pending = list(Job.objects.filter(
        user=user, config__annotate__status="processing",
    )[:50])
    if not pending:
        return 0

    s3 = boto3.client("s3", region_name=getattr(settings, "AWS_REGION", "us-east-1"))
    now = timezone.now()
    n = 0
    for job in pending:
        ann = dict((job.config or {}).get("annotate") or {})
        uri = ann.get("output_uri", "")
        if not uri:
            continue
        parsed = urlparse(uri)
        try:
            body = s3.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))["Body"].read()
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code not in {"NoSuchKey", "404", "NotFound"}:
                logger.warning("annotate poll error job %s: %s", job.pk, e)
                continue
            # Stranded on EC2 with no capacity: move it to SageMaker (memory/94).
            try:
                moved = gpu_transport.fail_over_if_due(ann.get("gpu"))
            except Exception as fe:  # noqa: BLE001
                logger.warning("annotate failover error job %s: %s", job.pk, fe)
                moved = None
            if moved is not None:
                ann["gpu"] = moved.record
                if moved.output_uri:
                    ann["output_uri"] = moved.output_uri
                cfg = dict(job.config or {}); cfg["annotate"] = ann
                Job.objects.filter(pk=job.pk).update(config=cfg)
                continue
            # Not ready — give up after 1h (annotate is minutes of work).
            started = ann.get("started_at")
            try:
                age = now - timezone.datetime.fromisoformat(started) if started else timedelta(0)
            except (ValueError, TypeError):
                age = timedelta(0)
            if age > timedelta(hours=1):
                ann["status"] = "failed"
                cfg = dict(job.config or {}); cfg["annotate"] = ann
                Job.objects.filter(pk=job.pk).update(config=cfg)
                n += 1
            continue

        result = _json.loads(body)
        cfg = dict(job.config or {})
        if result.get("status") == "completed" and result.get("annotated_video_path"):
            JobResult.objects.filter(job_id=job.pk).update(
                annotated_video_path=result["annotated_video_path"])
            ann["status"] = "done"
            try:
                from apps.accounts import quota
                from .pricing import instance_for_device
                quota.charge(job.user, "annotated_video", result.get("execution_seconds"),
                             instance_for_device(result.get("device")), "annotate",
                             f"{job.pk}:{ann.get('started_at', '')}",
                             units=float(job.video.duration_seconds or 0))
            except Exception:
                logger.exception("annotate charge failed for job %s", job.pk)
        else:
            ann["status"] = "failed"
            ann["error"] = str(result.get("error_message", ""))[:300]
        cfg["annotate"] = ann
        Job.objects.filter(pk=job.pk).update(config=cfg)
        n += 1
    return n


def _poll_chunked_job(job, s3, age) -> int:
    """Advance one chunked job: collect landed chunk outputs, fail fast on any
    chunk failure, merge + complete when the last chunk lands. Returns 1 when
    the job reached a terminal state this pass."""
    import json as _json
    from datetime import timedelta
    from urllib.parse import urlparse
    from botocore.exceptions import ClientError
    from django.utils import timezone

    def _fail(msg):
        Job.objects.filter(pk=job.pk).update(
            status="failed", error_message=msg[:500], completed_at=timezone.now())
        _notify_pipeline(job.pk)
        return 1

    cfg = job.config or {}
    chunks = cfg["chunks"]
    changed = False
    for ch in chunks:
        if ch.get("result") is not None:
            continue
        p = urlparse(ch["output_uri"])
        try:
            body = s3.get_object(Bucket=p.netloc, Key=p.path.lstrip("/"))["Body"].read()
            res = _json.loads(body)
            if res.get("status") in ("failed", "cancelled"):
                return _fail(f"Chunk {ch['i']} failed: {res.get('error_message', 'unknown')}")
            ch["result"] = res
            changed = True
            continue
        except ClientError as e:
            if e.response.get("Error", {}).get("Code", "") not in {"NoSuchKey", "404", "NotFound"}:
                raise
        # No output yet — platform-level failure for this chunk?
        if ch.get("failure_uri"):
            fp = urlparse(ch["failure_uri"])
            try:
                body = s3.get_object(Bucket=fp.netloc, Key=fp.path.lstrip("/"))["Body"].read()
                return _fail(f"Chunk {ch['i']} — SageMaker inference failed: "
                             f"{body.decode('utf-8', errors='replace')}")
            except ClientError as e:
                if e.response.get("Error", {}).get("Code", "") not in {"NoSuchKey", "404", "NotFound"}:
                    raise
        # Stranded on EC2 with no capacity: this chunk moves to SageMaker.
        moved = gpu_transport.fail_over_if_due(ch.get("gpu"))
        if moved is not None:
            ch["gpu"] = moved.record
            if moved.output_uri:
                ch["output_uri"], ch["failure_uri"] = moved.output_uri, moved.failure_uri
            changed = True
    if changed:
        Job.objects.filter(pk=job.pk).update(config=cfg)

    if all(ch.get("result") is not None for ch in chunks):
        merged = _merge_chunk_results(job, chunks)
        _apply_result_to_job(job, merged)
        return 1
    if age > timedelta(hours=_JOB_TIMEOUT_HOURS):
        pending = sum(1 for ch in chunks if ch.get("result") is None)
        return _fail(f"Timed out: {pending}/{len(chunks)} chunks never returned after "
                     f"{_JOB_TIMEOUT_HOURS}h. Re-run the analysis.")
    return 0


def _remap_chunk_track_id(tid, chunk_i):
    """Namespace a chunk-local track id so ids can't collide across chunks
    (each chunk's tracker restarts numbering). Numeric ids below 1M stay
    numeric via a per-chunk offset; anything else gets a prefixed string,
    keeping the scheme collision-free in all cases."""
    try:
        tid_i = int(float(tid))
    except (TypeError, ValueError):
        return f"{chunk_i}_{tid}"
    if 0 <= tid_i < 1_000_000:
        return str(chunk_i * 1_000_000 + tid_i)
    return f"{chunk_i}_{tid_i}"


def _merge_chunk_results(job, chunks) -> dict:
    """One result dict from N chunk results: concatenated events/tracking CSVs
    (frame numbers are already absolute; track ids get namespaced) uploaded to
    the job's canonical keys, plus summed counts. Annotated video, per-track
    crops and interactions aren't merged (documented in summary_stats) —
    day-level foraging trips are recomputed from the merged events anyway."""
    import csv as _csv
    import io

    from config.storage import get_s3_client

    from apps.analysis import chunk_stitch

    s3c = get_s3_client()
    uid, mid = str(job.user_id), job.modal_job_id
    results = [ch["result"] for ch in chunks]
    merged_track_count = None

    def _read_rows(path):
        if not path:
            return []
        buf = io.BytesIO()
        try:
            s3c.download_to_stream("processed", path, buf)
        except Exception as e:  # noqa: BLE001 - a chunk with no rows is valid
            logger.warning("chunk csv read failed (%s): %s", path, e)
            return []
        return list(_csv.DictReader(io.StringIO(buf.getvalue().decode("utf-8", "replace"))))

    # Absolute start frame of each chunk after the first — the seams a track
    # can be cut at.
    boundaries = [int(ch["start_frame"]) for ch in chunks[1:]
                  if str(ch.get("start_frame", "")).lstrip("-").isdigit()]

    merged_paths = {}
    # The clip's tracks numbered 1, 2, 3 … across its chunks (memory/90), from
    # the tracking table; its events follow the same numbering.
    numbering = {}
    # Detections merge through the same path — they carry no track_id, so the
    # per-chunk id remap below is a no-op for them. Tracking goes first: the
    # events take its numbering.
    for kind, key in (("tracking_csv_path", f"{uid}/{mid}/tracking.csv"),
                      ("events_csv_path", f"{uid}/{mid}/events.csv"),
                      ("detections_csv_path", f"{uid}/{mid}/detections.csv")):
        fieldnames, all_rows = None, []
        for i, res in enumerate(results):
            rows = _read_rows(res.get(kind))
            if rows and fieldnames is None:
                fieldnames = list(rows[0].keys())
            for row in rows:
                if "track_id" in row:
                    row["track_id"] = _remap_chunk_track_id(row.get("track_id"), i)
                    if kind != "tracking_csv_path" and numbering:
                        row["track_id"] = numbering.get(row["track_id"], row["track_id"])
                all_rows.append(row)
        if kind == "tracking_csv_path" and all_rows:
            # Each chunk restarts its tracker, so a bee mid-flight at a seam
            # arrives as two namespaced ids. Rejoin them before anything counts
            # or times them, then number them 1, 2, 3 … with their chunk.
            renames = {}
            chunk_stitch.stitch(all_rows, boundaries, renames)
            numbering = chunk_stitch.renumber(all_rows, renames)
            if "chunk" not in fieldnames:
                fieldnames.insert(fieldnames.index("track_id") + 1 if "track_id" in fieldnames
                                  else len(fieldnames), "chunk")
            merged_track_count = chunk_stitch.distinct_track_count(all_rows)
        if fieldnames:
            out = io.StringIO()
            w = _csv.DictWriter(out, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
            s3c.upload_stream("processed", key,
                              io.BytesIO(out.getvalue().encode("utf-8")),
                              content_type="text/csv")
            merged_paths[kind] = key
        else:
            merged_paths[kind] = ""

    def _sum(k):
        return sum(int(r.get(k) or 0) for r in results)

    stats0 = (results[0].get("summary_stats") or {}) if results else {}
    merged_nest_bboxes = {}
    for res in results:
        for nest_id, bbox in ((res.get("summary_stats") or {}).get("nest_bboxes") or {}).items():
            merged_nest_bboxes.setdefault(str(nest_id), bbox)
    return {
        "status": "completed",
        "events_csv_path": merged_paths["events_csv_path"],
        "tracking_csv_path": merged_paths["tracking_csv_path"],
        "detections_csv_path": merged_paths["detections_csv_path"],
        "foraging_trips_csv_path": "",
        "interactions_csv_path": "",
        "crops_csv_path": "",
        "annotated_video_path": "",
        "total_events": _sum("total_events"),
        "entry_count": _sum("entry_count"),
        "exit_count": _sum("exit_count"),
        # Counted on the stitched rows. Summing each chunk's own figure counts
        # every bee that crossed a seam once per chunk it appeared in.
        "unique_tracks": (merged_track_count if merged_track_count is not None
                          else _sum("unique_tracks")),
        "nest_count": len(merged_nest_bboxes) or max(
            (int(r.get("nest_count") or 0) for r in results), default=0),
        "foraging_trip_count": _sum("foraging_trip_count"),
        "avg_trip_duration_sec": None,
        "interaction_count": _sum("interaction_count"),
        "summary_stats": {
            "video_fps": stats0.get("video_fps"),
            "chunked": len(chunks),
            # The nests a chunk saw are the nests the whole video has: union
            # them rather than dropping the geometry the ROI work depends on.
            "nest_bboxes": merged_nest_bboxes,
            "total_nests": len(merged_nest_bboxes),
            "note": "merged from chunked invocations; annotated video, "
                    "interactions and per-track crops are unavailable for chunked runs",
        },
        "execution_seconds": round(
            sum(float(r.get("execution_seconds") or 0) for r in results), 2),
    }


def _apply_result_to_job(job, result: dict) -> None:
    """Write the SageMaker result JSON into JobResult + finalize the Job."""
    from django.utils import timezone

    if result.get("status") in ("failed", "cancelled"):
        # "cancelled": the worker saw this job's cancel marker (memory/49).
        Job.objects.filter(pk=job.pk).update(
            status=result["status"],
            error_message=result.get("error_message", "Unknown SM failure"),
            completed_at=timezone.now(),
        )
        _notify_pipeline(job.pk)
        return

    # A sampled-detection job returns per-frame boxes rather than CSVs. Park
    # them in summary_stats (already a JSONField that passes through untouched)
    # so the pipeline step can read them without a new column.
    summary = dict(result.get("summary_stats") or {})
    # A photo's detections, crops and species (memory/45).
    if result.get("photo") is not None:
        summary["photo"] = result["photo"]
    if result.get("frames") is not None:
        summary["sampled_frames"] = result["frames"]
        summary["sampled_selection"] = result.get("selection", "uniform")

    JobResult.objects.update_or_create(
        job_id=job.pk,
        defaults={
            "events_csv_path": result.get("events_csv_path", ""),
            "tracking_csv_path": result.get("tracking_csv_path", ""),
            "detections_csv_path": result.get("detections_csv_path", ""),
            "foraging_trips_csv_path": result.get("foraging_trips_csv_path", ""),
            "interactions_csv_path": result.get("interactions_csv_path", ""),
            "crops_csv_path": result.get("crops_csv_path", ""),
            "annotated_video_path": result.get("annotated_video_path", ""),
            "total_events": result.get("total_events", 0),
            "entry_count": result.get("entry_count", 0),
            "exit_count": result.get("exit_count", 0),
            "unique_tracks": result.get("unique_tracks", 0),
            "nest_count": result.get("nest_count", 0),
            "foraging_trip_count": result.get("foraging_trip_count", 0),
            "avg_trip_duration_sec": result.get("avg_trip_duration_sec"),
            "interaction_count": result.get("interaction_count", 0),
            "summary_stats": summary,
        },
    )

    # Priced from what the run reports it ran on — see apps/analysis/pricing.py.
    priced = price_run(result)
    exec_secs = priced["execution_seconds"]
    cost_usd = priced["compute_cost_usd"]

    Job.objects.filter(pk=job.pk).update(
        status="completed", progress_pct=100,
        completed_at=timezone.now(),
        execution_seconds=exec_secs,
        gpu_seconds=priced["gpu_seconds"],
        stage_seconds=priced["stage_seconds"],
        gpu_tier=priced["gpu_tier"],
        compute_cost_usd=cost_usd,
    )

    try:
        from apps.accounts import quota
        cfg = job.config or {}
        if cfg.get("task") == "detect_photo":
            kind, units = "photo", 1
        elif cfg.get("task") == "pre_annotate":
            kind, units = "auto_label", int(cfg.get("max_frames") or 0)
        else:
            kind, units = "analysis", float(job.video.duration_seconds or 0)
        quota.charge(job.user, kind, exec_secs, priced["instance_type"], "job", job.pk,
                     units=units, cost_usd=cost_usd)
    except Exception as e:
        logger.error("Failed to charge credits for job %s: %s", job.pk, e)

    logger.info("Poll: Job %s completed — %s events, %.1fs, $%.4f",
                job.pk, result.get("total_events", 0), exec_secs, cost_usd)

    _notify_pipeline(job.pk)


def _notify_pipeline(job_pk) -> None:
    """If a finished Job belongs to a pipeline run, advance that run.

    Re-fetches the job fresh (callers use ``.update()``, leaving stale in-memory
    objects) and hands it to the pipelines engine. Never raises into the poller.
    """
    try:
        from apps.pipelines.engine import on_job_finished
        fresh = Job.objects.filter(pk=job_pk).first()
        if fresh and (fresh.config or {}).get("pipeline_run_id"):
            on_job_finished(fresh)
    except Exception:
        logger.exception("pipeline notify failed for job %s", job_pk)


def _video_job_config(base: dict, video, use_device_roi: bool) -> dict:
    """Per-video job config. When use_device_roi is on and the clip has a drawn
    layout — its own, its site's, or its unit's as in use when it was recorded
    (memory/52) — inject it so the run uses the human-set layout (the
    nest-detection model becomes a backup for clips without one). The SageMaker
    worker honours ``hotel_roi`` / ``nest_layout`` when present."""
    cfg = dict(base)
    if use_device_roi:
        from apps.devices.layouts import layout_for_video
        layout = layout_for_video(video)
        if layout["roi_override"]:
            cfg["hotel_roi"] = layout["roi_override"]     # normalized [x1,y1,x2,y2]
        if layout["roi_polygon"]:
            # The traced outline of that same ROI — the worker masks tracking to
            # it so background inside the bounding box is not analysed.
            cfg["hotel_polygon"] = layout["roi_polygon"]  # [[x,y], ...] normalized
        if layout["nest_layout"]:
            # [{id, box:[x1,y1,x2,y2], points?:[[x,y], ...], name?}, ...]
            cfg["nest_layout"] = layout["nest_layout"]
    return cfg


class BatchJobView(LoginRequiredMixin, View):
    """Submit analysis jobs for multiple videos via Modal parallel processing.

    Uses Modal's starmap() for true GPU parallelism — each video gets its own
    A10G container. No Django threads needed. Modal handles queueing and scaling.
    """

    def post(self, request):
        import threading
        from django.http import JsonResponse
        from django.utils import timezone as tz
        from .models import compute_config_hash

        is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest"

        def _fail(msg, status=400, level="error"):
            """Uniform error: JSON for AJAX (stay on the Processing page), else
            the classic message + redirect."""
            if is_ajax:
                return JsonResponse({"error": msg}, status=status)
            getattr(messages, level)(request, msg)
            return redirect("analysis:processing")

        video_ids = request.POST.getlist("video_ids")

        # Read config from form
        detection_mode = request.POST.get("detection_mode", "yolo")
        confidence = float(request.POST.get("confidence_threshold", 0.25))
        two_mode = request.POST.get("two_mode_tracking", "true") == "true"
        visualize = request.POST.get("visualize", "true") == "true"
        # gpu_tier is NOT read from the request any more: it never reached
        # SageMaker, so the choice only mis-priced the job. It is stamped from
        # the hardware the worker reports when the job completes.
        use_device_roi = request.POST.get("use_device_roi") in ("on", "true", "1")

        # Tracking runs the whole clip; the new Processing form marks itself
        # with analyses_form so an unchecked run_tracking = off.
        if request.POST.get("analyses_form"):
            run_tracking = request.POST.get("run_tracking") in ("on", "true", "1")
        else:
            run_tracking = True
        if not run_tracking:
            return _fail("Enable tracking to run analysis.", level="warning")

        config = {
            "detection_mode": detection_mode,
            "confidence_threshold": confidence,
            "two_mode_tracking": two_mode,
            "visualize": visualize,
            "run_tracking": run_tracking,
        }

        # Resolve custom model paths (separate for nest and bee)
        from apps.training.models import CustomModel
        custom_nest_model_path = ""
        custom_bee_model_path = ""
        for key, config_key in [("custom_nest_model", "custom_nest_model_path"), ("custom_bee_model", "custom_bee_model_path")]:
            model_id = request.POST.get(key, "")
            if model_id:
                try:
                    cm = CustomModel.objects.get(pk=model_id, user=request.user, is_active=True)
                    config[config_key] = cm.storage_key
                    if key == "custom_nest_model":
                        custom_nest_model_path = cm.storage_key
                    else:
                        custom_bee_model_path = cm.storage_key
                except CustomModel.DoesNotExist:
                    pass

        from apps.accounts import quota
        from apps.accounts.models import UserProfile
        profile, _ = UserProfile.objects.get_or_create(user=request.user)

        # Build queryset — owner or device-manager (viewers excluded).
        if video_ids:
            videos = Video.manageable(request.user).filter(pk__in=video_ids, status=Video.Status.READY)
        else:
            return _fail("No videos selected.", level="warning")

        # Deduplication: check which videos already have completed jobs with same config
        skipped = 0
        videos_to_process = []
        video_configs = {}  # per-video config (may carry the device's ROI/nest tubes)
        for video in videos.select_related("source", "device"):
            vcfg = _video_job_config(config, video, use_device_roi)
            video_configs[video.pk] = vcfg
            config_hash = compute_config_hash(video.pk, vcfg)

            # Check for existing completed or processing job with same hash
            existing = Job.objects.filter(
                user=request.user,
                video=video,
                config_hash=config_hash,
                status__in=[Job.Status.COMPLETED, Job.Status.PROCESSING, Job.Status.QUEUED],
            ).exists()

            if existing:
                skipped += 1
            else:
                videos_to_process.append(video)

        if not videos_to_process:
            msg = f"All {skipped} video(s) already analyzed with this configuration."
            if is_ajax:
                return JsonResponse({"ok": True, "submitted": 0, "skipped": skipped,
                                     "message": msg, "video_ids": []})
            messages.info(request, msg)
            return redirect("analysis:processing")

        # Credits: refuse the whole batch up front rather than stop part-way.
        try:
            est_total_credits = quota.check(
                request.user, [quota.video_work(v) for v in videos_to_process])
        except quota.QuotaExceeded as e:
            return _fail(e.message, status=402)

        # Create Job records
        jobs_data = []
        for video in videos_to_process:
            modal_job_id = f"modal_{uuid.uuid4().hex[:12]}"
            job = Job.objects.create(
                user=request.user,
                video=video,
                config=video_configs[video.pk],
                config_hash=compute_config_hash(video.pk, video_configs[video.pk]),
                status=Job.Status.PROCESSING,
                started_at=tz.now(),
                modal_job_id=modal_job_id,
            )
            jobs_data.append({
                "job_pk": job.pk,
                "job_id": modal_job_id,
                "user_id": str(request.user.pk),
                "video": video,
                "config": video_configs[video.pk],  # carries hotel_roi/nest_layout
            })

        # Spawn all jobs on Modal
        thread = threading.Thread(
            target=_spawn_gpu_batch,
            args=(jobs_data, detection_mode, confidence, custom_nest_model_path, custom_bee_model_path),
            daemon=True,
        )
        thread.start()

        msg = f"Submitted {len(jobs_data)} video(s)."
        if skipped:
            msg += f" Skipped {skipped} already analyzed."
        msg += f" Estimated: about {quota.fmt(est_total_credits)}."
        if is_ajax:
            return JsonResponse({
                "ok": True, "submitted": len(jobs_data), "skipped": skipped,
                "message": msg,
                "video_ids": [v.pk for v in videos_to_process],  # mark these processing
            })
        messages.success(request, msg)
        return redirect("analysis:processing")


class DownloadSpeciesCSVView(LoginRequiredMixin, View):
    """Export species/taxonomy observations (BioCLIP) as CSV — the second kind of
    processing output. One row per activity that has a best taxon. Optional
    ?device= filter (matches the Processing-hub filter)."""

    def get(self, request):
        import csv
        from django.http import HttpResponse
        from apps.devices.models import Device
        from apps.monitor.models import Activity

        qs = (Activity.objects
              .filter(device__in=Device.accessible(request.user), best_taxon__isnull=False)
              .select_related("device", "best_taxon", "video").order_by("-started_at"))
        device = request.GET.get("device", "")
        if device:
            qs = qs.filter(device_id=device)

        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = 'attachment; filename="beemonitor_species.csv"'
        w = csv.writer(response)
        w.writerow(["bee_hotel", "started_at", "taxon", "common_name", "rank",
                    "confidence", "individuals", "video"])
        for a in qs[:10000]:
            t = a.best_taxon
            w.writerow([
                a.device.name if a.device else "",
                a.started_at.isoformat() if a.started_at else "",
                t.name, t.common_name, t.rank,
                a.best_confidence, a.individual_count,
                a.video.title if a.video_id else "",
            ])
        return response


class JobResultsView(LoginRequiredMixin, TemplateView):
    template_name = "analysis/results.html"

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        # Device shares grant read access to results on the video's device.
        job = get_object_or_404(
            Job.objects.for_viewer(self.request.user).filter(
                clip_access(self.request.user, photos=True)), pk=self.kwargs["pk"])
        return results_context(self.request, job, self.request.GET.get("run"), ctx)


def results_context(request, job, run_param, ctx, share=None):
    """The clip page's context: ``JobResultsView``'s, and a batch share link's
    read-only copy of it (``share``, memory/89), which leaves out review,
    rendering, GPU time and crops, and keeps every link under the link."""
    public = share is not None
    ctx["job"] = job
    ctx["base_template"] = "public/base.html" if public else "base.html"
    ctx["public"] = public
    # Opened from a batch: its run, not the clip's newest (a re-run
    # re-uses the GPU job), for the tables, overlay, CSVs and votes.
    from apps.pipelines.executors import pin_run
    pinned = pin_run(job, run_param)
    ctx["run_q"] = f"?run={pinned.pk}" if pinned else ""
    # Whether the clip is reviewed: marked done, one shared call
    # (memory/74), with every event called.
    from apps.pipelines.review import reviewed_runs, run_for_review
    _rv = run_for_review(job, run_param)
    ctx["clip_reviewed"] = bool(_rv and _rv.pk in reviewed_runs([_rv]))
    # Previous / next clip of the batch, for reviewing clip after clip.
    from apps.pipelines import batches as pipeline_batches
    ctx["batch_nav"] = pipeline_batches.neighbours(pinned, share)
    # The per-clip CSVs: the signed-in route, or the share link's.
    def _csv(kind, with_run):
        if public:
            return reverse("public_clip_csv", args=[share.token, job.pk, kind])
        return reverse("analysis:results_csv", args=[job.pk, kind]) + (ctx["run_q"] if with_run else "")
    ctx["csv_urls"] = {k: _csv(k, k in ("events", "interactions", "trips"))
                       for k in ("events", "interactions", "trips", "tracks", "tracking", "detections")}
    from apps.videos.timecode import part_label
    ctx["part"] = part_label(job.config, job.video)

    try:
        job.result
    except JobResult.DoesNotExist:
        ctx["result"] = None
        return ctx
    # The run's re-tracked tables when it has them (memory/69).
    from apps.pipelines.retrack.run import effective_result
    result = effective_result(job)
    ctx["result"] = result

    # A photo job (memory/45) has no clip, tracks or tables: it is the
    # photo, its boxes and each insect's species, as on its run page.
    if job.video.kind == Video.Kind.PHOTO:
        from apps.pipelines.views import photo_view_of

        photo = (result.summary_stats or {}).get("photo")
        if photo:
            ctx["photo_view"] = photo_view_of(photo)
        return ctx

    # Build paths — use DB values or construct from modal_job_id as fallback
    user_id = str(job.user.pk)
    modal_id = job.modal_job_id or ""
    prefix = f"{user_id}/{modal_id}"

    tracking_path = result.tracking_csv_path or (f"{prefix}/tracking_results.csv" if modal_id else "")
    annotated_path = result.annotated_video_path or (f"{prefix}/annotated_video.mp4" if modal_id else "")

    # Downloads go through JobPrimitiveCsvView (memory/60): the same
    # exporters as the tables on this page, never the worker's raw file.
    # The browser keeps the boxes an hour: name the tracks they were built
    # from, so a re-track's new boxes aren't hidden behind the old ones.
    import hashlib as _hashlib
    tracks_v = _hashlib.sha1(tracking_path.encode()).hexdigest()[:10]
    if public:
        # Under the link: the media go through its own short-lived redirects.
        ctx["overlay_url"] = (reverse("public_overlay", args=[share.token, job.pk]) + f"?v={tracks_v}"
                              if tracking_path else "")
        if share.show_videos and job.video.storage_key:
            ctx["original_video_url"] = reverse("public_video", args=[share.token, job.video.pk])
        ctx["tracking_csv_url"] = ctx["csv_urls"]["tracking"] if tracking_path else ""
    else:
        if tracking_path:
            ctx["tracking_csv_url"] = _generate_presigned_url(tracking_path)
        ctx["overlay_url"] = (reverse("analysis:track_overlay", args=[job.pk])
                              + (ctx["run_q"] + "&" if ctx["run_q"] else "?") + f"v={tracks_v}"
                              if tracking_path else "")
        if annotated_path:
            ctx["annotated_video_url"] = _generate_presigned_url(annotated_path)

        # Original video SAS URL
        if job.video.storage_key:
            ctx["original_video_url"] = _generate_presigned_url(
                job.video.storage_key, container="raw-videos"
            )

    # Raw detector output, before the tracker associated boxes into tracks.
    # Offered only when the result recorded a path: unlike tracking, a run
    # can legitimately produce no detections file, and presigning never
    # checks existence — a constructed fallback would hand back a button
    # that 404s, which reads as a broken download rather than a step that
    # was never run.
    if result.detections_csv_path:
        ctx["detections_csv_url"] = (ctx["csv_urls"]["detections"] if public else
                                     _generate_presigned_url(result.detections_csv_path))

    # Tracking is the worker's own file because for tracking the worker's
    # file IS the answer.
    ctx["tracking_data"] = _load_csv_from_storage(tracking_path)

    # Events and interactions are computed, not read. Rendering the
    # worker's interactions CSV here made this page disagree with the batch
    # export of the same clip — and the worker matches an insect to a
    # reference by centroid distance under a flat 50 px, so a bee inside a
    # large flower is in neither its table nor this one.
    from apps.pipelines import executors as pipeline_executors
    from apps.pipelines import primitives
    from apps.pipelines import tracks as track_tables

    # One row per track with its species and marker; the same identity
    # rides on the events and interactions rows. Every table here is built
    # by the same exporters as its CSV (memory/60), so the page and the
    # download can't disagree.
    tracks_rows, by_track, fps, start = job_tracks(job, ctx["tracking_data"])
    ctx["tracks_data"] = _rows_as_table(tracks_rows, track_tables.TRACK_FIELDS)
    ctx["tracking_data"] = _rows_as_table(
        track_tables.tracking_export(_table_dicts(ctx["tracking_data"]), by_track, fps, start),
        track_tables.TRACKING_FIELDS)

    from apps.pipelines import interaction_review
    ctx["interactions_data"] = _rows_as_table(
        track_tables.primitive_with_identity(
            "interactions", pipeline_executors.primitives_for_job(job, "interactions"),
            by_track, fps, start, reviews=interaction_review.summaries_for_job(job),
            added=interaction_review.added_for_job(job)),
        list(primitives.INTERACTION_FIELDS) + track_tables.IDENTITY_FIELDS
        + ["with_species", "with_marker_id"])
    from apps.pipelines import review as event_review
    ctx["events_data"] = _rows_as_table(
        track_tables.primitive_with_identity(
            "events", pipeline_executors.primitives_for_job(job, "events"),
            by_track, fps, start, reviews=event_review.summaries_for_job(job),
            added=event_review.added_for_job(job)),
        list(primitives.EVENT_FIELDS) + track_tables.IDENTITY_FIELDS)
    ctx["analysis_notes"] = pipeline_executors.analysis_notes_for_job(job)
    # Which tables this clip's pipeline has steps for (memory/60): a table
    # it didn't ask for is not computed here, so this page and the batch
    # say the same thing.
    ctx["measured"] = pipeline_executors.measured_kinds(job)
    # Event review (memory/62): who may vote here, and how far it got.
    from apps.pipelines import review as event_review
    review_run = event_review.run_for_job(job)
    may_review = bool(not public and review_run
                      and event_review.can_review(request.user, review_run))
    ctx["can_review"] = may_review and "events" in ctx["measured"]
    # Interactions are reviewed whether or not the pipeline has an Events
    # step (memory/88): an interactions-only pipeline has them alone.
    ctx["can_review_interactions"] = may_review and "interactions" in ctx["measured"]
    ctx["review_counts"] = (event_review.event_review_counts(review_run)
                            if review_run and "events" in ctx["measured"] else None)
    ctx["interaction_review_counts"] = None
    if review_run and "interactions" in ctx["measured"]:
        from apps.pipelines import interaction_review
        try:
            ctx["interaction_review_counts"] = interaction_review.counts(review_run)
        except Exception:  # noqa: BLE001 - the tile shows the count without them
            logger.exception("interaction review counts for job %s", job.pk)
    from apps.pipelines import period
    ctx["has_trips"] = bool(review_run and period.has_trips(review_run.pipeline))

    # The page shows the head of each long table; the CSV beside it has
    # every row. A 10-minute clip's tracking table is ~100k rows x 17
    # columns, and writing all of it into the HTML (hidden or not) made the
    # page take minutes to load. Counts and tiles still read the totals.
    for key in ("tracking_data", "events_data", "interactions_data"):
        table = ctx.get(key) or {}
        rows = table.get("rows") or []
        if len(rows) > RESULTS_PREVIEW_ROWS:
            table["rows"] = rows[:RESULTS_PREVIEW_ROWS]
            table["preview"] = RESULTS_PREVIEW_ROWS

    # The base measurements this clip produced, not derived answers.
    # Entries/Exits/Nests/Trips were four ways of slicing the event table,
    # and on a pipeline that measured none of them they were four zeros —
    # which reads as "nothing happened" rather than "nothing was asked".
    # Trips and visits are reads over these; the reader can do their own.
    from apps.pipelines.templatetags.batch_extras import duration_min

    stats = result.summary_stats or {}
    # The tiles count the tables on this page. They used to read
    # JobResult.total_events and JobResult.interaction_count — the worker's
    # own counters — so a clip could head a 38-row events table with
    # "Events 0", and the tile disagreed with both the table under it and
    # the CSV beside it. Tracks stays the worker's figure because the
    # tracking table IS the worker's file.
    measured = ctx.get("measured") or set()

    def _count(kind, key):
        if kind not in measured:
            return "—"
        return (ctx.get(key) or {}).get("total", 0)

    tiles = [
        {"label": "Tracks", "value": result.unique_tracks, "color": "text-blue-600"},
        {"label": "Events", "value": _count("events", "events_data"),
         "color": "text-gray-900",
         "hint": "" if "events" in measured else "No Events step in this pipeline",
         "review": ctx.get("review_counts")},
        {"label": "Interactions", "value": _count("interactions", "interactions_data"),
         "color": "text-purple-600",
         "hint": "" if "interactions" in measured else "No Interactions step in this pipeline",
         "review": ctx.get("interaction_review_counts")},
    ]
    if job.video.duration_seconds:
        # Part of a clip (memory/53): the length analysed, of the whole.
        window = _window_frames(job.config or {}, job.video)
        value = duration_min(job.video.duration_seconds)
        if window:
            start = float((job.config or {}).get("start_seconds") or 0)
            end = float((job.config or {}).get("end_seconds") or job.video.duration_seconds)
            value = f"{duration_min(max(end - start, 0))} of {value}"
        tiles.append({"label": "Length", "value": value, "color": "text-gray-900"})
    if job.execution_seconds and not public:
        tiles.append({"label": "GPU time",
                      "value": duration_min(job.execution_seconds),
                      "color": "text-gray-500"})
    ctx["stat_tiles"] = tiles

    if public:
        # No crops, renders or per-crop files on a share link (memory/89).
        ctx["track_crops"] = []
        return ctx

    # Per-track crops (for later species ID): presign each track's crop keys.
    manifest = stats.get("crops_manifest") or {}
    # Each track's species / marker vote (worker, after tracking).
    by_track = (stats.get("identification") or {}).get("by_track") or {}
    if stats.get("track_votes_csv"):
        ctx["track_votes_url"] = _generate_presigned_url(stats["track_votes_csv"])
    track_crops = []
    total_crops = 0
    if manifest:
        for track_id in sorted(manifest, key=lambda t: int(t) if str(t).isdigit() else t):
            keys = manifest[track_id] or []
            thumbs = [u for k in keys if (u := _generate_presigned_url(k))]
            if thumbs:
                track_crops.append({
                    "track_id": track_id, "crops": thumbs,
                    "ident": by_track.get(str(track_id)) or {},
                    # How many the track has in all (worker records it;
                    # None on older jobs, which still get the button).
                    "total": (stats.get("crops_per_track") or {}).get(str(track_id)),
                })
                total_crops += len(thumbs)
    ctx["track_crops"] = track_crops
    # The manifest holds a sample per track; the real count rides beside it.
    ctx["total_crops"] = stats.get("crops_total") or total_crops
    if result.crops_csv_path:
        ctx["crops_csv_url"] = _generate_presigned_url(result.crops_csv_path)

    # Annotated-video generation state (post-analysis, on demand).
    ann = (job.config or {}).get("annotate") or {}
    ctx["annotate_status"] = ann.get("status", "")
    ctx["can_annotate"] = bool(tracking_path) and ann.get("status") != "processing"
    if ctx["can_annotate"]:
        from apps.accounts import quota
        # Shown in GPU-hours, never seconds (the template converts).
        ctx["render_gpu_seconds"] = (quota.seconds_per_unit("annotated_video", quota.VIDEO_INSTANCE)
                                     * quota.clip_seconds(job.video))
        ctx["render_layers"] = [
            ("boxes", "Boxes and ids"), ("species", "Species on the label"),
            ("trails", "Trails (last 2 s)"), ("lost", "Lost tracks (dashed)"),
            ("regions", "ROI and reference objects"), ("events", "Events"),
            ("interactions", "Interactions"), ("clock", "Clock (clip time and timestamp)"),
        ]

    return ctx


class GenerateAnnotatedVideoView(LoginRequiredMixin, View):
    """Render the overlay into an MP4 for a finished job — the player's picture,
    drawn by the GPU from a render spec (memory/61), as its own invocation so
    it can't stall the analysis."""

    def post(self, request, pk):
        from django.shortcuts import redirect
        from django.utils import timezone

        # Rendering costs GPU money — owner or device MANAGER only.
        job = get_object_or_404(Job.objects.for_viewer(request.user), pk=pk,
                                video__in=Video.manageable(request.user))
        # The run the page was opened from (memory/62): a re-run re-uses the
        # clip's GPU job, so without it the render read another run's references.
        from django.urls import reverse
        from apps.pipelines.executors import pin_run
        pinned = pin_run(job, request.GET.get("run"))
        run_q = f"?run={pinned.pk}" if pinned else ""

        def back():
            return redirect(reverse("analysis:results", args=[pk]) + run_q)
        try:
            result = job.result
        except JobResult.DoesNotExist:
            result = None
        tracking_path = getattr(result, "tracking_csv_path", "") if result else ""
        if not tracking_path:
            messages.warning(request, "This job has no tracking data to annotate.")
            return back()

        from apps.accounts import quota
        try:
            quota.check(request.user, [quota.Work(
                "annotated_video", quota.VIDEO_INSTANCE, quota.clip_seconds(job.video))])
        except quota.QuotaExceeded as e:
            messages.error(request, e.message)
            return back()

        import io as _io

        from . import overlay
        from .overlay_spec import layers_from

        # The renderer draws from the player's own picture (memory/61): the
        # stored boxes, the run's saved events and interactions, the pipeline's
        # ROI and references, the style, and the layers that were on.
        annotate_job_id = f"annot_{uuid.uuid4().hex[:12]}"
        spec_key = f"{job.user_id}/{annotate_job_id}/render_spec.json.gz"
        try:
            spec = render_spec(job, layers_from(request.POST))
            get_s3_client().upload_stream(
                "processed", spec_key, _io.BytesIO(overlay.encode(spec)),
                content_type="application/json")
        except Exception as e:  # noqa: BLE001
            logger.exception("render spec failed for job %s", pk)
            messages.error(request, f"Could not prepare the render: {e}")
            return back()
        payload = {
            "task": "annotate_video",
            "job_id": annotate_job_id,
            "user_id": str(job.user_id),
            "video_blob_path": job.video.storage_key,
            "render_spec_path": spec_key,
        }
        try:
            sent = gpu_transport.send(
                annotate_job_id, payload, settings.SAGEMAKER_ENDPOINT_NAME,
                lambda: _invoke_endpoint_async(
                    annotate_job_id, _put_inference_payload(annotate_job_id, payload)))
            output_uri = sent.output_uri
        except Exception as e:
            logger.exception("annotate spawn failed for job %s", pk)
            messages.error(request, f"Could not start annotation: {e}")
            return back()

        cfg = dict(job.config or {})
        cfg["annotate"] = {"status": "processing", "output_uri": output_uri,
                           "started_at": timezone.now().isoformat(), "gpu": sent.record}
        Job.objects.filter(pk=pk).update(config=cfg)
        messages.info(request, "Rendering the annotated video — this runs in the "
                               "background; refresh in a couple of minutes.")
        return back()


def _fetch_weather_data(start_date: str, end_date: str, lat: float = 40.79, lon: float = -77.86) -> dict:
    """Fetch historical hourly + daily weather from Open-Meteo (free, no API key).

    Returns dict with 'hourly' and 'daily' lists.
    """
    import urllib.request

    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly=temperature_2m,precipitation,relative_humidity_2m,wind_speed_10m"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum"
        f"&timezone=auto"
    )

    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        hourly = data.get("hourly", {})
        hourly_times = hourly.get("time", [])
        hourly_result = []
        for i, t in enumerate(hourly_times):
            hourly_result.append({
                "time": t,
                "temp_c": hourly.get("temperature_2m", [None])[i],
                "precipitation_mm": hourly.get("precipitation", [0])[i] or 0,
                "humidity_pct": hourly.get("relative_humidity_2m", [None])[i],
                "wind_kmh": hourly.get("wind_speed_10m", [None])[i],
            })

        daily = data.get("daily", {})
        daily_times = daily.get("time", [])
        daily_result = []
        for i, d in enumerate(daily_times):
            daily_result.append({
                "date": d,
                "temp_max": daily.get("temperature_2m_max", [None])[i],
                "temp_min": daily.get("temperature_2m_min", [None])[i],
                "precipitation_mm": daily.get("precipitation_sum", [0])[i] or 0,
            })

        return {"hourly": hourly_result, "daily": daily_result}
    except Exception as e:
        logger.warning("Weather fetch failed: %s", e)
        return {"hourly": [], "daily": []}


class TrackCropsView(LoginRequiredMixin, View):
    """Every crop of one track, in frame order, as presigned URLs.

    The job page shows each track's best crops (summary_stats manifest); this
    is what "Show all crops" loads, on demand, from track_crops.csv — a track
    can have hundreds, so they are never all presigned up front.
    """

    def get(self, request, pk, track_id):
        from apps.pipelines.ops import _read_csv

        job = get_object_or_404(Job.objects.for_viewer(request.user).filter(
            clip_access(request.user, photos=True)), pk=pk)
        from apps.pipelines.executors import pin_run
        from apps.pipelines.retrack.run import effective_result
        pin_run(job, request.GET.get("run"))
        # A re-tracked run's crops are under its new track ids (memory/69).
        result = effective_result(job)
        df = _read_csv(getattr(result, "crops_csv_path", "") or "") if result else None
        crops = []
        if df is not None and len(df) and {"track_id", "crop_key"} <= set(df.columns):
            rows = df[df["track_id"].astype(str) == str(track_id)]
            if "frame" in rows.columns:
                rows = rows.sort_values("frame")
            for _, r in rows.iterrows():
                url = _generate_presigned_url(r["crop_key"])
                if url:
                    item = {"url": url, "frame": int(r["frame"]) if "frame" in r else None}
                    if "sharpness" in r and r["sharpness"] == r["sharpness"]:
                        item["sharpness"] = round(float(r["sharpness"]), 1)
                    crops.append(item)
        return JsonResponse({"track_id": track_id, "crops": crops})


class TrackOverlayView(LoginRequiredMixin, View):
    """The tracks to draw over the original video, per frame (memory/46).

    Built from the tracking CSV the first time a clip is opened and kept beside
    it, so later views are one small S3 read. Fetched by the page after it has
    loaded; nothing of it is in the HTML.
    """

    def get(self, request, pk):
        job = get_object_or_404(Job.objects.for_viewer(request.user).filter(
            clip_access(request.user)), pk=pk)
        from apps.pipelines.executors import pin_run
        pin_run(job, request.GET.get("run"))
        return overlay_response(request, job)


def overlay_response(request, job, cache_control="private, max-age=3600"):
    """One job's overlay payload (memory/46). Shared by the signed-in clip pages
    and a public batch share link.

    The boxes are built once and stored beside the tracking CSV. The events,
    interactions, ROI and references (``?part=events``) are NOT stored: they
    are read from the run's saved rows on every request, so a recount or a
    rule change shows at once (memory/60, memory/61).
    """
    import gzip as _gzip
    import json as _json

    result = getattr(job, "result", None)
    if not (getattr(result, "tracking_csv_path", "") if result else ""):
        raise Http404("This clip has no tracks.")

    if request.GET.get("part") == "events":
        response = HttpResponse(_json.dumps(overlay_live(job, request.user), separators=(",", ":")),
                                content_type="application/json")
        response["Cache-Control"] = "private, no-store"
        return response

    body = stored_overlay(job)
    if "gzip" in request.META.get("HTTP_ACCEPT_ENCODING", ""):
        response = HttpResponse(body, content_type="application/json")
        response["Content-Encoding"] = "gzip"
    else:
        response = HttpResponse(_gzip.decompress(body), content_type="application/json")
    response["Cache-Control"] = cache_control
    return response


def stored_overlay(job):
    """The stored boxes payload (gzip'd JSON), built and stored on first use."""
    import io as _io

    from . import overlay

    from apps.pipelines.retrack.run import effective_result

    # The run's re-tracked tracks when it has them (memory/69): stored beside
    # their own CSV, so the GPU's and the re-tracked overlays never mix.
    tracking_path = effective_result(job).tracking_csv_path
    s3 = get_s3_client()
    key = overlay.stored_path(tracking_path)
    try:
        buf = _io.BytesIO()
        s3.download_to_stream("processed", key, buf)
        if buf.getvalue():
            return buf.getvalue()
    except Exception:  # noqa: BLE001 - not built yet
        pass

    buf = _io.BytesIO()
    try:
        s3.download_to_stream("processed", tracking_path, buf)
    except Exception as e:  # noqa: BLE001
        logger.error("overlay: tracking CSV unreadable (%s): %s", tracking_path, e)
        raise Http404("This clip's tracks could not be read.")
    text = buf.getvalue().decode("utf-8", "replace")
    tracks_rows, _by_track, fps, _start = job_tracks(job, _load_csv_from_text(text))
    body = overlay.encode(overlay.build(text, tracks_rows, fps))
    try:
        s3.upload_stream("processed", key, _io.BytesIO(body), content_type="application/json")
    except Exception as e:  # noqa: BLE001 - serve it anyway
        logger.warning("overlay: could not store %s: %s", key, e)
    return body


def overlay_live(job, user=None):
    """What the overlay draws on top of the boxes, read live from the run:

    - ``events``: ``[frame, track_id, action, reference, end_frame, at_edge,
      event_key, your_verdict, accepted, rejected]`` (memory/62)
    - ``interactions``: ``[start_frame, end_frame, track_id, with, relation,
      min_distance_bl, interaction_key, call]``; ``call`` is ``{verdict,
      reason, by, true_start, true_end}`` or null (memory/88)
    - ``regions``: the pipeline's ROI and reference objects (0..1 outlines)
    - ``style``: how everything is drawn (``overlay_spec.STYLE``), so the
      player and the rendered video read one spec.
    """
    from apps.pipelines import executors as pipeline_executors
    from apps.pipelines import ops, primitives

    from .overlay_spec import STYLE

    def _int(v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return None

    from apps.pipelines import review as event_review

    run = pipeline_executors._run_for_job(job)
    summaries = event_review.event_summaries(run) if run is not None else {}
    # Each event's call, whoever made it (memory/74): any reviewer may change it.
    calls = event_review.current_calls(run, user) if run is not None else {}
    from apps.pipelines import interaction_review
    icalls = interaction_review.current_calls(run, user)
    events, interactions = [], []
    try:
        for e in primitives.normalized(
                "events", pipeline_executors.primitives_for_job(job, "events")):
            frame, tid = _int(e.get("frame")), _int(e.get("track_id"))
            if frame is None or tid is None:
                continue
            key = event_review.event_key(e)
            s = summaries.get(key) or {}
            call, by = calls.get(key, (None, None))
            events.append([frame, tid, e.get("action") or "", str(e.get("reference") or ""),
                           _int(e.get("end_frame")), e.get("at_edge"),
                           key, call, s.get("accepted", 0), s.get("rejected", 0), by])
        for r in primitives.normalized(
                "interactions", pipeline_executors.primitives_for_job(job, "interactions")):
            start, end, tid = _int(r.get("start_frame")), _int(r.get("end_frame")), _int(r.get("track_id"))
            if None in (start, end, tid):
                continue
            other = r.get("with")
            if r.get("relation") == primitives.NEAR:
                other = _int(other)
            ikey = interaction_review.interaction_key(r)
            interactions.append([start, end, tid, other, r.get("relation") or "",
                                 r.get("min_distance_bl"), ikey, icalls.get(ikey)])
    except Exception as exc:  # noqa: BLE001 - boxes without events still help
        logger.warning("overlay: events unavailable for job %s: %s", job.pk, exc)

    def _outline(box, points):
        return [list(p) for p in (points or [(box[0], box[1]), (box[2], box[1]),
                                             (box[2], box[3]), (box[0], box[3])])]

    geometry = pipeline_executors.geometry_for_job(job)
    regions = []
    roi = geometry.get("hotel_roi")
    if roi and len(roi) == 4:
        # The tracking area: drawn, never counted against (memory/60).
        regions.append({"label": "ROI", "kind": "roi",
                        "points": _outline(roi, geometry.get("hotel_polygon"))})
    regions += [{"label": r["id"], "kind": "reference", "points": _outline(r["box"], r["points"])}
                for r in ops.roi_references(geometry)]
    # Events reviewers said the system missed (memory/62 §3b):
    # [frame, track_id|null, action, reference, end_frame, id, by, yours,
    #  removable]: anyone who may review the clip may take it back, whoever
    # added it (review.remove_added, memory/74).
    added = []
    if run is not None:
        uid = getattr(user, "pk", None) if user is not None else None
        removable = user is not None and event_review.can_review(user, run)
        for a in event_review.added_rows(run):
            yours = uid is not None and uid == a["user_id"]
            added.append([a["frame"], _int(a["track_id"]), a["action"], a["reference"],
                          a["end_frame"], a["id"], a["user"], yours, removable])
    # Interactions reviewers added as missed (memory/88): [start, end,
    # track|null, with, relation, id, by, yours, removable].
    added_interactions = []
    if run is not None:
        for a in interaction_review.added_rows(run):
            yours = uid is not None and uid == a["user_id"]
            other = _int(a["with"]) if a["relation"] == primitives.NEAR else a["with"]
            added_interactions.append([a["start_frame"], a["end_frame"], _int(a["track_id"]),
                                       other, a["relation"], a["id"], a["user"], yours, removable])
    return {"events": events, "interactions": interactions, "regions": regions,
            "added": added, "added_interactions": added_interactions, "style": STYLE,
            **_overlay_groups(run, user)}


def _overlay_groups(run, user):
    """Each track's insect group for the player (memory/65): ``groups`` is
    ``{track: [group, counted, why, crops said, top species, family]}``, and
    ``group_options`` / ``can_regroup`` drive the panel's "Change its group"."""
    if run is None:
        return {}
    from apps.pipelines import regroup

    _i, step = regroup.group_step(run)
    if step is None:
        return {}
    out = (run.context or {}).get(step["id"]) or {}
    groups = {t: [g.get("group"), bool(g.get("counted", True)), g.get("why", ""),
                  g.get("said", ""), g.get("top", ""), g.get("family", "")]
              for t, g in (out.get("track_groups") or {}).items()}
    return {"groups": groups, "group_filter": bool(out.get("group_filter")),
            "group_options": out.get("group_options") or [],
            "can_regroup": bool(user is not None and regroup.can_regroup(user, run))}


def render_spec(job, layers):
    """Everything the GPU renderer draws (memory/61): the stored boxes, the live
    events/interactions/references, the style, the layers asked for, the
    clip's start and its mount — so the rendered video is the player's picture."""
    import gzip as _gzip
    import json as _json

    from apps.videos import timing

    spec = _json.loads(_gzip.decompress(stored_overlay(job)))
    spec.update(overlay_live(job))
    # The GPU renderer unpacks exactly six fields per event and per
    # interaction; the review's key, calls and counts (memory/62, memory/88)
    # are the player's only. A seventh field fails the whole render.
    spec["events"] = [r[:6] for r in spec.get("events") or []]
    spec["interactions"] = [r[:6] for r in spec.get("interactions") or []]
    device = getattr(job.video, "device", None)
    spec.update({
        "v": 1,
        "layers": layers,
        "rotate_180": bool(getattr(device, "rotate_180", False)),
        "clip_start": timing.iso(timing.clip_start(job.video)),
    })
    return spec


def clip_access(user, photos=False):
    """Which jobs' clip pages a user may open: clips they can see (their own,
    shared devices), and the clips of batches they were invited to review or
    view (memory/62)."""
    from django.db.models import Q

    from apps.pipelines.review import member_job_ids

    return (Q(video__in=Video.accessible(user, photos=photos))
            | Q(pk__in=member_job_ids(user)))


class EventReviewView(LoginRequiredMixin, View):
    """Record, change or take back one reviewer's call on an event (memory/62).

    JSON body ``{"event_key", "verdict": "accepted"|"rejected"|null, "reason"}``.
    Only the run's launcher and the batch's invited reviewers may vote.
    """

    def post(self, request, pk):
        import json as _json

        from apps.pipelines import review as event_review

        job = get_object_or_404(Job, pk=pk)
        run = event_review.run_for_review(job, request.GET.get("run"))
        if run is None or not event_review.can_review(request.user, run):
            raise Http404("You can't review this clip.")
        try:
            body = _json.loads(request.body or b"{}")
            verdict = event_review.set_event_vote(
                run, request.user, str(body["event_key"]), body.get("verdict"),
                body.get("reason", ""))
        except (KeyError, ValueError, TypeError) as e:
            return JsonResponse({"ok": False, "error": str(e)}, status=400)
        return JsonResponse({"ok": True, "verdict": verdict,
                             "counts": event_review.event_review_counts(run)})


class InteractionReviewView(LoginRequiredMixin, View):
    """Make, change or take back the call on an interaction (memory/88).

    JSON body ``{"interaction_key", "verdict": "accepted"|"rejected"|null,
    "reason", "true_start_frame", "true_end_frame"}``; a true frame left out
    or null means the detected one was right. Who may: as for events.
    """

    def post(self, request, pk):
        import json as _json

        from apps.pipelines import interaction_review
        from apps.pipelines import review as event_review

        job = get_object_or_404(Job, pk=pk)
        run = event_review.run_for_review(job, request.GET.get("run"))
        if run is None or not event_review.can_review(request.user, run):
            raise Http404("You can't review this clip.")
        try:
            body = _json.loads(request.body or b"{}")
            call = interaction_review.set_vote(
                run, request.user, str(body["interaction_key"]), body.get("verdict"),
                body.get("reason", ""), body.get("true_start_frame"), body.get("true_end_frame"))
        except (KeyError, ValueError, TypeError) as e:
            return JsonResponse({"ok": False, "error": str(e)}, status=400)
        return JsonResponse({"ok": True, "call": call,
                             "counts": interaction_review.counts(run)})


class TrackGroupView(LoginRequiredMixin, View):
    """Change the insect group a track counts as, from the review (memory/65).

    JSON ``{"track", "group", "scope": "track"|"name"|"genus"|"family"}``; an
    empty group takes the rule away. The run's launcher only: the grouping is
    part of their pipeline. This clip is recounted before the reply.
    """

    def post(self, request, pk):
        import json as _json

        from apps.pipelines import regroup
        from apps.pipelines import review as event_review

        job = get_object_or_404(Job, pk=pk)
        run = event_review.run_for_review(job, request.GET.get("run"))
        if run is None or not regroup.can_regroup(request.user, run):
            raise Http404("You can't change the groups of this clip.")
        try:
            body = _json.loads(request.body or b"{}")
            done = regroup.set_group(run, request.user, str(body.get("scope") or "track"),
                                     int(body["track"]), body.get("group") or "")
        except (KeyError, ValueError, TypeError) as e:
            return JsonResponse({"ok": False, "error": str(e)}, status=400)
        return JsonResponse({"ok": True, **done})


class ClipReviewedView(LoginRequiredMixin, View):
    """Mark the clip reviewed, or take it back, whoever marked it (memory/74):
    JSON ``{"reviewed": true|false}``. A clip with nothing to vote on counts as
    reviewed only this way. Refused (``open``: how many) while any of its
    events has no call: reviewed means every event is called."""

    def post(self, request, pk):
        import json as _json

        from apps.pipelines import review as event_review
        from apps.pipelines.models import ClipReview

        job = get_object_or_404(Job, pk=pk)
        run = event_review.run_for_review(job, request.GET.get("run"))
        if run is None or not event_review.can_review(request.user, run):
            raise Http404("You can't review this clip.")
        try:
            done = bool(_json.loads(request.body or b"{}").get("reviewed", True))
        except ValueError:
            return JsonResponse({"ok": False, "error": "Bad JSON."}, status=400)
        if done:
            still_open = event_review.open_events(run)
            if still_open:
                return JsonResponse({"ok": False, "open": still_open, "error": (
                    f"{still_open} event{'s' if still_open != 1 else ''} still "
                    f"{'have' if still_open != 1 else 'has'} no call. Call every event "
                    "Yes or No before marking the clip reviewed.")}, status=400)
            ClipReview.objects.get_or_create(run=run, user=request.user)
        else:
            ClipReview.objects.filter(
                run_id__in=list(event_review.shared_job_runs([run], "clip_reviews"))).delete()
        return JsonResponse({"ok": True, "reviewed": done})


class AddMissedEventView(LoginRequiredMixin, View):
    """Add an event the system missed, or take one back (memory/62 §3b).

    JSON ``{"frame", "action", "reference", "track_id", "end_frame", "note",
    "force"}`` adds; ``{"remove": id}`` removes. Adding next to a detected
    event of the same tube and action (within 2 s) is refused with
    ``duplicate`` until the reviewer confirms with ``force``.

    ``"kind": "interaction"`` does the same for a missed interaction (memory/88):
    ``{"start_frame", "end_frame", "relation", "with", "track_id", "note",
    "force"}`` adds, ``{"remove": id}`` removes; a detected one of the same
    relation and partner overlapping it is a ``duplicate``.
    """

    def post(self, request, pk):
        import json as _json

        from apps.pipelines import interaction_review
        from apps.pipelines import review as event_review
        from apps.pipelines.ops import fps_with_source

        job = get_object_or_404(Job, pk=pk)
        run = event_review.run_for_review(job, request.GET.get("run"))
        if run is None or not event_review.can_review(request.user, run):
            raise Http404("You can't review this clip.")
        try:
            body = _json.loads(request.body or b"{}")
        except ValueError:
            return JsonResponse({"ok": False, "error": "bad JSON"}, status=400)
        if body.get("kind") == "interaction":
            return self._interaction(request, job, run, body)
        if body.get("remove") is not None:
            gone = event_review.remove_added(run, request.user, body["remove"])
            return JsonResponse({"ok": gone, "removed": gone,
                                 "counts": event_review.event_review_counts(run)},
                                status=200 if gone else 404)
        result = getattr(job, "result", None)
        fps = fps_with_source((result.summary_stats if result else {}) or {}, job.video)[0]
        try:
            added = event_review.add_event(
                run, request.user, frame=body.get("frame"), action=body.get("action"),
                reference=body.get("reference"), track_id=body.get("track_id") or "",
                end_frame=body.get("end_frame"), note=body.get("note") or "", fps=fps,
                force=bool(body.get("force")))
        except event_review.Duplicate as d:
            return JsonResponse({"ok": False, "duplicate": True, "error": str(d),
                                 "near": {"frame": d.row.get("frame"),
                                          "track_id": d.row.get("track_id")}}, status=409)
        except ValueError as e:
            return JsonResponse({"ok": False, "error": str(e)}, status=400)
        return JsonResponse({"ok": True, "id": added.pk, "reference": added.reference,
                             "counts": event_review.event_review_counts(run)})

    def _interaction(self, request, job, run, body):
        from apps.pipelines import interaction_review
        from apps.pipelines.ops import fps_with_source

        if body.get("remove") is not None:
            gone = interaction_review.remove_added(run, request.user, body["remove"])
            return JsonResponse({"ok": gone, "removed": gone,
                                 "counts": interaction_review.counts(run)},
                                status=200 if gone else 404)
        result = getattr(job, "result", None)
        fps = fps_with_source((result.summary_stats if result else {}) or {}, job.video)[0]
        try:
            added = interaction_review.add_interaction(
                run, request.user, start_frame=body.get("start_frame"),
                end_frame=body.get("end_frame"), relation=body.get("relation"),
                partner=body.get("with"), track_id=body.get("track_id") or "",
                note=body.get("note") or "", fps=fps, force=bool(body.get("force")))
        except interaction_review.Duplicate as d:
            return JsonResponse({"ok": False, "duplicate": True, "error": str(d),
                                 "near": {"frame": d.row.get("start_frame"),
                                          "end_frame": d.row.get("end_frame"),
                                          "track_id": d.row.get("track_id")}}, status=409)
        except ValueError as e:
            return JsonResponse({"ok": False, "error": str(e)}, status=400)
        return JsonResponse({"ok": True, "id": added.pk, "counts": interaction_review.counts(run)})


class JobPrimitiveCsvView(LoginRequiredMixin, View):
    """The computed events/interactions for one clip, as CSV.

    The page's own download used to hand back the worker's file while the table
    above it showed the computed rows — the same clip, two different answers,
    one click apart.
    """

    def get(self, request, pk, kind):
        if kind not in CLIP_CSV_KINDS:
            raise Http404("Unknown table.")
        job = get_object_or_404(Job.objects.for_viewer(request.user).filter(
            clip_access(request.user, photos=True)), pk=pk)
        return clip_csv_response(job, kind, request.GET.get("run"))


CLIP_CSV_KINDS = ("events", "interactions", "tracks", "tracking", "detections", "trips")


def clip_csv_response(job, kind, run_param, drop_locations=False):
    """One clip's table as CSV: the clip page's download, and a share link's
    (memory/89; ``drop_locations`` unless the owner shared them)."""
    import csv as _csv

    from apps.pipelines import executors as pipeline_executors
    from apps.pipelines import primitives

    from apps.pipelines import tracks as track_tables

    pipeline_executors.pin_run(job, run_param)
    from apps.pipelines import aggregate, interaction_review, period
    from apps.pipelines import review as event_review
    run = event_review.run_for_job(job)

    from apps.pipelines.retrack.run import effective_result
    result = effective_result(job)
    tracking = (_load_csv_from_storage(getattr(result, "tracking_csv_path", "") or "")
                if kind in ("tracks", "tracking") else {})
    tracks_rows, by_track, fps, start = job_tracks(job, tracking)
    if kind == "trips":
        if run is None or not period.has_trips(run.pipeline):
            raise Http404("This clip's pipeline has no Trips step.")
        # Only trips inside this clip; the batch's Trips CSV pairs across clips.
        rows = period.trip_rows([run], event_review.reviewed_runs([run]),
                                event_review.trip_calls([run]))
        fields = aggregate.PROVENANCE_FIELDS + period.TRIP_FIELDS
    elif kind == "tracks":
        rows, fields = tracks_rows, track_tables.TRACK_FIELDS
    elif kind == "tracking":
        rows = track_tables.tracking_export(_table_dicts(tracking), by_track, fps, start)
        fields = track_tables.TRACKING_FIELDS
    elif kind == "detections":
        detections = _load_csv_from_storage(getattr(result, "detections_csv_path", "") or "")
        rows = track_tables.detections_export(_table_dicts(detections), fps, start)
        fields = track_tables.DETECTION_FIELDS
    else:
        if kind not in pipeline_executors.measured_kinds(job):
            raise Http404(f"This clip's pipeline has no {kind} step.")
        rows = track_tables.primitive_with_identity(
            kind, pipeline_executors.primitives_for_job(job, kind), by_track, fps, start,
            reviews=(event_review.summaries_for_job(job) if kind == "events"
                     else interaction_review.summaries_for_job(job)),
            added=(event_review.added_for_job(job) if kind == "events"
                   else interaction_review.added_for_job(job)))
        if kind == "events":
            done = "true" if run and run.pk in event_review.reviewed_runs([run]) else "false"
            rows = [{**r, "clip_reviewed": done} for r in rows]
        fields = (list(primitives.EVENT_FIELDS) + track_tables.IDENTITY_FIELDS + ["clip_reviewed"]
                  if kind == "events" else
                  list(primitives.INTERACTION_FIELDS) + track_tables.IDENTITY_FIELDS
                  + ["with_species", "with_marker_id"])
    if drop_locations:
        from apps.pipelines.sharing import without_locations
        fields = without_locations(fields)
    table = _rows_as_table(rows, fields)

    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = (
        f'attachment; filename="{kind}_job_{job.pk}.csv"')
    writer = _csv.writer(response)
    writer.writerow(table["headers"])
    writer.writerows(table["rows"])
    return response


def job_tracks(job, tracking):
    """``(track rows, by_track, fps, clip start)`` for one job. ``tracking`` is
    the ``_load_csv_from_storage`` table of its tracking CSV."""
    from apps.pipelines import tracks as track_tables
    from apps.pipelines.ops import fps_with_source
    from apps.videos import timing

    from apps.pipelines.retrack.run import effective_result

    result = effective_result(job)
    if result is None:
        return [], {}, None, None
    from apps.pipelines.executors import _run_for_job
    by_track = track_tables.with_groups(track_tables.by_track_of(result), _run_for_job(job))
    fps = fps_with_source(result.summary_stats or {}, job.video)[0]
    start = timing.clip_start(job.video)
    return (track_tables.track_rows(_table_dicts(tracking), by_track, fps, start),
            by_track, fps, start)


def _table_dicts(table):
    """A ``_load_csv_from_storage`` table as row dicts."""
    headers = (table or {}).get("headers") or []
    return [dict(zip(headers, r)) for r in (table or {}).get("rows") or []]


# Rows rendered per table on a results page; downloads carry all of them.
RESULTS_PREVIEW_ROWS = 500


def _rows_as_table(rows, preferred_fields=()):
    """Computed rows in the shape the CSV tables already render.

    Columns follow the primitive's declared order, then anything an analyzer
    added (b_label, min_distance) — dropping those on screen would make the
    page show less than the download of the same thing.
    """
    if not rows:
        return {"headers": [], "rows": [], "total": 0}
    headers = [f for f in preferred_fields if any(f in r for r in rows)]
    headers += [k for r in rows for k in r if k not in headers]
    seen, ordered = set(), []
    for h in headers:
        if h not in seen:
            seen.add(h)
            ordered.append(h)
    return {
        "headers": ordered,
        "rows": [[("" if r.get(h) is None else r.get(h)) for h in ordered] for r in rows],
        "total": len(rows),
    }


def _load_csv_from_text(content: str) -> dict:
    """A CSV's text as the headers + rows table ``_load_csv_from_storage`` returns."""
    import csv
    import io

    reader = csv.reader(io.StringIO(content))
    headers = next(reader, [])
    rows = list(reader)
    return {"headers": headers, "rows": rows, "total": len(rows)}


def _load_csv_from_storage(blob_path: str, container: str = "processed") -> dict:
    """Download a CSV from S3 and return headers + rows for template rendering."""
    if not blob_path:
        return {"headers": [], "rows": []}
    try:
        import csv
        import io

        buf = io.BytesIO()
        get_s3_client().download_to_stream(container, blob_path, buf)
        content = buf.getvalue().decode("utf-8")

        reader = csv.reader(io.StringIO(content))
        headers = next(reader, [])
        rows = list(reader)

        return {"headers": headers, "rows": rows, "total": len(rows)}
    except Exception as e:
        logger.error("Failed to load CSV %s/%s: %s", container, blob_path, e)
        return {"headers": [], "rows": []}
