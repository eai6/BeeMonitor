import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.http import JsonResponse
from django.shortcuts import redirect
from django.urls import reverse_lazy
from django.utils import timezone
from django.views import View
from django.views.generic import CreateView, DetailView, FormView, ListView

from .forms import TrainingCreateForm, ModelUploadForm
from .models import CustomModel, TrainingJob

logger = logging.getLogger(__name__)

# Cap concurrent SageMaker training-job spawns (each holds a DB conn briefly).
_TRAIN_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="train-spawn")

# Map the user-facing GPU tier to a SageMaker *training* instance type.
_INSTANCE_BY_TIER = {
    "T4": "ml.g4dn.xlarge",
    "L4": "ml.g6.xlarge",
    "A10G": "ml.g5.xlarge",
    "L40S": "ml.g6e.xlarge",
    "A100": "ml.p4d.24xlarge",
}
_DEFAULT_INSTANCE = "ml.g5.xlarge"
_MAX_TRAIN_SECONDS = 4 * 60 * 60  # SageMaker StoppingCondition cap


def ultralytics_weights(base_model: str, task: str = "detect") -> str:
    """The Ultralytics weights name for a base model. YOLO11's files are
    yolo11n.pt, not yolov11n.pt — the stored value predates that, and sent as
    is the trainer could not find it. A Segment job uses the same model's
    ``-seg`` weights (memory/93)."""
    name = {"yolov11n": "yolo11n", "yolov11s": "yolo11s"}.get(base_model, base_model)
    return f"{name}-seg" if task == TrainingJob.Task.SEGMENT else name


def _boto3(service: str):
    import boto3
    from botocore.config import Config
    return boto3.client(
        service, region_name=getattr(settings, "AWS_REGION", "us-east-1"),
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}),
    )


# ── Helpers ──────────────────────────────────────────────────────────


# Which bucket a val-prediction key lives in is decided by its prefix, not by
# configuration. The training container used to drop these frames in the
# SageMaker output bucket, and that bucket carries a blanket 7-day expiration
# (infra/aws-sagemaker: `_make_bucket(..., expire_days=7)`, prefix "") because
# it was built for transient request/result JSON. The keys are recorded in
# TrainingJob.metrics forever, so every model older than a week rendered a
# gallery of tiles whose images all 404 — the browser showed the alt text, so
# each frame appeared as its filename twice. New jobs write them beside best.pt
# in the models bucket, which has no lifecycle rule and is versioned.
_VAL_PRED_PREFIXES = (("custom/", "AWS_S3_BUCKET_MODELS"),
                      ("training/", "SAGEMAKER_OUTPUT_BUCKET"))


def _val_prediction_images(keys, job_pk=None):
    """Presigned URLs for the val-set prediction frames that still exist.

    Returns ``(images, expired)``. ``expired`` is True when the job recorded
    previews but none of the objects are there any more: the page has to say
    so, because a grid of broken images reads as a bug in the model page
    rather than as a retention window that has passed.
    """
    by_bucket = {}
    for key in keys:
        bucket = next((getattr(settings, attr, "")
                       for prefix, attr in _VAL_PRED_PREFIXES
                       if key.startswith(prefix)), "")
        if bucket:
            by_bucket.setdefault(bucket, []).append(key)

    images = []
    try:
        s3 = _boto3("s3")
        for bucket, bucket_keys in by_bucket.items():
            # One LIST per directory rather than a HEAD per frame: a job
            # uploads up to 60 of these and they share a single prefix.
            present = set()
            for folder in {k.rsplit("/", 1)[0] + "/" for k in bucket_keys}:
                token = None
                while True:
                    page = s3.list_objects_v2(
                        **{"Bucket": bucket, "Prefix": folder,
                           **({"ContinuationToken": token} if token else {})})
                    present.update(o["Key"] for o in page.get("Contents", ()))
                    token = page.get("NextContinuationToken")
                    if not token:
                        break
            for key in bucket_keys:
                if key not in present:
                    continue
                images.append({
                    "name": key.rsplit("/", 1)[-1],
                    "url": s3.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": bucket, "Key": key},
                        ExpiresIn=3600),
                })
    except Exception as e:
        logger.warning("[train:%s] listing val predictions failed: %s", job_pk, e)
        # Unknown, not gone — claiming expiry on an S3 hiccup would be a lie.
        return [], False

    return images, not images


def _build_training_payload(job: TrainingJob) -> tuple[list, list[dict]]:
    """Gather annotations from the project and build the training payload.

    Returns (effective_classes, video_annotations). effective_classes is the
    project's classes, or the job's class subset (with labels remapped) when set.
    """
    from apps.annotations.models import Annotation

    project = job.project
    logger.info(
        "[train:%s] Building payload — project=%s (pk=%s), user=%s",
        job.pk, project.name, project.pk, job.user_id,
    )

    annotations = (
        Annotation.objects.filter(project=project)
        # Frames that were sampled but never annotated are navigation
        # placeholders, not data — training on them would inject blank negatives
        # nobody vetted. Frames a human deliberately marked empty have
        # sampled_only=False and DO stay in as real negative examples.
        .exclude(sampled_only=True)
        .select_related("video")
        .order_by("video__title", "frame_number")
    )
    if job.frame_filter == TrainingJob.FrameFilter.REVIEWED:
        annotations = annotations.filter(reviewed=True)
    elif job.frame_filter == TrainingJob.FrameFilter.HUMAN:
        annotations = annotations.filter(review_source=Annotation.ReviewSource.HUMAN)

    # The project's left-out days are a test set: none of their frames is
    # ever trained on, even ones someone annotated (memory/57).
    from apps.annotations import leftout
    left_out_rules = leftout.project_rules(project)
    left_out_ids = leftout.left_out_ids(project)
    left_out_frames = 0
    if left_out_ids:
        left_out_frames = annotations.filter(video_id__in=left_out_ids).count()
        annotations = annotations.exclude(video_id__in=left_out_ids)
        logger.info("[train:%s] Left out %d frame(s) from %d clip(s) on left-out days",
                    job.pk, left_out_frames, len(left_out_ids))

    ann_count = annotations.count()
    logger.info("[train:%s] Found %d annotations in project '%s' (filter=%s)",
                job.pk, ann_count, project.name, job.frame_filter)

    if ann_count == 0:
        logger.error("[train:%s] No annotations found — aborting", job.pk)
        raise ValueError(
            f"No annotations match the '{job.get_frame_filter_display()}' filter in this project")

    # Build dataset YAML. A class subset trains a model on only those classes:
    # drop out-of-subset boxes and renumber the kept classes to a compact 0..k.
    all_classes = project.classes or ["bee", "wasp", "nest"]
    subset = [c for c in all_classes if c in (job.class_subset or [])]
    if subset:
        classes = subset
        name_to_new_id = {c: i for i, c in enumerate(subset)}
        logger.info("[train:%s] Class subset (%d of %d): %s",
                    job.pk, len(subset), len(all_classes), subset)
    else:
        classes = all_classes
        name_to_new_id = None
    logger.info("[train:%s] Classes (%d): %s", job.pk, len(classes), classes)
    class_lines = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    dataset_yaml = (
        f"path: .\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"nc: {len(classes)}\n"
        f"names:\n{class_lines}\n"
    )
    logger.debug("[train:%s] Dataset YAML:\n%s", job.pk, dataset_yaml)

    # "Only frames containing a selected class" — keep only frames that have at
    # least one box of the target classes (the subset, or any box if no subset).
    # Lets you train, e.g., a nest-hole model on just the frames with nest holes.
    frame_class_filter = set(subset) if subset else None
    skipped_frames = 0
    from .labels import label_lines
    outline_count = rect_count = 0

    # Group annotations by video
    video_groups: dict[int, dict] = {}
    training_clips: list[str] = []
    total_frames = 0
    for ann in annotations:
        if job.frames_with_class:
            box_classes = {b.get("class") for b in (ann.boxes or [])}
            has_target = (box_classes & frame_class_filter) if frame_class_filter is not None else bool(box_classes)
            if not has_target:
                skipped_frames += 1
                continue
        vid_pk = ann.video_id
        if vid_pk not in video_groups:
            video_groups[vid_pk] = {
                "video_blob_path": ann.video.storage_key,
                "video_title": ann.video.title,
                "frames": [],
            }
            training_clips.append(ann.video.title)
            logger.info(
                "[train:%s] Video pk=%s title='%s' blob_path='%s'",
                job.pk, vid_pk, ann.video.title, ann.video.storage_key,
            )
        base_name = f"{ann.video.title}_f{ann.frame_number:06d}"
        # A class subset drops other classes' labels and renumbers the kept
        # ones 0..k; Segment writes outlines (labels.py, memory/93).
        yolo_label = label_lines(ann, name_to_new_id, job.task)
        for box in ann.boxes or []:
            if name_to_new_id is None or box.get("class") in name_to_new_id:
                if isinstance(box.get("points"), list) and len(box["points"]) >= 3:
                    outline_count += 1
                else:
                    rect_count += 1
        box_count = len(ann.boxes) if ann.boxes else 0
        frame = {"frame_number": ann.frame_number, "filename": f"{base_name}.jpg", "label": yolo_label}
        if ann.frame_image_path:
            # The JPEG saved when the frame was sampled: the trainer downloads
            # this instead of the whole video.
            frame["image_key"] = ann.frame_image_path
        video_groups[vid_pk]["frames"].append(frame)
        total_frames += 1
        logger.debug(
            "[train:%s] Annotation: video=%s frame=%d boxes=%d label_lines=%d",
            job.pk, vid_pk, ann.frame_number, box_count, len(yolo_label.strip().split("\n")) if yolo_label.strip() else 0,
        )

    if job.frames_with_class:
        logger.info("[train:%s] frames_with_class: kept %d, skipped %d (no target-class box)",
                    job.pk, total_frames, skipped_frames)
        if total_frames == 0:
            names = ", ".join(subset) if subset else "any class"
            raise ValueError(
                f"No frames contain the selected class(es) ({names}). Uncheck "
                "'only frames containing a selected class' or pick different classes.")

    video_annotations = list(video_groups.values())
    logger.info(
        "[train:%s] Payload ready — %d videos, %d total frames, 80/20 split => ~%d train / ~%d val",
        job.pk, len(video_annotations), total_frames,
        int(total_frames * 0.8), total_frames - int(total_frames * 0.8),
    )

    # Record how the dataset was assembled so the job page can show it right away
    # (before training finishes) — makes the class/frame filtering auditable.
    job.metrics = {
        **(job.metrics or {}),
        "dataset": {
            "frames": total_frames,
            "videos": len(video_annotations),
            "task": job.task,
            # Segment: polygons train as outlines, boxes as rectangles.
            "outline_labels": outline_count,
            "box_labels": rect_count,
            "classes": classes,
            "frame_filter": job.get_frame_filter_display(),
            "frames_with_class": bool(job.frames_with_class),
            "skipped_no_class": skipped_frames if job.frames_with_class else 0,
            # For a methods section: the held-out days, and every clip that
            # gave training frames, so the two can be shown to be disjoint.
            "left_out_days": leftout.describe(left_out_rules),
            "left_out_clips": len(left_out_ids),
            "left_out_frames": left_out_frames,
            "training_clips": training_clips,
        },
    }
    job.save(update_fields=["metrics"])

    # Return the EFFECTIVE classes (subset-aware) so the manifest matches the
    # remapped labels; dataset_yaml is built by the container from these.
    return classes, video_annotations


def _record_splits(job: TrainingJob, video_annotations: list[dict]) -> None:
    """Deal the clips into train / val / test (apps/training/splits.py) and
    keep which clip went where on the job, for its page and for a methods
    section (and so the split can be published with the model)."""
    from .splits import SPLITS, assign_splits

    counts = assign_splits(video_annotations, job.val_percent, job.test_percent, seed=job.pk)
    dataset = dict((job.metrics or {}).get("dataset") or {})
    dataset["split_by"] = "clip"
    dataset["split_frames"] = counts["frames"]
    dataset["split_clips"] = counts["clips"]
    dataset["splits"] = {s: [va.get("video_title", "") for va in video_annotations
                             if va.get("split") == s] for s in SPLITS}
    job.metrics = {**(job.metrics or {}), "dataset": dataset}
    job.save(update_fields=["metrics"])
    logger.info("[train:%s] split by clip: frames %s, clips %s",
                job.pk, counts["frames"], counts["clips"])


def _spawn_training_job(job_pk: int) -> None:
    """Create a SageMaker training job for this TrainingJob (background thread).

    Writes the manifest to the SageMaker input bucket and calls
    create_training_job; the training container (Dockerfile.training) reads the
    manifest, trains, and writes best.pt + result.json. The SageMaker
    TrainingJobName is stored in ``modal_call_id`` (legacy field name) for polling.
    """
    from django.db import connection

    try:
        job = TrainingJob.objects.select_related("project").get(pk=job_pk)
    except TrainingJob.DoesNotExist:
        logger.error("[train:%s] Job not found in DB — aborting", job_pk)
        return

    if not settings.SAGEMAKER_TRAINING_ROLE_ARN or not settings.SAGEMAKER_TRAINING_IMAGE:
        TrainingJob.objects.filter(pk=job_pk).update(
            status=TrainingJob.Status.FAILED,
            error_message="SageMaker training is not configured (role/image env unset).",
        )
        connection.close()
        return

    try:
        classes, video_annotations = _build_training_payload(job)
        _record_splits(job, video_annotations)
        model_key = f"custom/{job.user_id}/{job.pk}/best.pt"
        result_key = f"training/{job.pk}/result.json"
        manifest = {
            "job_id": str(job.pk),
            "user_id": str(job.user_id),
            "base_model": ultralytics_weights(job.base_model, job.task),
            "task": job.task,
            "init_weights_key": job.init_weights_key,  # fine-tune source (models bucket), "" = scratch
            "epochs": job.epochs,
            "imgsz": job.image_size,
            "batch_size": job.batch_size,
            "val_percent": job.val_percent,
            "test_percent": job.test_percent,
            "hyperparams": job.hyperparams or {},
            "classes": classes,
            "video_annotations": video_annotations,
            "model_key": model_key,
            "result_key": result_key,
        }

        input_bucket = settings.SAGEMAKER_INPUT_BUCKET
        manifest_prefix = f"training/{job.pk}/"
        _boto3("s3").put_object(
            Bucket=input_bucket, Key=f"{manifest_prefix}manifest.json",
            Body=json.dumps(manifest).encode("utf-8"), ContentType="application/json",
        )

        job_name = f"bm-train-{job.pk}-{uuid.uuid4().hex[:8]}"  # <=63 chars, [A-Za-z0-9-]
        instance = _INSTANCE_BY_TIER.get(job.gpu_tier, _DEFAULT_INSTANCE)
        _boto3("sagemaker").create_training_job(
            TrainingJobName=job_name,
            RoleArn=settings.SAGEMAKER_TRAINING_ROLE_ARN,
            AlgorithmSpecification={
                "TrainingImage": settings.SAGEMAKER_TRAINING_IMAGE,
                "TrainingInputMode": "File",
            },
            InputDataConfig=[{
                "ChannelName": "manifest",
                "DataSource": {"S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": f"s3://{input_bucket}/{manifest_prefix}",
                    "S3DataDistributionType": "FullyReplicated",
                }},
            }],
            OutputDataConfig={"S3OutputPath": f"s3://{settings.SAGEMAKER_OUTPUT_BUCKET}/training-artifacts/"},
            ResourceConfig={"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 100},
            StoppingCondition={"MaxRuntimeInSeconds": _MAX_TRAIN_SECONDS},
            Environment={
                "AWS_S3_BUCKET_RAW_VIDEOS": settings.AWS_S3_BUCKET_RAW_VIDEOS,
                "AWS_S3_BUCKET_PROCESSED": settings.AWS_S3_BUCKET_PROCESSED,
                "AWS_S3_BUCKET_MODELS": settings.AWS_S3_BUCKET_MODELS,
                "SAGEMAKER_OUTPUT_BUCKET": settings.SAGEMAKER_OUTPUT_BUCKET,
                "AWS_REGION": settings.AWS_REGION,
            },
        )

        TrainingJob.objects.filter(pk=job_pk).update(
            status=TrainingJob.Status.PREPARING,
            modal_call_id=job_name,
            started_at=timezone.now(),
        )
        logger.info("[train:%s] SageMaker training job created: %s (%s)", job_pk, job_name, instance)

    except Exception as e:
        logger.exception("[train:%s] SPAWN FAILED — %s: %s", job_pk, type(e).__name__, e)
        TrainingJob.objects.filter(pk=job_pk).update(
            status=TrainingJob.Status.FAILED,
            error_message=str(e)[:1000],
        )
    finally:
        connection.close()


# ── Views ────────────────────────────────────────────────────────────


class TrainingListView(LoginRequiredMixin, ListView):
    model = TrainingJob
    template_name = "training/list.html"
    context_object_name = "jobs"
    paginate_by = 20

    def get_queryset(self):
        return TrainingJob.objects.filter(user=self.request.user).select_related("project")


class TrainingCreateView(LoginRequiredMixin, CreateView):
    model = TrainingJob
    form_class = TrainingCreateForm
    template_name = "training/new.html"

    def get_form_kwargs(self):
        kwargs = super().get_form_kwargs()
        kwargs["user"] = self.request.user
        return kwargs

    def get_context_data(self, **kwargs):
        import json as _json
        from apps.annotations.models import AnnotationProject
        ctx = super().get_context_data(**kwargs)
        # {project_pk: [class names]} so the Classes checkboxes can react to the
        # chosen project without a round-trip.
        ctx["project_classes_json"] = _json.dumps({
            str(p.pk): (p.classes or [])
            for p in AnnotationProject.accessible(self.request.user)
        })
        # Fine-tune sources' tasks, so picking Segment greys out Detect models.
        ctx["source_tasks_json"] = _json.dumps(getattr(ctx["form"], "source_tasks", {}))
        return ctx

    def form_valid(self, form):
        form.instance.user = self.request.user
        logger.info(
            "[train:NEW] form_valid called — user=%s project=%s name='%s' base_model=%s epochs=%d imgsz=%d batch=%d gpu=%s",
            self.request.user.pk,
            form.cleaned_data.get("project"),
            form.cleaned_data.get("name"),
            form.cleaned_data.get("base_model"),
            form.cleaned_data.get("epochs", 50),
            form.cleaned_data.get("image_size", 640),
            form.cleaned_data.get("batch_size", 16),
            form.instance.gpu_tier,
        )

        from apps.accounts import quota
        try:
            quota.check(self.request.user, [quota.training_work(
                quota._project_images(form.cleaned_data.get("project")),
                form.cleaned_data.get("epochs") or 50,
                _INSTANCE_BY_TIER.get(form.instance.gpu_tier, _DEFAULT_INSTANCE))])
        except quota.QuotaExceeded as e:
            form.add_error(None, e.message)
            return self.form_invalid(form)

        response = super().form_valid(form)
        logger.info("[train:%s] TrainingJob saved (status=%s) — dispatching to SageMaker",
                    self.object.pk, self.object.status)

        # Create the SageMaker training job off-request (bounded pool).
        _TRAIN_POOL.submit(_spawn_training_job, self.object.pk)

        messages.info(
            self.request,
            f"Training job '{self.object.name}' submitted to GPU. The 'Frames used' "
            "line below shows how many frames the class/frame filters selected. "
            "This page auto-refreshes.",
        )
        return response

    def get_success_url(self):
        return reverse_lazy("training:detail", kwargs={"pk": self.object.pk})


_W, _H, _PAD = 560, 180, 28  # epoch-chart SVG geometry


def best_epoch_index(em):
    """Index of the epoch whose weights became best.pt. Ultralytics keeps the
    epoch with the highest fitness = 0.1 * mAP50 + 0.9 * mAP50-95, not the
    highest mAP50. None when the series has no mAP values."""
    best, best_fit = None, -1.0
    for i, row in enumerate(em):
        m50, m95 = row.get("mAP50"), row.get("mAP50_95")
        if m50 is None and m95 is None:
            continue
        fit = 0.1 * (m50 or 0) + 0.9 * (m95 or 0)
        if fit > best_fit:
            best, best_fit = i, fit
    return best


def _x(i, n):
    plot_w = _W - 2 * _PAD
    return _PAD + (plot_w * i / (n - 1) if n > 1 else plot_w / 2)


def _line_series(em, keys_colors, y_max, at=None):
    """Build inline-SVG polyline points for each metric series over epochs.
    keys_colors: list of (key, label, color). Returns series with a `points`
    string sized to the (_W, _H) viewbox and `value`: the value at epoch
    index ``at`` (the best epoch), or the last value when ``at`` is None."""
    n = len(em)
    plot_h = _H - 2 * _PAD
    series = []
    for key, label, color in keys_colors:
        pts = []
        last = None
        for i, row in enumerate(em):
            v = row.get(key)
            if v is None:
                continue
            y = _PAD + plot_h * (1 - (v / y_max if y_max else 0))
            pts.append(f"{_x(i, n):.1f},{y:.1f}")
            last = v
        if pts:
            value = em[at].get(key) if at is not None else last
            series.append({"label": label, "color": color,
                           "points": " ".join(pts), "value": value,
                           "single": len(pts) == 1})
    return series


def _build_epoch_charts(em):
    """Two charts (detection metrics 0–1, and losses) from epoch_metrics.
    Legend values are at the best epoch (the kept weights), so they line up
    with the metric cards; the losses show the final epoch."""
    loss_vals = [row[k] for row in em for k in ("box_loss", "cls_loss")
                 if row.get(k) is not None]
    loss_max = max(loss_vals) * 1.1 if loss_vals else 1.0
    best = best_epoch_index(em)
    return {
        "w": _W, "h": _H, "pad": _PAD,
        "epochs": [row["epoch"] for row in em],
        "best_epoch": em[best]["epoch"] if best is not None else None,
        "best_x": round(_x(best, len(em)), 1) if best is not None else None,
        "last_epoch": em[-1]["epoch"],
        "detection": _line_series(em, [
            ("mAP50", "mAP50", "#d97706"),
            ("mAP50_95", "mAP50-95", "#0891b2"),
            ("precision", "Precision", "#2563eb"),
            ("recall", "Recall", "#16a34a"),
            ("f1", "F1", "#9333ea"),
            # Segment jobs only (memory/93): the outlines' mAP50.
            ("mask_mAP50", "Mask mAP50", "#db2777"),
        ], 1.0, at=best),
        "detection_ymax": 1.0,
        "loss": _line_series(em, [
            ("box_loss", "Box loss", "#dc2626"),
            ("cls_loss", "Cls loss", "#64748b"),
        ], loss_max),
        "loss_ymax": round(loss_max, 3),
    }


class TrainingDetailView(LoginRequiredMixin, DetailView):
    model = TrainingJob
    template_name = "training/detail.html"
    context_object_name = "job"

    def get_queryset(self):
        return TrainingJob.objects.filter(user=self.request.user).select_related("project")

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        try:
            ctx["custom_model"] = self.object.custom_model
        except CustomModel.DoesNotExist:
            ctx["custom_model"] = None

        # Rendered best.pt predictions on the held-out val split (uploaded by
        # the training container); presign the ones that still exist.
        pred_keys = (self.object.metrics or {}).get("val_predictions") or []
        if pred_keys:
            ctx["val_predictions"], ctx["val_predictions_expired"] = (
                _val_prediction_images(pred_keys, self.object.pk))

        # Per-epoch metric curves (present on jobs trained after the container
        # update that emits epoch_metrics).
        em = (self.object.metrics or {}).get("epoch_metrics") or []
        if em:
            ctx["epoch_charts"] = _build_epoch_charts(em)
        # The epoch best.pt came from (older jobs stored the mAP50 peak).
        ctx["best_epoch"] = (ctx["epoch_charts"]["best_epoch"] if em
                             else (self.object.metrics or {}).get("best_epoch"))
        return ctx


_ACTIVE_TRAINING_STATUSES = [
    TrainingJob.Status.QUEUED,
    TrainingJob.Status.PREPARING,
    TrainingJob.Status.TRAINING,
]


def poll_training_jobs(user=None) -> dict:
    """Poll SageMaker for active training jobs and finalize completed ones.

    Reusable by the page-load view and the background reconciler (so training
    completes without an open browser). ``user=None`` polls all users.
    Idempotent; never raises.
    """
    qs = TrainingJob.objects.filter(status__in=_ACTIVE_TRAINING_STATUSES).exclude(modal_call_id="")
    if user is not None:
        qs = qs.filter(user=user)
    active_jobs = list(qs.order_by("-created_at")[:20])
    if not active_jobs:
        return {"checked": 0, "completed": 0}

    sm = _boto3("sagemaker")
    s3 = _boto3("s3")
    completed = 0

    for job in active_jobs:
        try:
            d = sm.describe_training_job(TrainingJobName=job.modal_call_id)
        except Exception as e:
            logger.warning("[poll] job=%s describe failed: %s", job.pk, e)
            continue

        st = d.get("TrainingJobStatus", "")
        if st == "InProgress":
            secondary = d.get("SecondaryStatus", "")
            new_status = (
                TrainingJob.Status.TRAINING
                if secondary in ("Training", "Uploading")
                else TrainingJob.Status.PREPARING
            )
            if job.status != new_status:
                TrainingJob.objects.filter(pk=job.pk).update(status=new_status)
            continue

        if st not in ("Completed", "Failed", "Stopped", "Stopping"):
            continue

        # Read the result.json the container wrote to the output bucket. The
        # trainer writes a completed one as soon as best.pt is saved, so a job
        # SageMaker reports as failed after that (a crash in the extras, like
        # job 11's out-of-memory previews) still yields its model.
        result = {}
        try:
            body = s3.get_object(
                Bucket=settings.SAGEMAKER_OUTPUT_BUCKET,
                Key=f"training/{job.pk}/result.json",
            )["Body"].read()
            result = json.loads(body)
        except Exception as e:
            logger.warning("[poll] job=%s no result.json yet: %s", job.pk, e)

        saved = result.get("status") == "completed" and bool(result.get("storage_key"))
        if st != "Completed" and not saved:
            TrainingJob.objects.filter(pk=job.pk).update(
                status=TrainingJob.Status.FAILED,
                error_message=d.get("FailureReason", f"training {st.lower()}")[:1000],
                completed_at=timezone.now(),
            )
            completed += 1
            continue

        if result.get("status") == "failed":
            TrainingJob.objects.filter(pk=job.pk).update(
                status=TrainingJob.Status.FAILED,
                error_message=str(result.get("error", "training failed"))[:1000],
                completed_at=timezone.now(),
            )
            completed += 1
            continue

        # Merge onto the existing metrics so the pre-training "dataset" summary
        # (frame/class filtering) is preserved alongside the trained metrics.
        metrics = {**(job.metrics or {}), **(result.get("metrics", {}) or {})}
        for extra in ("train_count", "val_count", "test_count", "test_metrics",
                      "val_predictions", "epoch_metrics", "best_epoch"):
            if result.get(extra) is not None:
                metrics[extra] = result[extra]
        storage_key = result.get("storage_key", "")
        exec_secs = float(result.get("execution_seconds") or d.get("TrainingTimeInSeconds") or 0)

        TrainingJob.objects.filter(pk=job.pk).update(
            status=TrainingJob.Status.COMPLETED,
            completed_at=timezone.now(),
            execution_seconds=exec_secs,
            metrics=metrics,
            # Saved, then a later step failed: say so on the job page.
            error_message=("" if st == "Completed" else
                           f"The model was saved; a step after it failed: "
                           f"{d.get('FailureReason', st)}"[:1000]),
        )

        if storage_key:
            CustomModel.objects.get_or_create(
                training_job=job,
                defaults={
                    "user": job.user,
                    "name": f"{job.name} (trained)",
                    "model_type": CustomModel.ModelType.CUSTOM,
                    "task": job.task,
                    # Fine-tunes inherit the source's architecture, not the
                    # placeholder arch stored on the job — label the lineage.
                    "base_model": (f"fine-tuned: {job.init_from_label}"[:50]
                                   if job.init_weights_key else job.base_model),
                    "storage_key": storage_key,
                    # Subset jobs produce a model with only the subset's classes.
                    "classes": [c for c in (job.project.classes or []) if c in job.class_subset]
                               or (job.project.classes or []),
                    "metrics": metrics,
                    "status": CustomModel.Status.READY,
                    "is_active": True,
                    # Frozen provenance. A model is an artefact of the data it
                    # saw: if the project doubles afterwards the model did not
                    # change, so this is a snapshot and never a live lookup.
                    "trained_on": _training_snapshot(job),
                },
            )
            logger.info("[poll] job=%s COMPLETED -> CustomModel (%s)", job.pk, storage_key)
        else:
            logger.warning("[poll] job=%s completed but no storage_key in result", job.pk)

        try:
            from apps.accounts import quota
            quota.charge(job.user, "training", exec_secs,
                         _INSTANCE_BY_TIER.get(job.gpu_tier, _DEFAULT_INSTANCE),
                         "training_job", job.pk,
                         units=quota.training_work(quota._project_images(job.project), job.epochs).units,
                         project=job.project_id)
        except Exception as e:
            logger.error("[poll] job=%s credit charge failed: %s", job.pk, e)

        completed += 1

    return {"checked": len(active_jobs), "completed": completed}


class PollTrainingJobsView(LoginRequiredMixin, View):
    """JSON endpoint hit by the training pages to advance active jobs."""

    def get(self, request):
        return JsonResponse(poll_training_jobs(request.user))


class CustomModelListView(LoginRequiredMixin, ListView):
    model = CustomModel
    template_name = "training/models.html"
    context_object_name = "models_list"
    paginate_by = 20

    def get_queryset(self):
        return CustomModel.objects.filter(user=self.request.user).select_related("training_job")


class PublishModelView(LoginRequiredMixin, View):
    """Publish or withdraw a trained model. Owner only."""

    def post(self, request, pk):
        from django.contrib import messages
        from django.shortcuts import get_object_or_404, redirect
        from django.utils import timezone as _tz

        model = get_object_or_404(CustomModel, pk=pk, user=request.user)
        if request.POST.get("visibility") == "public":
            model.visibility = CustomModel.Visibility.PUBLIC
            model.published_at = model.published_at or _tz.now()
            messages.success(
                request,
                f"“{model.name}” is public — anyone can select it in a pipeline. "
                "Its card shows the data it was trained on, as it stood then.")
        else:
            model.visibility = CustomModel.Visibility.PRIVATE
            messages.info(request, f"“{model.name}” is no longer listed. "
                                   "Pipelines already using it keep working.")
        model.save(update_fields=["visibility", "published_at"])
        return redirect("training:model_detail", pk=pk)


class CustomModelDetailView(LoginRequiredMixin, DetailView):
    model = CustomModel
    template_name = "training/model_detail.html"
    context_object_name = "model"

    def get_queryset(self):
        return CustomModel.objects.filter(user=self.request.user).select_related("training_job")


class UploadModelView(LoginRequiredMixin, FormView):
    """Upload a custom .pt model file."""
    template_name = "training/upload_model.html"
    form_class = ModelUploadForm

    def form_valid(self, form):
        model_file = self.request.FILES["model_file"]
        name = form.cleaned_data["name"]
        model_type = form.cleaned_data["model_type"]
        classes_text = form.cleaned_data.get("classes", "")
        classes = [c.strip() for c in classes_text.split(",") if c.strip()] if classes_text else []

        logger.info(
            "[upload] user=%s uploading model '%s' type=%s file=%s size=%d",
            self.request.user.pk, name, model_type, model_file.name, model_file.size,
        )

        # Upload to S3 models bucket
        upload_id = uuid.uuid4().hex[:12]
        blob_path = f"custom/{self.request.user.pk}/{upload_id}/{model_file.name}"

        try:
            from config.storage import get_s3_client
            get_s3_client().upload_stream(
                "models", blob_path, model_file,
                content_type="application/octet-stream",
            )
            logger.info("[upload] Uploaded to S3 models: %s", blob_path)
        except Exception as e:
            logger.exception("[upload] Upload failed: %s", e)
            messages.error(self.request, f"Upload failed: {e}")
            return self.form_invalid(form)

        CustomModel.objects.create(
            user=self.request.user,
            name=name,
            model_type=model_type,
            base_model="uploaded",
            storage_key=blob_path,
            classes=classes,
            metrics={"source": "uploaded", "file_size": model_file.size},
            is_active=True,
        )

        logger.info("[upload] CustomModel created for user=%s name='%s'", self.request.user.pk, name)
        messages.success(self.request, f"Model '{name}' uploaded successfully.")
        return redirect("training:models")


def _training_snapshot(job):
    """What the project contained when this job trained on it.

    Kept as a snapshot because a model's card must describe the data the model
    actually saw. Reading the project live would silently restate the model's
    coverage every time someone added a clip to the source.
    """
    from django.db.models import Count, Q
    from django.utils import timezone as _tz

    from apps.annotations.models import Annotation

    project = job.project
    if project is None:
        return {}
    rows = (Annotation.objects.filter(project=project).exclude(sampled_only=True)
            .order_by().aggregate(frames=Count("id", filter=~Q(boxes=[]))))
    videos = project.videos.all()
    hours = sorted({v.hour for v in videos if v.hour is not None})
    return {
        "project": project.name,
        "project_id": project.pk,
        "date": _tz.now().date().isoformat(),
        "frames": rows["frames"] or 0,
        "clips": videos.count(),
        "devices": videos.exclude(device=None).values("device_id").distinct().count(),
        "hours": hours,
        "classes": list(job.class_subset or project.classes or []),
        # How it was trained, so a shared model can be reproduced.
        "settings": {"task": job.task, "base_model": job.base_model, "epochs": job.epochs,
                     "image_size": job.image_size, "batch_size": job.batch_size,
                     "val_percent": job.val_percent, "test_percent": job.test_percent,
                     **(job.hyperparams or {})},
    }


# --- Domain-drift detection (memory/25, P2c) --------------------------------

# Domain-drift detection (DINOv3 embeddings on the SAM 3 endpoint) was removed
# 2026-07-14 to cut g5 GPU spend — the auto-adaptation loop it fed was already
# UI-hidden in favour of manual fine-tuning. The DriftReference/DriftCheck
# models are left in place (dormant) so no destructive migration is needed.


# --- Closed auto-fine-tuning loop (memory/25, P3) ---------------------------

class AdaptationDashboardView(LoginRequiredMixin, View):
    """List adaptation runs, advance in-flight ones, and approve promotions."""

    def get(self, request):
        from django.shortcuts import render

        from . import orchestrator
        from .models import AdaptationRun

        orchestrator.advance_user_runs(request.user)
        runs = AdaptationRun.objects.filter(user=request.user).select_related(
            "project", "training_job", "candidate_model")[:30]
        return render(request, "training/adaptation.html", {"runs": runs})


class StartAdaptationView(LoginRequiredMixin, View):
    def post(self, request):
        from . import orchestrator

        ids = request.POST.getlist("video_ids") or (
            [request.POST["video_id"]] if request.POST.get("video_id") else [])
        scope = request.POST.get("scope") or "default"
        if not ids:
            messages.warning(request, "Select at least one video to adapt to.")
            return redirect(request.META.get("HTTP_REFERER", "training:adaptation"))
        from apps.accounts import quota
        try:
            run = orchestrator.start_run(request.user, ids, scope=scope)
        except quota.QuotaExceeded as e:
            messages.error(request, e.message)
            return redirect("training:adaptation")
        if run:
            messages.info(request, "Adaptation started: SAM 3 is relabeling, then it will fine-tune. Refresh to follow progress.")
        else:
            messages.warning(request, "No usable videos (missing storage) for adaptation.")
        return redirect("training:adaptation")


class PromoteAdaptationView(LoginRequiredMixin, View):
    def post(self, request):
        from django.shortcuts import get_object_or_404

        from . import orchestrator
        from .models import AdaptationRun

        run = get_object_or_404(AdaptationRun, pk=request.POST.get("run_id"), user=request.user)
        orchestrator.promote_run(run)
        if run.status == AdaptationRun.Status.PROMOTED:
            messages.success(request, f"Promoted — '{run.candidate_model.name}' is now the active model.")
        else:
            messages.warning(request, "Run is not awaiting approval; nothing promoted.")
        return redirect("training:adaptation")
