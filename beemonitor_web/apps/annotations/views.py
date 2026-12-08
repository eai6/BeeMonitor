import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

from django.contrib.auth.mixins import LoginRequiredMixin
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404
from django.db import models
from django.urls import reverse, reverse_lazy
from django.views import View
from django.views.generic import CreateView, DetailView, ListView, TemplateView, UpdateView

import logging

from .forms import ProjectCreateForm
from .models import Annotation, AnnotationProject

logger = logging.getLogger(__name__)


def _preannotate_opts(request):
    """(sample_interval, max_frames, confidence) from POST, clamped, with
    settings-based defaults. Lets power users tune sampling per request."""
    from django.conf import settings

    def _clamp(name, default, lo, hi, cast=int):
        try:
            v = cast(request.POST.get(name) or default)
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))

    return (
        _clamp("sample_interval", settings.PREANNOTATE_SAMPLE_INTERVAL, 1, 120),
        _clamp("max_frames", settings.PREANNOTATE_MAX_FRAMES, 10, 2000),
        _clamp("confidence", settings.PREANNOTATE_CONFIDENCE, 0.01, 0.9, cast=float),
    )


def _labeler_opts(request, project):
    """``labelers.from_post`` for an unprefixed form (``labeler``, ``map:…``):
    SAM 3 unless a YOLO model is picked. Both run on the SAM 3 endpoint, so a
    YOLO pick costs no second endpoint (memory/57). Raises LabelerError."""
    from . import labelers
    return labelers.from_post(request.POST, request.user, project, prefix="")


def _sam3_opts(request):
    """(nms_iou, max_detections) from POST, clamped. SAM 3-specific quality knobs:
    nms_iou dedupes overlapping boxes across the per-class prompt passes (0 = off);
    max_detections caps boxes per class per frame."""
    def _num(name, default, lo, hi, cast):
        try:
            v = cast(request.POST.get(name) or default)
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))

    return (
        _num("nms_iou", 0.5, 0.0, 1.0, float),
        _num("max_detections", 100, 1, 500, int),
    )


class ProjectListView(LoginRequiredMixin, ListView):
    model = AnnotationProject
    template_name = "annotations/list.html"
    context_object_name = "projects"
    paginate_by = 20

    def get_queryset(self):
        # Shared projects belong in the list, or an invitation goes nowhere.
        return AnnotationProject.accessible(self.request.user).select_related("user")

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        # A shared project has to say whose it is and what you may do in it —
        # otherwise the list mixes yours with other people's and reads as if
        # you own all of them.
        me = self.request.user
        roles = {s.project_id: s.role for s in
                 me.shared_projects.all()} if me.is_authenticated else {}
        for project in ctx["projects"]:
            project.my_role = "owner" if project.user_id == me.id else roles.get(project.pk)
            project.shared_by = None if project.my_role == "owner" else project.user
        return ctx


class ProjectCreateView(LoginRequiredMixin, CreateView):
    model = AnnotationProject
    form_class = ProjectCreateForm
    template_name = "annotations/create.html"

    def form_valid(self, form):
        form.instance.user = self.request.user
        return super().form_valid(form)

    def get_success_url(self):
        return reverse_lazy("annotations:detail", kwargs={"pk": self.object.pk})


class ProjectUpdateView(LoginRequiredMixin, UpdateView):
    """Edit a project's name, description, and classes. Classes are edited as
    structured rows (add / rename / remove); a rename propagates to every existing
    box (class_id preserved), a remove drops that class's boxes."""
    model = AnnotationProject
    form_class = ProjectCreateForm
    template_name = "annotations/settings.html"

    def get_queryset(self):
        # Editing the name, description and class list restructures the
        # project — a labeller changing classes mid-run invalidates finished work.
        return AnnotationProject.manageable(self.request.user)

    def get_initial(self):
        initial = super().get_initial()
        initial["classes_text"] = ", ".join(self.object.classes or [])
        return initial

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        # Per-class box counts so the UI can warn before removing a used class.
        counts = {}
        for boxes in self.object.annotations.values_list("boxes", flat=True):
            for b in (boxes or []):
                nm = b.get("class", "unknown")
                counts[nm] = counts.get(nm, 0) + 1
        ctx["class_rows"] = [
            {"index": i, "name": c, "count": counts.get(c, 0)}
            for i, c in enumerate(self.object.classes or [])
        ]
        from . import leftout
        ctx["left_out_count"] = len(leftout.left_out_ids(self.object))
        return ctx

    def post(self, request, *args, **kwargs):
        from django.shortcuts import redirect
        from django.contrib import messages

        project = self.get_object()
        name = (request.POST.get("name") or "").strip()
        description = (request.POST.get("description") or "").strip()
        names = request.POST.getlist("class_name")
        origs = request.POST.getlist("class_orig")
        old_classes = project.classes or []

        # Rebuild the class list from the rows (order = display order) and a map
        # old_index -> new_index. A row's class_orig is its original index, or
        # "new". Blank/duplicate names are dropped.
        new_classes, remap, seen = [], {}, set()
        for nm, orig in zip(names, origs):
            nm = (nm or "").strip()
            if not nm or nm.lower() in seen:
                continue
            seen.add(nm.lower())
            new_idx = len(new_classes)
            new_classes.append(nm)
            if orig != "new":
                try:
                    remap[int(orig)] = new_idx
                except (TypeError, ValueError):
                    pass

        if not name:
            messages.error(request, "Project name is required.")
            return redirect("annotations:settings", pk=project.pk)
        if not new_classes:
            messages.error(request, "At least one class is required.")
            return redirect("annotations:settings", pk=project.pk)

        def _old_index(box):
            cid = box.get("class_id")
            if isinstance(cid, int) and 0 <= cid < len(old_classes):
                return cid
            nm = box.get("class")
            return old_classes.index(nm) if nm in old_classes else None

        migrated_frames = dropped_boxes = 0
        for ann in project.annotations.all():
            new_boxes, changed = [], False
            for box in (ann.boxes or []):
                oi = _old_index(box)
                if oi is None:
                    new_boxes.append(box)  # unresolvable — leave untouched
                    continue
                if oi in remap:
                    ni = remap[oi]
                    nb = {**box, "class_id": ni, "class": new_classes[ni]}
                    if nb != box:
                        changed = True
                    new_boxes.append(nb)
                else:  # class removed → drop its boxes
                    changed = True
                    dropped_boxes += 1
            if changed:
                ann.boxes = new_boxes
                ann.save(update_fields=["boxes"])
                migrated_frames += 1

        from . import leftout
        left_out_days = (request.POST.get("left_out_days") or "").strip()
        rules, problems = leftout.parse(left_out_days)

        project.name = name
        project.description = description
        project.classes = new_classes
        project.left_out_days = left_out_days
        project.save(update_fields=["name", "description", "classes", "left_out_days"])

        problems += [f"no clip in this project is from site '{s}'"
                     for s in leftout.unknown_sites(project, rules)]
        if problems:
            messages.warning(request, "Left-out days: " + "; ".join(problems) + ".")
        msg = "Project settings saved."
        if rules:
            msg += f" {len(leftout.left_out_ids(project))} clip(s) are on left-out days."
        if migrated_frames:
            msg += f" Relabeled boxes on {migrated_frames} frame(s)."
        if dropped_boxes:
            msg += f" Dropped {dropped_boxes} box(es) from removed class(es)."
        messages.success(request, msg)
        return redirect("annotations:detail", pk=project.pk)

    def get_success_url(self):
        return reverse_lazy("annotations:detail", kwargs={"pk": self.object.pk})


class ProjectDeleteView(LoginRequiredMixin, View):
    """Delete a project (cascades its annotations + pre-annotation tasks)."""

    def post(self, request, pk):
        from django.shortcuts import redirect
        from django.contrib import messages

        # Deleting is the owner's alone.
        project = get_object_or_404(
            AnnotationProject.owned(request.user), pk=pk)
        name = project.name
        project.delete()
        messages.info(request, f"Deleted project '{name}' and its annotations.")
        return redirect("annotations:list")


class ProjectDetailView(LoginRequiredMixin, DetailView):
    """The project page: frames to review first, clips second.

    Sampling and SAM 3 label the frames in one GPU pass, so what people come
    here to do is review those frames (memory/39). The page leads with three
    numbers — clips, labelled frames, reviewed frames — then a grid of the
    frames still to review, filtered and handed out per frame. The clip table,
    where clips are sampled, is the second tab.
    """

    model = AnnotationProject
    template_name = "annotations/detail.html"
    context_object_name = "project"

    def get_queryset(self):
        # Reading the project. Every write path below names its own level.
        return AnnotationProject.accessible(self.request.user)

    def get_context_data(self, **kwargs):
        from . import assignments as assign_mod
        from . import frames as frames_mod
        from . import sampling_remote

        ctx = super().get_context_data(**kwargs)
        project, user = self.object, self.request.user
        tab = "clips" if self.request.GET.get("tab") == "clips" else "frames"

        ctx["tab"] = tab
        ctx["metrics"] = frames_mod.metrics(project)
        ctx["my_role"] = project.role_for(user)
        ctx["can_assign"] = project.allows(user, "manager")
        ctx["can_review"] = project.allows(user, "reviewer")
        # Which hotel and when stays with managers: sharing a project does not
        # share the footage (people.html).
        ctx["show_source"] = ctx["can_assign"]
        ctx["gpu_sampling"] = sampling_remote.enabled()
        ctx["small_sample"] = sampling_remote.SMALL_SAMPLE
        if ctx["gpu_sampling"]:
            from . import labelers
            ctx["labeler_choices"] = labelers.with_rows(user, project)
        ctx["sampling_status"] = sampling_remote.project_status(project)
        if ctx["can_assign"]:
            from apps.accounts import quota
            ctx["gpu_used"] = quota.project_usage(project)

        # Everyone on the project who may review: the assign dialog's list
        # and the "who" filter.
        from django.contrib.auth import get_user_model
        member_ids = [project.user_id] + list(
            project.shares.exclude(role="viewer").values_list("user_id", flat=True))
        people = {u.pk: u for u in get_user_model().objects.filter(pk__in=member_ids)}
        ctx["members"] = [{"user": people[uid], "dot": person_colour(uid),
                           "is_you": uid == user.id}
                          for uid in member_ids if uid in people]

        loads = assign_mod.workloads(project)
        for w in loads:
            w["dot"] = person_colour(w["user_id"])
            w["is_you"] = w["user_id"] == user.id
        ctx["workloads"] = loads
        ctx["mine"] = next((w for w in loads if w["is_you"]), None)
        # The Reviewed tile's breakdown: every review, by who made it.
        ctx["review_breakdown"] = [w for w in loads if w["reviewed_total"]]
        ctx["review_unrecorded"] = assign_mod.reviewers(project)[1]
        ctx["unassigned"] = assign_mod.unassigned_count(project)
        # When their own list is done, a reviewer helps with everyone else's.
        ctx["help"] = assign_mod.help_counts(project, user)

        if tab == "frames":
            self._frames_context(ctx, frames_mod, assign_mod)
        else:
            self._clips_context(ctx)
        return ctx

    def _frames_context(self, ctx, frames_mod, assign_mod):
        project, user = self.object, self.request.user
        f = frames_mod.parse(self.request.GET)
        base = frames_mod.base(project, f, user)
        pg, cards = frames_mod.page(frames_mod.with_status(base, f["status"]),
                                    self.request.GET.get("page"))
        for c in cards:
            c["assignee_is_you"] = c["assignee"] is not None and c["assignee"].pk == user.id
        ctx.update({
            "frame_filter": f,
            "frame_qs": frames_mod.query(f),
            "frame_qs_nostatus": frames_mod.query({k: v for k, v in f.items()
                                                   if k != "status"}),
            "filter_on": any(f[k] for k in f if k != "status"),
            "status_counts": frames_mod.status_counts(base),
            "pool_count": assign_mod.pool(base).count(),
            "page_obj": pg,
            "frame_cards": cards,
            "device_opts": sorted(
                {(v.device_id, v.device.name)
                 for v in project.videos.select_related("device") if v.device_id},
                key=lambda d: d[1]),
            "site_opts": sorted(set(project.videos.exclude(site_name="")
                                    .values_list("site_name", flat=True)), key=str.lower),
        })

    def _clips_context(self, ctx):
        """The clip table: filter, stage, sampling. Unchanged in substance from
        the page before the review redesign, minus clip assignment."""
        from django.db.models import Count, Q as _Q

        from apps.analysis.views import _sanitize_site, _unsanitize_site

        project = self.object
        videos = project.videos.all()
        video_count = ctx["metrics"]["clips"]

        # Per-video annotated-frame counts in ONE query.
        counted = list(
            videos.annotate(
                annotation_count=Count("annotations",
                                       filter=_Q(annotations__project=project),
                                       distinct=True))
            .select_related("device")
        )

        # GET so a filtered view is a shareable URL. Prefixed v_ so they can't
        # collide with the add-videos modal's av_.
        vf = {k: self.request.GET.get("v_" + k, "").strip()
              for k in ("q", "device", "site", "year", "month", "day",
                        "hfrom", "hto")}

        def _keep(v):
            if vf["q"] and vf["q"].lower() not in (v.title or "").lower():
                return False
            if vf["device"] and str(v.device_id or "") != vf["device"]:
                return False
            if vf["site"] and v.site_name != _unsanitize_site(vf["site"]):
                return False
            for field in ("year", "month", "day"):
                if vf[field] and str(getattr(v, field, "") or "") != vf[field]:
                    return False
            # Hour-of-day window: inclusive start, exclusive end. start > end
            # wraps past midnight (22 -> 4), matching the Processing hub.
            if vf["hfrom"] or vf["hto"]:
                hour = getattr(v, "hour", None)
                if hour is None:
                    return False
                lo = int(vf["hfrom"]) if vf["hfrom"] else 0
                hi = int(vf["hto"]) if vf["hto"] else 24
                inside = (lo <= hour < hi) if lo < hi else (hour >= lo or hour < hi)
                if lo != hi and not inside:
                    return False
            return True

        try:
            filtered = [v for v in counted if _keep(v)]
        except (TypeError, ValueError):
            filtered = counted  # a malformed filter shows everything, not nothing
        filtered.sort(key=lambda v: (v.recorded_at is None, v.recorded_at, v.pk),
                      reverse=True)

        from . import progress as progress_mod

        # Failed: sampling failed and has not succeeded since (a retry that
        # worked clears it).
        from .models import FrameSamplingTask
        tasks = FrameSamplingTask.objects.filter(project=project)
        failed_ids = (set(tasks.filter(status=FrameSamplingTask.Status.FAILED)
                          .values_list("video_id", flat=True))
                      - set(tasks.filter(status=FrameSamplingTask.Status.COMPLETED)
                            .values_list("video_id", flat=True)))
        states = progress_mod.per_video(project, failed_ids)
        stage = (self.request.GET.get("stage") or "").strip()
        if stage in progress_mod.STAGE_LABELS:
            if stage == "new":
                filtered = [v for v in filtered
                            if states.get(v.pk, {}).get("stage", "new") == "new"
                            and v.pk not in failed_ids]
            else:
                wanted = progress_mod.filter_ids(states, len(counted), stage)
                filtered = [v for v in filtered if v.pk in wanted]

        VIDEO_LIST_CAP = 500
        shown = progress_mod.decorate(filtered[:VIDEO_LIST_CAP], states, failed_ids)
        # Latest motion strip per clip (from its most recent motion sampling).
        motion_by_video = {}
        for vid, motion in (FrameSamplingTask.objects
                            .filter(project=project, motion__isnull=False,
                                    video_id__in=[v.pk for v in shown])
                            .order_by("video_id", "-created_at")
                            .values_list("video_id", "motion")):
            motion_by_video.setdefault(vid, motion)
        ctx["video_data"] = [{"video": v, "annotation_count": v.annotation_count,
                              "progress": v.progress,
                              "motion": _motion_strip(motion_by_video.get(v.pk))}
                             for v in shown]
        ctx["video_count"] = video_count
        ctx["stage"] = stage
        counts = progress_mod.stage_counts(states, len(counted), failed_ids)
        ctx["stage_links"] = [("", "All", video_count)] + [
            (key, progress_mod.STAGE_LABELS[key], counts[key])
            for key in ("new", "empty", "labelled", "reviewed", "failed")
            if counts[key] or key == stage]
        ctx["video_filter"] = vf
        ctx["video_filter_on"] = any(vf.values())
        ctx["video_filtered_count"] = len(filtered)
        ctx["video_list_capped"] = len(filtered) > len(shown)
        ctx["hours"] = list(range(24))
        # Options come from the project's own videos, so a filter can never offer
        # a value that matches nothing here.
        ctx["video_filter_opts"] = {
            "devices": sorted({(v.device_id, v.device.name) for v in counted if v.device_id},
                              key=lambda d: d[1]),
            "sites": sorted({_sanitize_site(v.site_name) for v in counted if v.site_name}),
            "years": sorted({v.year for v in counted if v.year}),
            "months": sorted({v.month for v in counted if v.month}),
            "days": sorted({v.day for v in counted if v.day}),
        }


class ReviewRedirectView(LoginRequiredMixin, View):
    """``/review/`` was the frame grid on its own page. The grid is now the
    project page's first tab; old links and bookmarks land there, filters kept."""

    def get(self, request, pk):
        from django.shortcuts import redirect

        get_object_or_404(AnnotationProject.accessible(request.user), pk=pk)
        qs = request.GET.urlencode()
        return redirect(reverse("annotations:detail", args=[pk]) + (f"?{qs}" if qs else ""))


class RemoveVideoView(LoginRequiredMixin, View):
    """Remove one video (and its annotations) from an annotation project."""

    def post(self, request, pk):
        from django.shortcuts import redirect
        from django.contrib import messages

        # Removing a clip discards anyone's work on it.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        video_id = request.POST.get("video_id")
        if video_id:
            project.videos.remove(video_id)
            Annotation.objects.filter(project=project, video_id=video_id).delete()
            messages.info(request, "Video removed from the project.")
        return redirect("annotations:detail", pk=pk)


# Stable per-person colours, so the same face is the same colour on the people
# page, the clip list and every assignment chip.
PERSON_DOTS = ["#16a34a", "#b45309", "#0e7490", "#7c3aed", "#be123c", "#4d7c0f",
               "#0369a1", "#a16207"]


def person_colour(user_id):
    return PERSON_DOTS[(user_id or 0) % len(PERSON_DOTS)]


class PublicBrowseView(LoginRequiredMixin, TemplateView):
    """Datasets and models other people have published.

    Datasets are COPIED, models are USED — a dataset you build on has to be
    yours to change, a model is an artefact you point a pipeline at.
    """

    template_name = "annotations/browse.html"

    def get_context_data(self, **kwargs):
        from apps.training.models import CustomModel

        from . import publishing

        ctx = super().get_context_data(**kwargs)
        tab = self.request.GET.get("tab") or "datasets"

        datasets = []
        for project in AnnotationProject.public()[:60]:
            datasets.append({
                "project": project,
                "summary": publishing.summary(project),
                "mine": project.user_id == self.request.user.id,
            })

        models = (CustomModel.objects
                  .filter(visibility=CustomModel.Visibility.PUBLIC)
                  .select_related("user").order_by("-published_at", "-id")[:60])

        from apps.pipelines import publishing as pipeline_publishing
        from apps.pipelines.models import Pipeline

        pipelines = [{"pipeline": p, "summary": pipeline_publishing.summary(p),
                      "mine": p.user_id == self.request.user.id}
                     for p in Pipeline.public().select_related("user")[:60]]

        ctx.update({
            "tab": tab,
            "datasets": datasets,
            "models": models,
            "pipelines": pipelines,
            "pipeline_count": Pipeline.public().count(),
            "dataset_count": AnnotationProject.public().count(),
            "model_count": CustomModel.objects.filter(
                visibility=CustomModel.Visibility.PUBLIC).count(),
        })
        return ctx


class PublishProjectView(LoginRequiredMixin, View):
    """Publish or unpublish. Owner only — it is their data being offered."""

    def post(self, request, pk):
        from django.contrib import messages
        from django.shortcuts import redirect

        from . import publishing

        project = get_object_or_404(AnnotationProject.owned(request.user), pk=pk)
        if request.POST.get("visibility") == "public":
            publishing.publish(
                project, include_metadata=bool(request.POST.get("include_metadata")))
            messages.success(
                request,
                "Published. Anyone signed in can now view it and take a copy — "
                + ("recording times and site names are included."
                   if project.publish_metadata
                   else "recording times and site names are withheld."))
        else:
            publishing.unpublish(project)
            messages.info(
                request,
                "No longer listed. Copies people already took are unaffected.")
        return redirect("annotations:people", pk=pk)


class CopyProjectView(LoginRequiredMixin, View):
    """Take a copy of a published dataset into your own account."""

    def post(self, request, pk):
        from django.contrib import messages
        from django.shortcuts import redirect

        from . import publishing

        source = get_object_or_404(
            AnnotationProject, pk=pk,
            visibility=AnnotationProject.Visibility.PUBLIC)
        copy = publishing.copy_for(source, request.user,
                                   name=(request.POST.get("name") or "").strip() or None)
        messages.success(
            request,
            f"Copied “{source.name}” — {copy.annotations.count()} frame(s) are "
            "yours to change. The original is untouched.")
        return redirect("annotations:detail", pk=copy.pk)


class ProjectPeopleView(LoginRequiredMixin, TemplateView):
    """Who is on this project, what they may do, and how far along they are.

    Readable by everyone on the project — knowing who else is working on it is
    part of working on it — while every control is owner-only.
    """

    template_name = "annotations/people.html"

    def get_context_data(self, **kwargs):
        from . import assignments as assign_mod
        from .models import ProjectShare

        ctx = super().get_context_data(**kwargs)
        project = get_object_or_404(
            AnnotationProject.accessible(self.request.user), pk=kwargs["pk"])

        loads = {w["user_id"]: w for w in assign_mod.workloads(project)}
        people = [{
            "user": project.user, "role": "owner", "role_label": "Owner",
            "dot": person_colour(project.user_id),
            "is_you": project.user_id == self.request.user.id,
            "share": None, "load": loads.get(project.user_id),
        }]
        for share in project.shares.select_related("user").all():
            people.append({
                "user": share.user, "role": share.role,
                "dot": person_colour(share.user_id),
                "role_label": share.get_role_display(),
                "is_you": share.user_id == self.request.user.id,
                "share": share, "load": loads.get(share.user_id),
            })

        ctx.update({
            "project": project,
            "people": people,
            "roles": ProjectShare.Role.choices,
            "can_manage_people": project.user_id == self.request.user.id,
            "unassigned_count": assign_mod.unassigned_count(project),
            "my_role": project.role_for(self.request.user),
        })
        return ctx


class ShareInviteView(LoginRequiredMixin, View):
    """Add a person to the project. Owner only."""

    def post(self, request, pk):
        from django.contrib import messages
        from django.contrib.auth import get_user_model
        from django.shortcuts import redirect

        from .models import ProjectShare

        project = get_object_or_404(AnnotationProject.owned(request.user), pk=pk)
        who = (request.POST.get("who") or "").strip()
        role = request.POST.get("role") or ProjectShare.Role.REVIEWER

        User = get_user_model()
        user = (User.objects.filter(username__iexact=who).first()
                or User.objects.filter(email__iexact=who).first())
        if user is None:
            messages.error(request, f"No account matches “{who}”.")
        elif user.id == project.user_id:
            messages.info(request, "You already own this project.")
        elif role not in dict(ProjectShare.Role.choices):
            messages.error(request, "Unknown role.")
        else:
            share, created = ProjectShare.objects.update_or_create(
                project=project, user=user,
                defaults={"role": role, "created_by": request.user})
            messages.success(
                request,
                f"{'Added' if created else 'Updated'} {user.username} as "
                f"{share.get_role_display().split('—')[0].strip().lower()}.")
        return redirect("annotations:people", pk=pk)


class ShareUpdateView(LoginRequiredMixin, View):
    """Change someone's role, or remove them. Owner only."""

    def post(self, request, pk):
        from django.contrib import messages
        from django.shortcuts import redirect

        from .models import ProjectShare

        project = get_object_or_404(AnnotationProject.owned(request.user), pk=pk)
        share = get_object_or_404(ProjectShare, project=project,
                                  pk=request.POST.get("share_id"))

        if request.POST.get("remove"):
            # Their unreviewed frames go back to the pool rather than staying
            # with someone who can no longer open them.
            from . import assignments as assign_mod
            freed = assign_mod.release(project, share.user)
            name = share.user.username
            share.delete()
            messages.info(
                request,
                f"Removed {name}." + (f" {freed} frame(s) returned to the "
                                      "unassigned pool." if freed else ""))
        else:
            role = request.POST.get("role")
            if role in dict(ProjectShare.Role.choices):
                share.role = role
                share.save(update_fields=["role"])
                messages.success(request, f"{share.user.username} is now a "
                                          f"{role}.")
        return redirect("annotations:people", pk=pk)


class AssignFramesView(LoginRequiredMixin, View):
    """Give a reviewer N frames to review, or take theirs back. Manager and up.

    The N come from the frames the page is showing (its filter), still to
    review and held by nobody — spread across clips and days by default, or
    whole clips oldest first.
    """

    def post(self, request, pk):
        from django.contrib import messages
        from django.contrib.auth import get_user_model
        from django.shortcuts import redirect

        from . import assignments as assign_mod
        from . import frames as frames_mod

        project = get_object_or_404(AnnotationProject.manageable(request.user), pk=pk)
        f = frames_mod.parse(request.POST)
        back = reverse("annotations:detail", args=[pk]) + "?" + frames_mod.query(f)

        who = get_user_model().objects.filter(pk=request.POST.get("reviewer") or 0).first()
        # Only people who may review here, or the frames sit with someone who
        # cannot open them.
        if who is None or not project.allows(who, "reviewer"):
            messages.error(request, "Pick someone on this project who can review.")
            return redirect(back)

        if request.POST.get("release"):
            freed = assign_mod.release(project, who)
            messages.info(request, f"Returned {freed} unreviewed frame(s) from "
                                   f"{who.username} to the pool.")
            return redirect(back)

        try:
            count = max(0, min(int(request.POST.get("count") or 0), 100_000))
        except (TypeError, ValueError):
            count = 0
        order = "clips" if request.POST.get("order") == "clips" else "spread"
        pool = assign_mod.pool(frames_mod.base(project, f, request.user))
        done = assign_mod.assign(project, assign_mod.pick(pool, count, order), who,
                                 by=request.user)
        if done:
            messages.success(request, f"Assigned {done} frame(s) to {who.username}.")
        else:
            messages.warning(request, "No unassigned frames to review match this filter.")
        return redirect(back)


class TakeFramesView(LoginRequiredMixin, View):
    """A reviewer takes frames from the pool for themselves, or gives theirs back."""

    def post(self, request, pk):
        from django.contrib import messages
        from django.shortcuts import redirect

        from . import assignments as assign_mod

        project = get_object_or_404(AnnotationProject.reviewable(request.user), pk=pk)
        if request.POST.get("release"):
            freed = assign_mod.release(project, request.user)
            messages.info(request, f"Returned {freed} frame(s) to the pool.")
        else:
            try:
                count = max(1, min(int(request.POST.get("count") or 100), 1000))
            except (TypeError, ValueError):
                count = 100
            pool = assign_mod.pool(Annotation.objects.filter(project=project))
            done = assign_mod.assign(project, assign_mod.pick(pool, count), request.user,
                                     by=request.user)
            if done:
                messages.success(request, f"Took {done} frame(s) to review.")
            else:
                messages.info(request, "Nothing left in the pool.")
        return redirect("annotations:detail", pk=pk)


# One add is capped: every added clip is frame-sampled (up to max_frames each)
# on the web process, so a whole camera's history in one go would queue
# millions of frames. Bigger sets take several adds — ideally even spreads.
ADD_CAP = 1000
ADD_PAGE_SIZE = 200


def sampling_remote_enabled():
    from . import sampling_remote
    return sampling_remote.enabled()


def _frames_per_clip():
    """Frames an added clip is sampled into (the add confirm's estimate).
    Adds use the motion / GPU default (20), not the even-spacing one (100)."""
    from . import sampling
    return sampling.motion_params()["max_frames"]


def _clips_per_hour():
    """Recent sampling throughput — clips finished in the last hour, any
    project. The add confirm divides by this; None until there is a pace."""
    from datetime import timedelta
    from django.utils import timezone
    from .models import FrameSamplingTask
    n = FrameSamplingTask.objects.filter(
        status=FrameSamplingTask.Status.COMPLETED,
        completed_at__gte=timezone.now() - timedelta(hours=1)).count()
    return n or None


def _page_of_clips(qs, in_project, offset):
    """One page of the picker grid, newest first, marked if already added."""
    videos = list(qs.select_related("device")
                  .order_by("-recorded_at", "-uploaded_at", "-id")[offset:offset + ADD_PAGE_SIZE])
    for v in videos:
        v.in_project = v.pk in in_project
    return videos


def _motion_strip(motion):
    """The clip row's motion strip: bar heights (px) and which bars were picked."""
    if not motion or not motion.get("profile"):
        return None
    picked = set(motion.get("picked") or [])
    return {"bars": [{"h": max(1, round(v * 0.16)), "picked": i in picked}
                     for i, v in enumerate(motion["profile"])],
            "n_picked": len(picked)}


class AddVideosGridView(LoginRequiredMixin, View):
    """The next page of the picker grid ("Load older clips"), as HTML."""

    def get(self, request, pk):
        from django.template.loader import render_to_string
        from apps.devices.models import Device
        from apps.videos import workspace
        from apps.videos.models import Video

        project = get_object_or_404(AnnotationProject.manageable(request.user), pk=pk)
        params = request.GET
        try:
            offset = max(0, int(params.get("offset") or 0))
        except (TypeError, ValueError):
            offset = 0
        qs = workspace.apply_video_filters(Video.accessible(request.user), params)
        in_project = set(project.videos.values_list("pk", flat=True))
        membership = (params.get("member") or "").strip()
        if membership == "in":
            qs = qs.filter(pk__in=in_project)
        elif membership == "out":
            qs = qs.exclude(pk__in=in_project)
        videos = _page_of_clips(qs, in_project, offset)
        devices = Device.accessible(request.user).order_by("name")
        dots = workspace.dots_by_device(workspace.device_rows(devices, [], {}))
        html = render_to_string("videos/_review_grid.html", {
            "video_days": workspace.group_by_day(videos, dots),
            "can_select": True,
            "card_status_template": "annotations/_card_membership.html",
        }, request=request)
        next_offset = offset + len(videos)
        return JsonResponse({"html": html, "count": len(videos),
                             "next_offset": next_offset,
                             "has_more": len(videos) == ADD_PAGE_SIZE and next_offset < qs.count()})


def _account_rails(user, accessible, qs, params):
    """The add-clips rail's Account menu and its site rows.

    Accounts: every account whose clips this user can see, with how many —
    their own, the owners of units shared with them, and for a platform admin
    everyone. Listed only when there is more than one. Sites: those of the
    chosen account's clips (or of every clip the user can see through a
    share), not only the user's own. Uploads have a site but no unit, so
    without this another account's uploads had no row to pick them by.
    """
    from apps.videos import workspace
    from apps.videos.models import Site

    rows = list(accessible.order_by().values("user_id", "user__username")
                .annotate(n=models.Count("id")))
    rows.sort(key=lambda r: (r["user_id"] != user.id, (r["user__username"] or "").lower()))
    owner = str(params.get("owner") or "")
    accounts = []
    if len(rows) > 1 or owner:
        accounts = [{"id": r["user_id"], "name": r["user__username"], "count": r["n"],
                     "is_you": r["user_id"] == user.id,
                     "selected": owner == str(r["user_id"])} for r in rows]

    if owner.isdigit():
        scope = accessible.filter(user_id=int(owner))
    elif user.is_superuser:
        # Every account's sites would be a very long list: pick an account first.
        scope = accessible.filter(user=user)
    else:
        scope = accessible
    in_scope = models.Q(pk__in=scope.exclude(site=None).values("site_id"))
    if not owner or owner == str(user.id):
        in_scope |= models.Q(user=user)   # your own sites, with or without clips yet
    sites = Site.objects.filter(in_scope).select_related("user").order_by("name")
    site_rows = workspace.site_rows(
        sites, workspace._values(params, "site_id"),
        dict(qs.exclude(site=None).order_by().values_list("site_id").annotate(models.Count("id"))))
    for row in site_rows:
        row["owner"] = "" if row["obj"].user_id == user.id else row["obj"].user.username
    return accounts, site_rows


class AddVideosWorkspaceView(LoginRequiredMixin, TemplateView):
    """Choosing clips to annotate, in the interface built for choosing clips.

    The picker used to be a checkbox list of filenames in a five-row scroll box
    capped at 500 — the decision that determines what the model learns, made by
    reading titles through a window. This is the Processing hub's rail and grid,
    shared rather than copied, plus the coverage map that says whether the
    sample is lopsided.
    """

    template_name = "annotations/add_videos.html"

    def get_context_data(self, **kwargs):
        from apps.devices.models import Device
        from apps.videos import workspace
        from apps.videos.models import Site, Video

        from . import labelers

        from . import coverage as coverage_mod

        ctx = super().get_context_data(**kwargs)
        # Adding clips restructures the project and spends decode time.
        project = get_object_or_404(
            AnnotationProject.manageable(self.request.user), pk=kwargs["pk"])
        params = self.request.GET

        accessible = Video.accessible(self.request.user)
        qs = workspace.apply_video_filters(accessible, params)
        in_project = set(project.videos.values_list("pk", flat=True))

        devices = Device.accessible(self.request.user).order_by("name")
        per_device = dict(
            qs.exclude(device=None).order_by()
            .values_list("device_id").annotate(models.Count("id")))
        rows = workspace.device_rows(devices, workspace._values(params, "device"),
                                     per_device)
        dots = workspace.dots_by_device(rows)

        # Clips already in the project stay in the grid, marked. Hiding them is
        # what makes over-sampling one hotel invisible — the same reason a
        # reference with zero visits keeps its row.
        membership = (params.get("member") or "").strip()
        if membership == "in":
            qs = qs.filter(pk__in=in_project)
        elif membership == "out":
            qs = qs.exclude(pk__in=in_project)

        videos = _page_of_clips(qs, in_project, 0)
        accounts, site_rows = _account_rails(self.request.user, accessible, qs, params)

        ctx.update({
            "project": project,
            "accounts": accounts,
            "f": workspace.current_filter(params),
            "opts": workspace.filter_options(accessible),
            "device_rows": rows,
            "site_rows": site_rows,
            "video_days": workspace.group_by_day(videos, dots),
            "video_count": qs.count(),
            "page_size": ADD_PAGE_SIZE,
            "add_cap": ADD_CAP,
            "frames_per_clip": _frames_per_clip(),
            "clips_per_hour": _clips_per_hour(),
            "gpu_sampling": sampling_remote_enabled(),
            "labeler_choices": (labelers.with_rows(self.request.user, project)
                                if sampling_remote_enabled() else []),
            "date_overview": workspace.date_overview(
                workspace.apply_video_filters(accessible, workspace.without_dates(params))),
            "grid_page_url": reverse("annotations:add_videos_grid", args=[project.pk]),
            "available_total": accessible.count(),
            "in_project_count": len(in_project),
            "member": membership,
            "member_choices": (("", "Show all"), ("out", "Not yet added"),
                               ("in", "Already added")),
            "coverage": coverage_mod.build(
                workspace.apply_video_filters(accessible, params),
                project.videos.all(), devices, dots),
            "card_status_template": "annotations/_card_membership.html",
            "filter_action": reverse("annotations:add_videos_page", args=[project.pk]),
        })
        return ctx


class AddVideosDraftView(LoginRequiredMixin, View):
    """Pre-select a balanced spread across the hotels and hours the project lacks."""

    def get(self, request, pk):
        from apps.videos import workspace
        from apps.videos.models import Video

        from . import coverage as coverage_mod

        # Part of adding clips.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        qs = workspace.apply_video_filters(Video.accessible(request.user), request.GET)
        if request.GET.get("even"):
            # "Pick an even N across everything matching the filter".
            try:
                n = max(1, min(int(request.GET.get("n") or ADD_CAP), ADD_CAP))
            except (TypeError, ValueError):
                n = ADD_CAP
            picks = coverage_mod.even_spread(qs, project.videos.all(), n, project=project)
        else:
            try:
                per_cell = max(1, min(int(request.GET.get("per_cell") or 2), 10))
            except (TypeError, ValueError):
                per_cell = 2
            picks = coverage_mod.draft(qs, project.videos.all(), per_cell=per_cell, project=project)
        return JsonResponse({"picks": picks,
                             "video_ids": [p["id"] for p in picks],
                             "count": len(picks)})


class AddVideosView(LoginRequiredMixin, View):
    """Add selected videos to an annotation project."""

    def post(self, request, pk):
        from django.shortcuts import redirect
        from django.contrib import messages

        # Adding clips restructures the project.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        from apps.videos.models import Video

        if request.POST.get("mode") == "filter":
            # "Add all N matching this filter": resolved here from the filter
            # the page was showing, so no id list has to cross the wire. Not
            # capped — the page confirms the size first.
            from apps.videos import workspace
            qs = workspace.apply_video_filters(Video.accessible(request.user), request.POST)
            video_ids = list(qs.exclude(pk__in=project.videos.values("pk"))
                             .values_list("pk", flat=True))
            return self._add(request, project, video_ids, skipped=0)

        # Picks that were never on screen (drafts) arrive as one comma list.
        video_ids = request.POST.getlist("video_ids") + [
            v for v in (request.POST.get("extra_ids") or "").split(",") if v.strip()]
        try:
            video_ids = sorted({int(v) for v in video_ids})
        except (TypeError, ValueError):
            messages.error(request, "Invalid clip selection.")
            return redirect("annotations:add_videos_page", pk=pk)

        if not video_ids:
            messages.warning(request, "No videos selected.")
            return redirect("annotations:detail", pk=pk)
        if len(video_ids) > ADD_CAP:
            messages.error(
                request, f"{len(video_ids)} clips selected — one add is limited to "
                f"{ADD_CAP:,}. Add them in batches, or use an even spread.")
            return redirect("annotations:add_videos_page", pk=pk)

        already = set(project.videos.filter(pk__in=video_ids).values_list("pk", flat=True))
        return self._add(request, project, [v for v in video_ids if v not in already],
                         skipped=len(already))

    def _add(self, request, project, video_ids, skipped):
        from django.shortcuts import redirect
        from django.contrib import messages
        from apps.videos.models import Video

        if not video_ids:
            messages.warning(request, "Nothing new to add — those clips are already in the project.")
            return redirect("annotations:detail", pk=project.pk)
        # GPU sampling is checked against credits before anything is added, so
        # a refused add leaves the project as it was. Web-process sampling is free.
        from apps.accounts import quota
        from . import labelers, sampling_remote
        spec = {"labeler": labelers.SAM3}
        if sampling_remote.enabled():
            try:
                quota.check(request.user, [quota.sampling_work(len(video_ids))])
                spec = labelers.from_post(request.POST, request.user, project)
            except quota.QuotaExceeded as e:
                messages.error(request, e.message)
                return redirect("annotations:add_videos_page", pk=project.pk)
            except labelers.LabelerError as e:
                messages.error(request, f"{e} Nothing was added.")
                return redirect("annotations:add_videos_page", pk=project.pk)
        # Accessible, not owned: the picker lists clips from shared devices, so
        # restricting the add to owned ones silently drops half a selection.
        added_ids = list(Video.accessible(request.user).filter(pk__in=video_ids)
                         .values_list("pk", flat=True))
        through = project.videos.through
        through.objects.bulk_create(
            [through(annotationproject_id=project.pk, video_id=v) for v in added_ids],
            ignore_conflicts=True, batch_size=1000)
        added = len(added_ids)

        # Sample them straight away. Adding a clip and then remembering to
        # sample it were two steps that always ran together, and forgetting the
        # second left the clip looking added-but-empty with nothing saying why.
        # Re-sampling with different knobs stays available on the project page.
        from . import sampling
        from .models import FrameSamplingTask

        # Queued in one insert; the bounded decode pool works through them two
        # at a time (and the reconciler re-feeds any a deploy interrupts).
        # New clips are sampled by motion: their most active frames, not every
        # Nth one, so a labeller isn't handed a stack of empty frames.
        from . import leftout
        if sampling_remote.enabled():
            # GPU: sample and pre-label in one pass, for the classes picked on
            # the add page (all of the project's by default), by SAM 3 or the
            # YOLO model picked there.
            picked = [c for c in request.POST.getlist("s_classes") if c in (project.classes or [])]
            params = sampling_remote.params_for(picked or project.classes, labeler=spec)
        else:
            params = sampling.motion_params()
        # Added, but not sampled: clips on the project's left-out days and
        # files with no video in them.
        keep, left_out, empty = leftout.split_for_sampling(
            project, Video.objects.filter(pk__in=added_ids).select_related("site", "device"))
        tasks = FrameSamplingTask.objects.bulk_create([
            FrameSamplingTask(user=request.user, project=project, video=v, params=params)
            for v in keep], batch_size=1000)
        if params.get("roi") == "device":
            _warn_no_roi(request, sampling_remote.without_roi(keep))
        sampling_remote.start(tasks)

        if params["method"] == sampling_remote.METHOD:
            how = (f" and queued them on the GPU to find and pre-label up to "
                   f"{params['max_frames']} frames each with "
                   f"{sampling_remote.labeler_note(params)}. The first batch may wait several "
                   "minutes for the GPU to start. Frames appear as batches finish.")
        else:
            how = (" and started sampling their most active frames — up to "
                   f"{params['max_frames']} each, at least {params['min_gap_s']:g}s apart. "
                   "Frames appear as they finish.")
        messages.success(
            request,
            f"Added {added} clip(s)"
            + (f" ({skipped} already in the project, skipped)" if skipped else "")
            + how + leftout.skipped_note(left_out, empty))
        return redirect("annotations:detail", pk=project.pk)


def _warn_no_roi(request, missing):
    """Sampling scores motion inside the clip's ROI; without one it is the
    whole frame, where leaves and shadows move too."""
    from django.contrib import messages
    if missing:
        messages.warning(
            request, f"No ROI drawn for {', '.join(missing[:5])}"
            + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
            + ": motion there is scored on the whole frame, so moving leaves can pick frames. "
            "Draw one from the Sites link on the Clips page to look only at the hotel.")


def _editor_queue(project, user, params):
    """The frames the editor's prev/next walks, and the query string that keeps it.

    Opened from the review grid ("Review these", "Continue reviewing") the
    editor carries that grid's filter, so prev/next stay inside it. Opened any
    other way — a clip link, "go to frame" — it walks every frame.
    """
    from . import frames as frames_mod

    if any(k in params for k in frames_mod.FILTER_KEYS):
        f = frames_mod.parse(params)
        return frames_mod.filtered(project, f, user), "&" + frames_mod.query(f), f
    return Annotation.objects.filter(project=project), "", None


def _editor_landing(project, user, params):
    """Where the editor should open, or None to open what was asked for.

    With a clip: that frame if it was sampled, else the clip's first frame
    still to review (else its first frame). With a queue (the grid's filter):
    its first frame. Otherwise: the first frame still to review assigned to
    the user, then in the pool, then any.
    """
    from . import frames as frames_mod

    video_id, frame = params.get("video"), params.get("frame")
    frames = Annotation.objects.filter(project=project)
    todo = frames.filter(reviewed=False)
    order = frames_mod.ORDER
    queue, suffix, f = _editor_queue(project, user, params)
    try:
        frame = int(frame) if frame not in (None, "") else None
    except (TypeError, ValueError):
        frame = None

    if video_id:
        if not project.videos.filter(pk=video_id).exists():
            return None
        if frame is not None and frames.filter(video_id=video_id, frame_number=frame).exists():
            return None
        hit = (todo.filter(video_id=video_id).order_by("frame_number").first()
               or frames.filter(video_id=video_id).order_by("frame_number").first())
    elif f is not None:
        hit = queue.order_by(*([f"-{k}" for k in order] if frames_mod.backwards(f) else order)).first()
    else:
        hit = (todo.filter(assigned_to=user).order_by(*order).first()
               or todo.filter(assigned_to__isnull=True).order_by(*order).first()
               or frames.order_by(*order).first())
    if hit is None:
        return None
    return (reverse("annotations:editor", args=[project.pk])
            + f"?video={hit.video_id}&frame={hit.frame_number}{suffix}")


class AnnotationEditorView(LoginRequiredMixin, TemplateView):
    template_name = "annotations/editor.html"

    def get(self, request, *args, **kwargs):
        """Return JSON for AJAX frame navigation, HTML for normal page load."""
        if request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.GET.get("format") == "json":
            # Opening the editor is reading; SaveAnnotationView decides who
            # may actually draw, and on which clip.
            project = get_object_or_404(
                AnnotationProject.accessible(request.user), pk=self.kwargs["pk"])
            video_id = request.GET.get("video")
            frame_number = int(request.GET.get("frame", 0))
            boxes = []
            if video_id:
                try:
                    video = project.videos.get(pk=video_id)
                    ann = Annotation.objects.get(project=project, video=video, frame_number=frame_number)
                    boxes = ann.boxes
                except (Annotation.DoesNotExist, Exception):
                    boxes = []
            return JsonResponse({"boxes": boxes, "frame": frame_number})
        # Land on a real frame. "Annotate" opens the editor with no clip, and
        # clip links say frame=0 — which motion sampling rarely picks — so both
        # used to show an empty canvas with no prev/next.
        from django.shortcuts import redirect
        project = get_object_or_404(
            AnnotationProject.accessible(request.user), pk=self.kwargs["pk"])
        target = _editor_landing(project, request.user, request.GET)
        if target:
            return redirect(target)
        return super().get(request, *args, **kwargs)

    def get_context_data(self, **kwargs):
        logger = logging.getLogger(__name__)

        ctx = super().get_context_data(**kwargs)
        try:
            project = get_object_or_404(
                AnnotationProject.accessible(self.request.user),
                pk=self.kwargs["pk"])
        except Exception as e:
            logger.error("Editor: project lookup failed: %s", e)
            raise

        video_id = self.request.GET.get("video")
        frame_number = int(self.request.GET.get("frame", 0))

        video = None
        boxes = []
        if video_id:
            try:
                video = project.videos.get(pk=video_id)
            except Exception as e:
                logger.error("Editor: video %s not in project %s: %s", video_id, project.pk, e)
                video = None
            try:
                annotation = Annotation.objects.select_related("assigned_to").get(
                    project=project, video=video, frame_number=frame_number
                )
                boxes = annotation.boxes
                # On someone else's list: say so, so a helper knows whose
                # frame this is. Saving it is still allowed (may_edit_frame).
                if annotation.assigned_to_id not in (None, self.request.user.id):
                    ctx["helping_for"] = annotation.assigned_to.username
            except Annotation.DoesNotExist:
                boxes = []

        # A clip kept in the user's own bucket: annotating needs frames from
        # our storage, so it's copied in (queued once; the page shows a
        # spinner and reloads). memory/54.
        ctx["transferring"] = False
        if video and video.storage_key.startswith("s3://") and video.source_id:
            from apps.sources import copying
            from apps.sources.models import SourceCopy
            copying.queue(video, SourceCopy.Purpose.KEEP)
            ctx["transferring"] = True

        ctx["project"] = project
        ctx["video"] = video
        ctx["frame_number"] = frame_number
        ctx["boxes"] = json.dumps(boxes)
        ctx["classes"] = json.dumps(project.classes)
        ctx["videos"] = project.videos.all()
        ctx["video_url"] = ""

        # Prev/next: a keyset step through the queue (the grid's filter, or
        # every frame). It used to load every frame key and search the list.
        from . import frames as frames_mod

        queue, suffix, f = _editor_queue(project, self.request.user, self.request.GET)
        ctx["queue_filter"] = f
        ctx["queue_qs"] = suffix.lstrip("&")
        ctx["total_project_frames"] = 0
        ctx["current_frame_index"] = 0
        ctx["prev_frame_url"] = ""
        ctx["next_frame_url"] = ""
        if video:
            pos, total, prev, nxt = frames_mod.neighbours(
                queue, video.pk, frame_number, reverse=frames_mod.backwards(f))
            base_url = f"/annotations/{project.pk}/edit/"
            ctx["total_project_frames"] = total
            ctx["current_frame_index"] = min(pos, total)
            if prev:
                ctx["prev_frame_url"] = f"{base_url}?video={prev[0]}&frame={prev[1]}{suffix}"
            if nxt:
                ctx["next_frame_url"] = f"{base_url}?video={nxt[0]}&frame={nxt[1]}{suffix}"

        # Presigned URL for video playback
        if video and video.storage_key and not video.storage_key.startswith("s3://"):
            try:
                from config.storage import get_s3_client
                ctx["video_url"] = get_s3_client().generate_presigned_url(
                    "raw-videos", video.storage_key,
                )
            except Exception:
                pass

        return ctx


class TransferVideoView(LoginRequiredMixin, View):
    """Ingest an external-S3 video into our raw-videos bucket so frames are available."""

    def post(self, request, pk):
        from django.shortcuts import redirect
        from django.contrib import messages

        # Moving a clip between projects.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        video_id = request.POST.get("video_id")
        frame = request.POST.get("frame", 0)

        from apps.videos.models import Video
        # The clip has to be in this project. Filtering on ownership instead
        # would make every manager on a shared project unable to touch clips
        # the owner added — which is all of them.
        video = get_object_or_404(project.videos.all(), pk=video_id)

        if not video.storage_key.startswith("s3://"):
            messages.info(request, "Video is already in storage.")
            return redirect(f"/annotations/{pk}/edit/?video={video_id}&frame={frame}")

        if not video.source_id:
            messages.error(request, "The storage this clip came from was removed.")
        else:
            # In the background (memory/54): a large clip can take minutes.
            from apps.sources import copying
            from apps.sources.models import SourceCopy
            copying.queue(video, SourceCopy.Purpose.KEEP)
            messages.info(request, "Copying the clip into your BeeMonitor storage. Frames appear when it's done.")

        return redirect(f"/annotations/{pk}/edit/?video={video_id}&frame={frame}")


class SaveAnnotationView(LoginRequiredMixin, View):
    def post(self, request, pk):
        # Reviewing: any reviewer may save any frame of the project, assigned
        # to them or not (may_edit_frame).
        project = get_object_or_404(
            AnnotationProject.reviewable(request.user), pk=pk)
        try:
            data = json.loads(request.body)
        except json.JSONDecodeError:
            return JsonResponse({"error": "Invalid JSON"}, status=400)

        video_id = data.get("video_id")
        frame_number = data.get("frame_number")
        boxes = data.get("boxes", [])
        if not isinstance(boxes, list):
            return JsonResponse({"error": "boxes must be a list"}, status=400)
        # A polygon keeps its outline with its box as the bounds (memory/93).
        from .shapes import clean_label
        boxes = [clean_label(b) for b in boxes]

        if video_id is None or frame_number is None:
            return JsonResponse({"error": "video_id and frame_number are required"}, status=400)

        video = get_object_or_404(project.videos, pk=video_id)

        frame = (Annotation.objects.select_related("assigned_to")
                 .filter(project=project, video=video, frame_number=frame_number).first())
        if not project.may_edit_frame(request.user, frame):
            return JsonResponse({"error": "Only reviewers can save frames."}, status=403)

        # A human saving in the editor = a human review.
        from django.utils import timezone
        annotation, created = Annotation.objects.update_or_create(
            project=project,
            video=video,
            frame_number=frame_number,
            defaults={
                "boxes": boxes,
                "reviewed": True,
                "review_source": Annotation.ReviewSource.HUMAN,
                "reviewed_at": timezone.now(),
                "reviewed_by": request.user,
                # A human saved this frame, so it is no longer a bare sampled
                # placeholder — including when they saved it with no boxes, which
                # is a deliberate negative example.
                "sampled_only": False,
            },
        )

        return JsonResponse({
            "success": True,
            "created": created,
            "annotation_id": annotation.pk,
            "reviewed": True,
        })


# Bounded pool for the (short) pre-annotation SPAWN — transfer video if needed,
# then invoke_endpoint_async. Finalization is NOT here; the reconciler does it.
_PREANNOT_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="preannot-spawn")


def _unsent(status, output_uri) -> bool:
    """A pre-annotation task that may still be sent to the GPU: queued, or
    claimed by the drain (processing, no output location yet)."""
    from .models import PreAnnotationTask
    return (status == PreAnnotationTask.Status.QUEUED
            or (status == PreAnnotationTask.Status.PROCESSING and not output_uri))


def spawn_preannotation_async(task_pk: int) -> None:
    _PREANNOT_POOL.submit(_spawn_preannotation, task_pk)


class _PreannotCancelled(Exception):
    """A cancel landed between the payload upload and the invoke."""


def _spawn_preannotation(task_pk: int) -> None:
    """Fire the SageMaker async invocation for one PreAnnotationTask and store
    its output/failure S3 URIs. Durable: after this returns the reconciler can
    finalize the task even across a deploy. Runs in a bounded thread."""
    import django
    django.setup()
    import boto3
    from botocore.config import Config
    from django.conf import settings
    from django.db import connection
    from django.utils import timezone

    from apps.accounts import quota

    from .models import PreAnnotationTask

    try:
        task = PreAnnotationTask.objects.select_related("project", "video", "video__source").get(pk=task_pk)
    except PreAnnotationTask.DoesNotExist:
        connection.close()
        return

    # Cancel guard: a task cancelled while waiting in the pool must never reach
    # the GPU (an async invocation can't be recalled once sent). Also inert
    # against accidental double-spawn.
    if not _unsent(task.status, task.output_uri):
        logger.info("pre-annotate task %s skipped (status=%s)", task_pk, task.status)
        connection.close()
        return

    try:
        video = task.video
        blob_path = video.storage_key
        if blob_path.startswith("s3://"):
            from apps.analysis.views import _ingest_external_s3_to_storage
            blob_path = _ingest_external_s3_to_storage(video, f"pa{task.pk}")

        labeler = task.labeler
        # YOLO runs on the SAM 3 endpoint too (same image): one GPU endpoint
        # for pre-labeling. The tracking endpoint is the fallback.
        endpoint = settings.SAGEMAKER_SAM3_ENDPOINT_NAME
        if labeler != "sam3" and not endpoint:
            endpoint = settings.SAGEMAKER_ENDPOINT_NAME
        if not endpoint:
            raise RuntimeError(f"{'SAM3' if labeler=='sam3' else 'YOLO'} endpoint not configured")

        in_bucket = settings.SAGEMAKER_INPUT_BUCKET
        region = settings.AWS_REGION
        p = task.params or {}
        payload = {
            "task": "pre_annotate",
            "job_id": f"preannot-{task_pk}",
            "user_id": str(task.user_id),
            "video_blob_path": blob_path,
            # Detector for the unified image: SAM 3 text-prompt (the only
            # pre-annotation labeler now). The endpoint runs it on the g5.
            "detector_kind": "sam3" if labeler == "sam3" else "yolo",
            # Detect only the requested labels (SAM 3 prompts / YOLO filter);
            # finalize re-maps class ids by name against the project's classes.
            # A YOLO model with a class map keeps its own classes; finalize
            # renames them onto the project's.
            "classes": list(p["class_map"]) if p.get("class_map")
            else (p.get("target_labels") or task.project.classes),
            "sample_interval": p.get("sample_interval", 10),
            "max_frames": p.get("max_frames", 300),
            "confidence_threshold": p.get("confidence", 0.15),
            "selection": p.get("selection", "uniform"),
            "nms_iou": p.get("nms_iou", 0.5),
            "max_detections": p.get("max_detections", 100),
        }
        if p.get("frame_numbers"):  # per-frame pre-annotate (editor) targets exact frames
            payload["frame_numbers"] = p["frame_numbers"]
        if task.custom_model_key:
            payload["custom_bee_model_path"] = task.custom_model_key

        cfg = Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2})

        def _still_wanted() -> bool:
            # Last look before spending GPU money: the ingest + payload upload
            # can be slow, so re-check that a cancel didn't land meanwhile.
            cur, cur_out = (PreAnnotationTask.objects.filter(pk=task_pk)
                            .values_list("status", "output_uri").first() or (None, ""))
            if not _unsent(cur, cur_out):
                logger.info("pre-annotate task %s cancelled before invoke (status=%s)",
                            task_pk, cur)
                return False
            return True

        def _invoke_sagemaker():
            s3 = boto3.client("s3", region_name=region, config=cfg)
            smrt = boto3.client("sagemaker-runtime", region_name=region, config=cfg)
            key = f"preannotate/{task.project_id}/{task_pk}-{labeler}.json"
            s3.put_object(Bucket=in_bucket, Key=key,
                          Body=json.dumps(payload).encode("utf-8"),
                          ContentType="application/json")
            if not _still_wanted():
                raise _PreannotCancelled()
            resp = smrt.invoke_endpoint_async(
                EndpointName=endpoint,
                InputLocation=f"s3://{in_bucket}/{key}",
                ContentType="application/json",
                InferenceId=f"preannot-{task_pk}",
                # Default is 15 min; long videos need the platform max (1 h).
                InvocationTimeoutSeconds=3600,
            )
            fail_loc = resp.get("FailureLocation", "") or ""
            if not fail_loc:
                fail_loc = resp["OutputLocation"].replace(".out", ".failure")
            return resp["OutputLocation"], fail_loc

        from apps.analysis import gpu_transport
        # On EC2 writing the request IS the send: look for a cancel first.
        if gpu_transport.primary() == gpu_transport.EC2 and not _still_wanted():
            return
        try:
            sent = gpu_transport.send(f"preannot-{task_pk}", payload, endpoint,
                                      _invoke_sagemaker)
        except _PreannotCancelled:
            return
        # Guarded: only a still-QUEUED row advances to PROCESSING. If a cancel
        # won the race after the invoke, the row stays CANCELLED — the
        # reconciler only polls QUEUED/PROCESSING, so the GPU result is
        # discarded (the documented cancel semantics).
        PreAnnotationTask.objects.filter(
            pk=task_pk, output_uri="",
            status__in=[PreAnnotationTask.Status.QUEUED, PreAnnotationTask.Status.PROCESSING],
        ).update(
            status=PreAnnotationTask.Status.PROCESSING,
            output_uri=sent.output_uri, failure_uri=sent.failure_uri,
            params={**(task.params or {}), "gpu": sent.record},
            started_at=timezone.now(),
            # The machine it runs on is what it is charged at (memory/58).
            instance_type=(quota.SAM3_INSTANCE if endpoint == settings.SAGEMAKER_SAM3_ENDPOINT_NAME
                           else quota.VIDEO_INSTANCE),
        )
        logger.info("pre-annotate task %s invoked -> %s", task_pk, sent.output_uri)
    except Exception as e:
        logger.exception("pre-annotate spawn failed for task %s", task_pk)
        # Guarded likewise: a cancelled task must not be re-marked FAILED.
        PreAnnotationTask.objects.filter(
            pk=task_pk, status=PreAnnotationTask.Status.QUEUED,
        ).update(
            status=PreAnnotationTask.Status.FAILED,
            error_message=str(e)[:1000], completed_at=timezone.now(),
        )
    finally:
        connection.close()


# Past this the async request has expired (SM async: 1h processing + 6h TTL).
_PREANNOT_TIMEOUT_HOURS = 8


def finalize_preannotation_task(task, s3) -> bool:
    """Check one PROCESSING task's output/failure S3 URI. On the result, write
    Annotation rows (protecting human-reviewed frames) and complete; on failure
    or timeout, mark failed. Returns True if the task reached a terminal state.
    Idempotent; safe to call repeatedly from the reconciler."""
    import json as _json
    from datetime import timedelta
    from urllib.parse import urlparse
    from django.utils import timezone
    from botocore.exceptions import ClientError

    from .models import Annotation, PreAnnotationTask

    if not task.output_uri:
        return False
    out = urlparse(task.output_uri)
    try:
        body = s3.get_object(Bucket=out.netloc, Key=out.path.lstrip("/"))["Body"].read()
        result = _json.loads(body)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code", "") not in ("NoSuchKey", "404", "NotFound"):
            logger.warning("pre-annotate poll error task %s: %s", task.pk, e)
            return False
        # No output yet — check for a platform failure, else timeout.
        if task.failure_uri:
            f = urlparse(task.failure_uri)
            try:
                fb = s3.get_object(Bucket=f.netloc, Key=f.path.lstrip("/"))["Body"].read()
                PreAnnotationTask.objects.filter(pk=task.pk).update(
                    status=PreAnnotationTask.Status.FAILED,
                    error_message=f"endpoint failure: {fb.decode('utf-8', 'replace')[:500]}",
                    completed_at=timezone.now())
                return True
            except ClientError:
                pass
        # Stranded on EC2 with no capacity: move it to SageMaker (memory/94).
        from apps.analysis import gpu_transport
        try:
            moved = gpu_transport.fail_over_if_due((task.params or {}).get("gpu"))
        except Exception as fe:  # noqa: BLE001
            logger.warning("pre-annotate failover error task %s: %s", task.pk, fe)
            moved = None
        if moved is not None:
            upd = {"params": {**(task.params or {}), "gpu": moved.record}}
            if moved.output_uri:
                upd.update(output_uri=moved.output_uri, failure_uri=moved.failure_uri)
            PreAnnotationTask.objects.filter(
                pk=task.pk, status=PreAnnotationTask.Status.PROCESSING).update(**upd)
            return False
        age = timezone.now() - (task.started_at or task.created_at)
        if age > timedelta(hours=_PREANNOT_TIMEOUT_HOURS):
            PreAnnotationTask.objects.filter(pk=task.pk).update(
                status=PreAnnotationTask.Status.FAILED,
                error_message="Timed out — no result. Re-run pre-annotation.",
                completed_at=timezone.now())
            return True
        return False

    # Every web process runs this poll: only the one that stamps completed_at
    # first records the result (and charges credits). A stamp left by a crash
    # is released by poll_preannotation_tasks after 10 minutes.
    if not PreAnnotationTask.objects.filter(
            pk=task.pk, status=PreAnnotationTask.Status.PROCESSING,
            completed_at__isnull=True).update(completed_at=timezone.now()):
        return False

    frames = result.get("frames") or []
    width = result.get("video_width", 1280)
    height = result.get("video_height", 720)

    # Suggest-only (editor per-frame pre-annotate): don't touch the DB — the boxes
    # are read straight from this S3 output and shown for the human to Save.
    if (task.params or {}).get("suggest_only"):
        _complete_preannotation(task, result, len(frames))
        return True

    proj_classes = task.project.classes or []
    class_id_by_name = {c: i for i, c in enumerate(proj_classes)}
    target_labels = (task.params or {}).get("target_labels") or proj_classes
    # Merge mode: this run targets only SOME classes (e.g. nest/hotel) — keep the
    # frame's existing boxes of OTHER classes (e.g. reviewed bee) and swap in only
    # the target-class detections. Full-class runs keep the old replace semantics.
    target_set = set(target_labels)
    merge_mode = 0 < len(target_set) < len(proj_classes)

    def _remap(box):
        """Ensure box class_id matches the project's ordering (the detector may
        have used a subset ordering); drop unknown classes."""
        name = box.get("class")
        if name not in class_id_by_name:
            return None
        return {**box, "class_id": class_id_by_name[name]}

    existing_by_frame = {}
    if merge_mode:
        existing_by_frame = {
            a.frame_number: a for a in Annotation.objects.filter(
                project_id=task.project_id, video_id=task.video_id)
        }
    else:
        human_frames = set(
            Annotation.objects.filter(
                project_id=task.project_id, video_id=task.video_id,
                review_source=Annotation.ReviewSource.HUMAN,
            ).values_list("frame_number", flat=True)
        )

    created = 0
    from . import labelers
    class_map = (task.params or {}).get("class_map") or {}
    for fd in frames:
        fn = fd["frame_number"]
        detected = [b for b in (_remap(b) for b in labelers.map_boxes(fd.get("boxes", []), class_map))
                    if b]

        if merge_mode:
            existing = existing_by_frame.get(fn)
            kept = [b for b in (existing.boxes if existing else [])
                    if b.get("class") not in target_set]  # preserve other classes
            new = [b for b in detected if b.get("class") in target_set]
            boxes = kept + new
            if existing:
                # Preserve the frame's review status — we only ADD target boxes,
                # the user's existing (incl. human-reviewed) boxes are untouched.
                fields = {"boxes": boxes}
                if not existing.frame_image_path and fd.get("frame_image_path"):
                    fields["frame_image_path"] = fd["frame_image_path"]
                Annotation.objects.filter(pk=existing.pk).update(**fields)
            else:
                Annotation.objects.create(
                    project_id=task.project_id, video_id=task.video_id, frame_number=fn,
                    boxes=boxes, image_width=width, image_height=height,
                    frame_image_path=fd.get("frame_image_path", ""),
                    reviewed=False, review_source=Annotation.ReviewSource.NONE,
                )
            created += 1
        else:
            if fn in human_frames:
                continue
            Annotation.objects.update_or_create(
                project_id=task.project_id, video_id=task.video_id, frame_number=fn,
                defaults={
                    "boxes": detected,
                    "image_width": width, "image_height": height,
                    "frame_image_path": fd.get("frame_image_path", ""),
                    "reviewed": False,
                    "review_source": Annotation.ReviewSource.NONE,
                    "reviewed_at": None,
                },
            )
            created += 1

    _complete_preannotation(task, result, created)
    logger.info("pre-annotate task %s complete: %d frames written", task.pk, created)
    return True


def _complete_preannotation(task, result, frames_written) -> None:
    """Mark a pre-label run done and charge it at the machine it ran on, per
    frame checked (memory/58)."""
    from django.utils import timezone

    from apps.accounts import quota

    from .models import PreAnnotationTask

    exec_secs = float(result.get("execution_seconds", 0) or 0) or 30
    instance = task.instance_type or quota.prelabel_instance(task.labeler)
    PreAnnotationTask.objects.filter(pk=task.pk).update(
        status=PreAnnotationTask.Status.COMPLETED,
        frames_written=frames_written, completed_at=timezone.now(),
        gpu_seconds=exec_secs, instance_type=instance)
    try:
        quota.charge(task.user_id, "auto_label", exec_secs, instance, "preannotation_task", task.pk,
                     units=int(result.get("total_frames_checked") or len(result.get("frames") or [])),
                     project=task.project_id)
    except Exception as e:
        logger.error("pre-annotate credit charge failed task %s: %s", task.pk, e)


def poll_preannotation_tasks(user=None) -> int:
    """Finalize in-flight pre-annotation tasks. Reusable by the reconciler and a
    page poll. ``user=None`` polls all users. Idempotent; never raises."""
    import boto3
    from botocore.config import Config
    from django.conf import settings

    from .models import PreAnnotationTask
    try:
        qs = PreAnnotationTask.objects.filter(status=PreAnnotationTask.Status.PROCESSING)
        if user is not None:
            qs = qs.filter(user=user)
        # Release claims that never got sent (a crash between claim and invoke)
        # and result-recording stamps a crash left behind.
        from datetime import timedelta
        from django.utils import timezone
        now = timezone.now()
        PreAnnotationTask.objects.filter(
            status=PreAnnotationTask.Status.PROCESSING, output_uri="",
            started_at__lt=now - timedelta(minutes=15),
        ).update(status=PreAnnotationTask.Status.QUEUED, started_at=None)
        PreAnnotationTask.objects.filter(
            status=PreAnnotationTask.Status.PROCESSING, completed_at__lt=now - timedelta(minutes=10),
        ).update(completed_at=None)
        tasks = list(qs.exclude(output_uri="").select_related("project", "video")[:100])
        finalized = 0
        if tasks:
            s3 = boto3.client("s3", region_name=getattr(settings, "AWS_REGION", "us-east-1"),
                              config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}))
            finalized = sum(1 for t in tasks if finalize_preannotation_task(t, s3))
        # Drain QUEUED tasks under a concurrency cap, after finalizing so slots
        # freed this pass refill immediately — same shape as
        # analysis.views._drain_queue. Without it, pre-annotating an N-video
        # project fires N async SageMaker invocations at once, with only the
        # 3-worker spawn pool (which serialises the *invoke*, not the GPU work)
        # as backpressure.
        drain_preannotation_queue()
        return finalized
    except Exception:
        logger.exception("poll_preannotation_tasks failed")
        return 0


def drain_preannotation_queue() -> int:
    """Promote QUEUED pre-annotation tasks while under the concurrency cap."""
    from django.conf import settings
    from django.utils import timezone

    from .models import PreAnnotationTask

    try:
        cap = getattr(settings, "PREANNOTATION_MAX_CONCURRENT", 4)
        in_flight = PreAnnotationTask.objects.filter(
            status=PreAnnotationTask.Status.PROCESSING).count()
        slots = max(0, cap - in_flight)
        if not slots:
            return 0
        spawned = 0
        for task in PreAnnotationTask.objects.filter(
            status=PreAnnotationTask.Status.QUEUED,
        ).order_by("created_at")[:slots]:
            # Claim before spawning: every web process drains, and without the
            # claim two of them could invoke (and pay for) the same task. A
            # claimed task counts as in flight; _spawn_preannotation re-checks
            # it before invoking, so a cancel still wins.
            if not PreAnnotationTask.objects.filter(
                    pk=task.pk, status=PreAnnotationTask.Status.QUEUED).update(
                    status=PreAnnotationTask.Status.PROCESSING, started_at=timezone.now()):
                continue
            spawn_preannotation_async(task.pk)
            spawned += 1
        return spawned
    except Exception:
        logger.exception("drain_preannotation_queue failed")
        return 0


class PreAnnotateView(LoginRequiredMixin, View):
    """Create a durable pre-annotation task for one video and fire it."""

    def post(self, request, pk):
        from django.shortcuts import redirect
        from django.contrib import messages

        # Spends GPU.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        from apps.videos.models import Video
        video = get_object_or_404(project.videos.all(),
                                  pk=request.POST.get("video_id"))

        from apps.accounts import quota
        from . import labelers
        try:
            spec = _labeler_opts(request, project)
            quota.check(request.user, [quota.auto_label_work(
                spec["labeler"], _preannotate_opts(request)[1])])
        except labelers.LabelerError as e:
            messages.error(request, str(e))
            return redirect("annotations:detail", pk=pk)
        except quota.QuotaExceeded as e:
            messages.error(request, e.message)
            return redirect("annotations:detail", pk=pk)
        task = _create_preannotation_task(request, project, video, spec=spec)
        spawn_preannotation_async(task.pk)
        engine = "SAM 3" if task.labeler == "sam3" else "AI"
        messages.info(request, f"Pre-annotating '{video.title}' with {engine}. "
                               "This runs in the background — refresh to see progress.")
        return redirect("annotations:detail", pk=pk)


def _create_preannotation_task(request, project, video, frame_numbers=None, spec=None):
    """Build a PreAnnotationTask row from the request's pre-annotate options."""
    from .models import PreAnnotationTask

    sample_interval, max_frames, confidence = _preannotate_opts(request)
    spec = spec or _labeler_opts(request, project)
    labeler, custom_model_key = spec["labeler"], spec.get("model_key", "")
    class_map = spec.get("class_map") or {}
    # Frame selection is always "every Nth" (uniform). The DINOv2 "diverse"
    # selection was removed — it added embedding GPU work we don't need.
    selection = "uniform"
    nms_iou, max_detections = _sam3_opts(request)
    # Which labels to (re)detect. A strict subset means "add/refresh only these
    # classes" — finalize MERGES them into existing annotations, so other-class
    # boxes (e.g. your reviewed bee boxes) are preserved. Empty/all = every class.
    proj_classes = project.classes or []
    posted = set(request.POST.getlist("target_labels"))
    target_labels = [c for c in proj_classes if c in posted] if posted else list(proj_classes)
    if class_map:  # a YOLO model labels the classes its map lands on
        target_labels = [c for c in proj_classes if c in set(class_map.values())]
    return PreAnnotationTask.objects.create(
        user=request.user, project=project, video=video,
        labeler=labeler, custom_model_key=custom_model_key,
        params={
            "sample_interval": sample_interval, "max_frames": max_frames,
            "confidence": confidence, "selection": selection,
            "nms_iou": nms_iou, "max_detections": max_detections,
            "target_labels": target_labels,
            **({"class_map": class_map} if class_map else {}),
            # Exact sampled frames to label (batch "N of M"); the GPU then
            # labels those frames rather than re-sampling every Nth itself.
            **({"frame_numbers": frame_numbers, "max_frames": len(frame_numbers)}
               if frame_numbers else {}),
        },
    )


class CancelPreAnnotationView(LoginRequiredMixin, View):
    """Cancel in-flight pre-annotation. POST task_id to cancel one, or nothing to
    cancel all active tasks for the project. Marks tasks CANCELLED so the
    reconciler (which only polls QUEUED/PROCESSING) stops finalizing them.
    Tasks not yet sent to the GPU are truly skipped (the spawn worker re-checks
    status before invoking); invocations already sent can't be recalled — they
    finish in the background and their result is discarded, same as cancelling
    a run on the Processing page."""

    def post(self, request, pk):
        from django.shortcuts import redirect
        from django.contrib import messages
        from django.utils import timezone

        from .models import PreAnnotationTask

        # Cancelling other people's GPU work.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        active = PreAnnotationTask.objects.filter(
            project=project, user=request.user,
            status__in=[PreAnnotationTask.Status.QUEUED, PreAnnotationTask.Status.PROCESSING],
        )
        task_id = request.POST.get("task_id")
        if task_id:
            active = active.filter(pk=task_id)
        n = active.update(status=PreAnnotationTask.Status.CANCELLED,
                          error_message="Cancelled by user.", completed_at=timezone.now())
        messages.info(request, f"Cancelled {n} pre-annotation task(s)." if n
                      else "No active pre-annotation to cancel.")
        return redirect("annotations:detail", pk=pk)


class FrameImageView(LoginRequiredMixin, View):
    """Return a JPG image of a specific video frame.

    First tries to serve a pre-saved frame from S3 (uploaded during
    pre-annotation). Falls back to extracting from the video if needed.
    """

    def get(self, request, pk):
        video_id = request.GET.get("video")
        frame_number = int(request.GET.get("frame", 0))
        draw_boxes = request.GET.get("boxes", "false") == "true"

        # This is the hinge. Check ownership and shares silently do not work —
        # a collaborator sees an empty editor. Check nothing and every project's
        # frames leak. The rule is: the project must be readable by this user,
        # and the clip must be in it.
        project = get_object_or_404(AnnotationProject.accessible(request.user), pk=pk)
        video = get_object_or_404(project.videos.all(), pk=video_id)

        try:
            ann = Annotation.objects.get(project=project, video=video,
                                         frame_number=frame_number)
        except Annotation.DoesNotExist:
            ann = None

        # Prefer the pre-saved JPEG, but FALL BACK to extracting from the video
        # when that object is missing/broken — otherwise a stale frame_image_path
        # renders permanently blank even though the video is available.
        if ann and ann.frame_image_path:
            resp = self._serve_from_storage(ann.frame_image_path, ann if draw_boxes else None)
            if resp is not None:
                return resp
            logger.warning("FrameImageView: saved frame %s missing — extracting from video",
                           ann.frame_image_path)

        return self._extract_from_video(video, frame_number)

    def _serve_from_storage(self, blob_path, ann_for_boxes=None):
        """Serve a pre-saved JPEG frame from the processed S3 bucket.
        Returns None (not a 404) on failure so the caller can fall back."""
        try:
            import io
            from config.storage import get_s3_client

            buf = io.BytesIO()
            get_s3_client().download_to_stream("processed", blob_path, buf)
            data = buf.getvalue()
            if not data:
                return None

            if ann_for_boxes and ann_for_boxes.boxes:
                import cv2
                import numpy as np
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                colors = [(0, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255), (255, 0, 255)]
                for box in ann_for_boxes.boxes:
                    x, y, w, h = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
                    color = colors[box.get("class_id", 0) % len(colors)]
                    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                    label = box.get("class", "")
                    cv2.putText(img, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                _, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                data = encoded.tobytes()

            response = HttpResponse(data, content_type="image/jpeg")
            response["Cache-Control"] = "public, max-age=3600"
            return response
        except Exception as e:
            logger.warning("FrameImageView S3 miss for %s: %s", blob_path, e)
            return None  # let the caller fall back to video extraction

    def _extract_from_video(self, video, frame_number):
        """Fallback: download video and extract frame (slow)."""
        blob_path = video.storage_key
        if not blob_path or blob_path.startswith("s3://"):
            return HttpResponse(status=404)

        try:
            import cv2
            import tempfile
            import os
            from config.storage import get_s3_client

            tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            tmp.close()
            get_s3_client().download_file("raw-videos", blob_path, tmp.name)

            cap = cv2.VideoCapture(tmp.name)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            cap.release()
            os.unlink(tmp.name)

            if not ret:
                return HttpResponse(status=404)

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return HttpResponse(buf.tobytes(), content_type="image/jpeg")
        except Exception as e:
            logger.error("FrameImageView extract error: %s", e, exc_info=True)
            return HttpResponse(status=500)


class ExportProjectView(LoginRequiredMixin, View):
    """Export YOLO dataset with images extracted from videos."""

    def get(self, request, pk):
        # A viewer may export: the dataset is what sharing is for.
        project = get_object_or_404(
            AnnotationProject.accessible(request.user), pk=pk)
        # Same rule as the training payload: un-annotated sampled frames are
        # navigation placeholders, not labelled data.
        annotations = (project.annotations.exclude(sampled_only=True)
                       .select_related("video").order_by("video", "frame_number"))
        # ?reviewed=1: only frames a person checked, for scoring a detector
        # on a test project (scripts/score_detector.py, memory/57).
        if request.GET.get("reviewed") == "1":
            annotations = annotations.filter(reviewed=True)

        if not annotations.exists():
            from django.contrib import messages
            messages.warning(request, "No annotations to export.")
            return HttpResponse(status=302, headers={"Location": f"/annotations/{pk}/"})

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            # Write data.yaml
            class_lines = "\n".join(
                f"  {i}: {cls}" for i, cls in enumerate(project.classes)
            )
            data_yaml = (
                f"path: .\n"
                f"train: images/train\n"
                f"val: images/val\n"
                f"nc: {len(project.classes)}\n"
                f"names:\n{class_lines}\n"
            )
            zf.writestr("data.yaml", data_yaml)

            from config.storage import get_s3_client
            s3 = get_s3_client()
            video_cache = {}  # video_pk -> (cv2.VideoCapture, tmp_path)

            # Deterministic split matching the training container's (sorted tail
            # → val). val_percent from ?val_percent= (default 20, = the training
            # job default) so "what you export" == "what training splits".
            try:
                val_percent = int(request.GET.get("val_percent", 20))
            except (TypeError, ValueError):
                val_percent = 20
            val_percent = max(0, min(90, val_percent))
            ann_list = list(annotations)
            split_idx = len(ann_list) - max(1, len(ann_list) * val_percent // 100) if ann_list else 0

            for i, ann in enumerate(ann_list):
                split = "val" if i >= split_idx else "train"
                base_name = f"{ann.video.title}_f{ann.frame_number:06d}"
                zf.writestr(f"labels/{split}/{base_name}.txt", ann.to_yolo_format())

                # Prefer the pre-saved frame JPEG (processed bucket) — the
                # tracker/pre-annotator already extracted it. Re-extract from
                # video only as a fallback.
                img_bytes = None
                if ann.frame_image_path:
                    try:
                        # `io` is imported at module level. Re-importing it here
                        # made the name local to this whole method, so the
                        # io.BytesIO() forty lines above raised UnboundLocalError
                        # and export failed for everyone, every time.
                        b = io.BytesIO()
                        s3.download_to_stream("processed", ann.frame_image_path, b)
                        img_bytes = b.getvalue()
                    except Exception as e:
                        logger.warning("export: saved frame %s missing (%s) — re-extracting",
                                       ann.frame_image_path, e)
                if img_bytes is None:
                    try:
                        if ann.video.pk not in video_cache:
                            blob_path = ann.video.storage_key
                            if blob_path and not blob_path.startswith("s3://"):
                                import tempfile, cv2
                                tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
                                tmp.close()
                                s3.download_file("raw-videos", blob_path, tmp.name)
                                video_cache[ann.video.pk] = (cv2.VideoCapture(tmp.name), tmp.name)
                        if ann.video.pk in video_cache:
                            import cv2
                            cap, _ = video_cache[ann.video.pk]
                            cap.set(cv2.CAP_PROP_POS_FRAMES, ann.frame_number)
                            ret, frame = cap.read()
                            if ret:
                                _, img_buf = cv2.imencode(".jpg", frame)
                                img_bytes = img_buf.tobytes()
                    except Exception as e:
                        logger.error("Failed to extract frame %d from video %s: %s",
                                     ann.frame_number, ann.video.pk, e)
                if img_bytes is not None:
                    zf.writestr(f"images/{split}/{base_name}.jpg", img_bytes)

            # Cleanup video captures
            for cap, tmp_path in video_cache.values():
                cap.release()
                import os
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

        buf.seek(0)
        response = HttpResponse(buf.read(), content_type="application/zip")
        response["Content-Disposition"] = (
            f'attachment; filename="{project.name}_yolo_dataset.zip"'
        )
        return response


class SampleFramesView(LoginRequiredMixin, View):
    """Sample frames from the project's videos so they can be annotated.

    With SAMPLING_BACKEND=sagemaker the clips go to the GPU, which samples and
    pre-labels them in one pass (sampling_remote.py); otherwise they are
    sampled in the web process by motion or even spacing.
    """

    def post(self, request, pk):
        from django.contrib import messages
        from django.shortcuts import redirect

        from . import sampling
        from .models import FrameSamplingTask

        # Decodes every clip; a labeller must not start it.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        videos = project.videos.all()
        video_ids = request.POST.getlist("video_ids") or (
            [request.POST["video_id"]] if request.POST.get("video_id") else []
        )
        if video_ids:
            videos = videos.filter(pk__in=video_ids)
        videos = list(videos.select_related("site", "device"))
        if not videos:
            messages.warning(request, "No videos selected to sample.")
            return redirect("annotations:detail", pk=pk)

        # The sampling panel's fields carry an "s_" prefix: the same form also
        # feeds Auto-label, which reads its own sample_interval/max_frames.
        # Unprefixed keys still work for other callers (the editor, the API).
        def _field(key):
            v = request.POST.get("s_" + key)
            return v if v is not None else request.POST.get(key)
        from . import labelers, leftout, sampling_remote
        if sampling_remote.enabled():
            # GPU: sample and pre-label in one pass, by SAM 3 for the ticked
            # classes or by the picked YOLO model through its class map.
            try:
                spec = labelers.from_post(request.POST, request.user, project)
            except labelers.LabelerError as e:
                messages.warning(request, str(e))
                return redirect("annotations:detail", pk=pk)
            picked = [c for c in request.POST.getlist("s_classes") if c in (project.classes or [])]
            if not picked and spec["labeler"] == labelers.SAM3:
                messages.warning(request, "Pick at least one class to find and pre-label.")
                return redirect("annotations:detail", pk=pk)
            params = sampling_remote.params_for(
                picked, max_frames=_field("max_frames") or 20,
                min_gap_s=_field("min_gap_s") or 0.5, roi=_field("roi") or "device",
                replace=str(_field("replace") or "1").lower() not in ("0", "false", "off"),
                labeler=spec)
        else:
            params = sampling.clamp_params({
                key: _field(key)
                for key in ("method", "sample_interval", "max_frames", "min_gap_s", "roi", "replace")
                if _field(key) is not None
            })
        videos, left_out, empty = leftout.split_for_sampling(project, videos)
        skipped = leftout.skipped_note(left_out, empty)
        if params.get("roi") == "device":
            _warn_no_roi(request, sampling_remote.without_roi(videos))
        if not videos:
            messages.warning(request, "Nothing to sample." + skipped)
            return redirect("annotations:detail", pk=pk)
        # What each clip is sampled as (memory/87): one task, or a big sample
        # cut into pieces. "In total" shares the frames out across the clips.
        plans = {v.pk: [params] for v in videos}
        if params["method"] == sampling_remote.METHOD:
            if (_field("frames_mode") or "") == "total":
                try:
                    total = max(1, int(float(_field("total_frames") or 0)))
                except (TypeError, ValueError):
                    total = 1
                params["max_frames"] = sampling_remote.per_clip(
                    min(total, sampling_remote.MAX_FRAMES_PER_CLIP * len(videos)),
                    videos, params["min_gap_s"])
            plans = {v.pk: sampling_remote.plan(v, params) for v in videos}
            from apps.accounts import quota
            work = sum(sampling_remote.units(t) for ts in plans.values() for t in ts)
            try:
                quota.check(request.user, [quota.sampling_work(work)])
            except quota.QuotaExceeded as e:
                messages.error(request, e.message)
                return redirect("annotations:detail", pk=pk)
        # Re-sampling a clip supersedes whatever was still queued for it.
        sampling_remote.supersede(project, [v.pk for v in videos])
        tasks = [FrameSamplingTask.objects.create(
            user=request.user, project=project, video=video, params=task_params,
        ) for video in videos for task_params in plans[video.pk]]
        sampling_remote.start(tasks)

        if params["method"] == sampling_remote.METHOD:
            per_video = [sum(t["max_frames"] for t in ts) for ts in plans.values()]
            pieces = sum(len(ts) for ts in plans.values() if len(ts) > 1)
            messages.info(
                request,
                f"Queued {len(videos)} clip(s) on the GPU to find and pre-label up to "
                f"{sum(per_video):,} frames ({max(per_video):,} at most from one clip) with "
                f"{sampling_remote.labeler_note(params)}."
                + (f" Long clips are scanned whole, in {pieces} pieces." if pieces else "")
                + " The first batch may wait several minutes for the GPU to start." + skipped)
        else:
            how = (f"the {params['max_frames']} most active frame(s), at least "
                   f"{params['min_gap_s']:g}s apart,"
                   if params["method"] == "motion" else
                   f"up to {params['max_frames']} frame(s), every {params['sample_interval']} frames,")
            messages.info(
                request,
                f"Sampling {how} from {len(videos)} video(s) on the server. "
                "Refresh to see them appear." + skipped,
            )
        return redirect("annotations:detail", pk=pk)


class CancelSamplingView(LoginRequiredMixin, View):
    """Cancel this project's queued/running frame-sampling tasks."""

    def post(self, request, pk):
        from django.contrib import messages
        from django.shortcuts import redirect
        from django.utils import timezone

        from .models import FrameSamplingTask

        # Cancelling other people's work.
        project = get_object_or_404(
            AnnotationProject.manageable(request.user), pk=pk)
        cancelled = FrameSamplingTask.objects.filter(
            project=project,
            status__in=[FrameSamplingTask.Status.QUEUED,
                        FrameSamplingTask.Status.PROCESSING],
        ).update(status=FrameSamplingTask.Status.CANCELLED,
                 completed_at=timezone.now())
        messages.info(request, f"Cancelled {cancelled} sampling task(s).")
        return redirect("annotations:detail", pk=pk)
