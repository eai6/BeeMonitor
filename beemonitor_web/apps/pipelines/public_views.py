"""A batch's results for anyone holding its share link (memory/47).

No login. Every view starts from the token, and every clip, job or table it
serves is checked against that batch's runs, so the link reaches nothing else.
What is left out is deliberate: re-running, GPU time, error text, links into
the signed-in app, and site and location unless the owner shared them.
"""
from __future__ import annotations

from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET

from . import aggregate, sharing
from .models import PipelineRun


def _no_index(response):
    response["X-Robots-Tag"] = "noindex, nofollow"
    # The token is in the URL; keep it out of Referer headers to S3 and CDNs.
    response["Referrer-Policy"] = "no-referrer"
    return response


def _share_or_off(request, token):
    share = sharing.share_for_token(token)
    runs = sharing.shared_runs(share) if share else []
    if not runs:
        return None, None, _no_index(render(request, "pipelines/share_off.html", status=404))
    return share, runs, None


def _shared_or_404(token, ids_only=False):
    """The share and its runs. ``ids_only``: just which clips and jobs are in
    it (pk, steps, gpu_job_id), for the per-file requests a page makes one per
    row (memory/76)."""
    share = sharing.share_for_token(token)
    if share is None:
        raise Http404("This link isn't shared.")
    if ids_only:
        runs = list(PipelineRun.objects.filter(batch_id=share.batch_id, user=share.created_by)
                    .only("pk", "steps", "gpu_job_id"))
    else:
        runs = sharing.shared_runs(share)
    if not runs:
        raise Http404("This link isn't shared.")
    return share, runs


@require_GET
def public_batch(request, token):
    """The batch page, read-only (memory/89): its Outcome card, clip rows and
    downloads, from the same functions, less what memory/47 leaves out."""
    share, runs, off = _share_or_off(request, token)
    if off:
        return off

    from . import batches, batchstats, listing, tube_views
    from .registry import pipeline_input_kind

    pipeline = runs[0].pipeline
    photos = pipeline_input_kind(runs[0].steps) == "photo"
    actions = batches.review_actions(share.batch_id)
    counted = None if len(actions) == len(batches.ACTIONS) else actions
    rows = aggregate.batch_rows(runs, counted)
    if photos:
        for row in rows:
            row["photo"] = aggregate.photo_counts(row["run"])
    # Each clip's tube layout, from its listing (as the batch page reads it).
    layouts = {r["run"].pk: r.get("layout") for r in listing.rows(
        PipelineRun.objects.filter(batch_id=share.batch_id, user=share.created_by))}
    for row in rows:
        row["layout"] = row.get("layout") or layouts.get(row["run"].pk)
        row["attrs"] = public_row_attrs(row, photos, share.show_locations)
    stats = batchstats.totals(runs, rows, share.batch_id, pipeline, counted, photos,
                              can_share=False)
    tubes = None if photos else tube_views.summary(rows)
    if tubes and not share.show_locations:
        tubes["sites"] = {}

    whens = [r["when"] for r in rows if r["when"]]
    outcome = aggregate.batch_summary(rows)
    sharing.record_view(share)
    return _no_index(render(request, "pipelines/batch_public.html", {
        "share": share,
        "token": token,
        "pipeline": pipeline,
        "batch_name": batches.title(share.batch_id, pipeline),
        "rows": rows,
        "outcome": outcome,
        "references": stats.get("references") or {"count": 0, "source": "none", "unplaceable": 0},
        "tube_summary": tubes,
        "devices": aggregate.batch_devices(rows),
        "batch_days": aggregate.batch_days(rows),
        "downloads": stats.get("downloads") or [],
        "photos": photos,
        "first_when": min(whens) if whens else None,
        "last_when": max(whens) if whens else None,
        "running": outcome["running"],
    }))


def public_row_attrs(row, photos, show_locations):
    """``aggregate.row_attrs`` for the share page: what the clip filter needs,
    less the clip's file name, error text, reviewers' names and, unless the
    owner shared locations, its site."""
    attrs = aggregate.row_attrs(row, photos)
    for key in ("by", "pick", "run", "video"):
        attrs.pop(key, None)
    if attrs["status"] == "cancelled":
        attrs["status"] = "failed"          # "Didn't finish" on the share page
    device = row["video"].device if row["video"] else None
    when = row["when"]
    if when is not None:
        from django.utils import timezone

        when = timezone.localtime(when) if timezone.is_aware(when) else when
    site = row["site"] if show_locations else ""
    attrs["text"] = " ".join(filter(None, [
        site, device.name if device else "",
        f"{when.day} {when:%b %Y %H:%M}" if when else ""]))
    if not show_locations:
        attrs.pop("site", None)
    return attrs


@require_GET
def public_csv(request, token, kind):
    share, runs = _shared_or_404(token)
    try:
        filename, fieldnames, rows = sharing.batch_csv(runs, share.batch_id, kind)
    except KeyError:
        raise Http404("Unknown table.")
    except sharing.EmptyExport as e:
        return _no_index(HttpResponse(str(e), status=404, content_type="text/plain"))
    if not share.show_locations:
        fieldnames = sharing.without_locations(fieldnames)
    from .views import _csv_response
    return _no_index(_csv_response(filename, fieldnames, rows))


def _shared_video(token, video_pk):
    from apps.videos.models import Video

    share, runs = _shared_or_404(token, ids_only=True)
    if not share.show_videos:
        raise Http404("Videos aren't shared on this link.")
    if video_pk not in {aggregate.run_video_id(r) for r in runs}:
        raise Http404("Not in this batch.")
    return get_object_or_404(Video.everything, pk=video_pk)


@require_GET
def public_video(request, token, video_pk):
    from apps.videos.views import stream_redirect

    return _no_index(stream_redirect(_shared_video(token, video_pk),
                                     sharing.PUBLIC_MEDIA_HOURS))


@require_GET
def public_thumbnail(request, token, video_pk):
    from apps.videos.views import thumbnail_redirect

    return _no_index(thumbnail_redirect(_shared_video(token, video_pk),
                                        sharing.PUBLIC_MEDIA_HOURS))


@require_GET
def public_overlay(request, token, job_pk):
    from apps.analysis.models import Job
    from apps.analysis.views import overlay_response

    share, runs = _shared_or_404(token, ids_only=True)
    if not share.show_videos:
        raise Http404("Videos aren't shared on this link.")
    if job_pk not in {r.gpu_job_id for r in runs}:
        raise Http404("Not in this batch.")
    job = get_object_or_404(Job.objects.select_related("video"), pk=job_pk)
    return _no_index(overlay_response(request, job, cache_control="private, max-age=600"))


def _shared_clip(token, job_pk):
    """``(share, run, job)`` for a clip of the shared batch, or 404."""
    from apps.analysis.models import Job

    share, runs = _shared_or_404(token, ids_only=True)
    run = next((r for r in runs if r.gpu_job_id == job_pk), None)
    if run is None:
        raise Http404("Not in this batch.")
    job = get_object_or_404(Job.objects.select_related("video", "video__device"), pk=job_pk)
    return share, run, job


@require_GET
def public_clip(request, token, job_pk):
    """A shared clip's page: the signed-in clip page, read-only (memory/89)."""
    from apps.analysis.views import results_context

    share, run, job = _shared_clip(token, job_pk)
    ctx = results_context(request, job, str(run.pk), {}, share=share)
    ctx.update({"share": share, "token": token})
    return _no_index(render(request, "analysis/results.html", ctx))


@require_GET
def public_clip_csv(request, token, job_pk, kind):
    from apps.analysis.views import CLIP_CSV_KINDS, clip_csv_response

    if kind not in CLIP_CSV_KINDS:
        raise Http404("Unknown table.")
    share, run, job = _shared_clip(token, job_pk)
    return _no_index(clip_csv_response(job, kind, str(run.pk),
                                       drop_locations=not share.show_locations))
