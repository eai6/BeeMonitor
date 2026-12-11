"""The numbers behind /platform/: per-user totals and platform-wide ones.

Every credit and GPU-hour comes from UsageEvent; storage, clips and units from
their own tables. Per-user columns are subqueries, not joins, so summing one
table never multiplies by the rows of another.
"""

from datetime import timedelta
from decimal import Decimal

from django.contrib.auth import get_user_model
from django.db.models import (Count, DecimalField, F, FloatField, IntegerField, OuterRef, Q,
                              Subquery, Sum, Value)
from django.db.models.functions import Coalesce
from django.utils import timezone

from apps.accounts import quota
from apps.accounts.models import LoginEvent, UsageEvent, UserProfile
from apps.analysis.models import Job
from apps.devices.models import Device
from apps.videos.models import Video

User = get_user_model()

ACTIVE_DAYS = 30


def month_start():
    return timezone.localdate().replace(day=1)


def _sub(model_qs, user_field, expr, output):
    """One number per user from another table, as a correlated subquery."""
    return Coalesce(Subquery(
        model_qs.filter(**{user_field: OuterRef("pk")}).order_by()
        .values(user_field).annotate(v=expr).values("v")[:1],
        output_field=output), Value(0), output_field=output)


def _in(qs, start, end, field="created_at"):
    """Rows of ``qs`` dated from ``start`` to ``end`` (local dates, inclusive)."""
    qs = qs.filter(**{f"{field}__date__gte": start})
    return qs.filter(**{f"{field}__date__lte": end}) if end else qs


def users_with_totals(start=None, end=None):
    """Users with their credits and GPU cost from ``start`` to ``end`` (local
    dates, inclusive; this month so far when not given) and their lifetime,
    storage, clip and unit totals."""
    start = start or month_start()
    dec = DecimalField(max_digits=14, decimal_places=4)
    period = _in(UsageEvent.objects.all(), start, end)
    return (User.objects.select_related("profile").annotate(
        period_credits=_sub(period, "user", Sum("credits"), dec),
        period_cost=_sub(period, "user", Sum("cost_usd"), dec),
        life_seconds=_sub(UsageEvent.objects.all(), "user", Sum("gpu_seconds"), FloatField()),
        # Bytes in our buckets; clips kept in a user's own bucket don't count.
        storage_bytes=_sub(Video.everything.exclude(storage_key__startswith="s3://"), "user",
                           Sum("file_size_bytes"), IntegerField()),
        clips=_sub(Video.objects.all(), "user", Count("id"), IntegerField()),
        units=_sub(Device.objects.all(), "owner", Count("id"), IntegerField()),
        last_seen=F("profile__last_seen_at"),
    ))


def tier_label(user) -> str:
    if user.is_superuser:
        return "Super admin"
    profile = getattr(user, "profile", None)
    if profile is None:
        return "Standard"
    label = profile.get_tier_display()
    if profile.tier_expires_at:
        label += f" · to {profile.tier_expires_at:%b %Y}"
    return label


def status(user, active_ids=None):
    """(label, tone) for the users table: what needs a look first. Active =
    a monthly active user (``active_user_ids`` over the last 30 days)."""
    if not user.is_active:
        return "Suspended", "off"
    if not quota.is_unlimited(user) and quota.available(user) <= 0:
        return "Out of credits", "warn"
    if active_ids is None:
        active_ids = monthly_active_ids()
    if user.pk not in active_ids:
        return "Inactive", "off"
    return "Active", "ok"


def active_user_ids(since, until):
    """The people who did something in BeeMonitor from ``since`` up to
    ``until`` (aware datetimes): launched a run or an Update, reviewed events,
    interactions, trips or clips, labelled frames, or started sampling,
    pre-labelling or training. A sign-in, a page view or a unit uploading on
    its own is not activity, nor is a run a unit's schedule launched."""
    from apps.annotations.models import Annotation, FrameSamplingTask, PreAnnotationTask
    from apps.pipelines.models import (AddedEvent, AddedInteraction, ClipReview, EventReview,
                                       InteractionReview, PipelineRun, TripReview)
    from apps.training.models import TrainingJob

    def between(qs, field):
        return qs.filter(**{f"{field}__gte": since, f"{field}__lt": until})

    ids = set(between(PipelineRun.objects.filter(scheduled=False), "started_at")
              .values_list("user_id", flat=True).distinct())
    # Analyses started from the analysis form or the API have a job and no
    # run; a scheduled run's job is the unit's doing, not a person's.
    scheduled_jobs = (PipelineRun.objects.filter(scheduled=True).exclude(gpu_job_id=None)
                      .values("gpu_job_id"))
    ids |= set(between(Job.objects.exclude(pk__in=scheduled_jobs), "created_at")
               .values_list("user_id", flat=True).distinct())
    for model in (EventReview, TripReview, InteractionReview):
        ids |= set(between(model.objects.all(), "updated_at").values_list("user_id", flat=True).distinct())
    for model in (ClipReview, AddedEvent, AddedInteraction, PreAnnotationTask,
                  FrameSamplingTask, TrainingJob):
        ids |= set(between(model.objects.all(), "created_at").values_list("user_id", flat=True).distinct())
    ids |= set(between(Annotation.objects.exclude(reviewed_by=None), "reviewed_at")
               .values_list("reviewed_by_id", flat=True).distinct())
    ids.discard(None)
    return ids


def monthly_active_ids(now=None):
    """Monthly active users: anyone active in the last ``ACTIVE_DAYS`` days."""
    now = now or timezone.now()
    return active_user_ids(now - timedelta(days=ACTIVE_DAYS), now)


def _beat_between(device_id, since, until):
    """Whether a unit sent a heartbeat in the window. Asked one unit at a
    time: the (device, minute) index answers it at once, where a scan of every
    unit's minutes would read millions of rows."""
    from apps.devices.models import DeviceHealthSample

    return DeviceHealthSample.objects.filter(device_id=device_id, minute__gte=since,
                                             minute__lt=until).exists()


def _candidates(since):
    """Units that could have reported since ``since``: seen at or after it."""
    return list(Device.objects.filter(last_seen_at__gte=since)
                .values_list("pk", "owner__profile__tier"))


def units_reporting(since, until):
    """The units that sent a heartbeat or uploaded a clip from ``since`` up to
    ``until`` (aware datetimes)."""
    ids = set(Video.everything.filter(uploaded_at__gte=since, uploaded_at__lt=until)
              .exclude(device=None).values_list("device_id", flat=True).distinct())
    ids |= {pk for pk, _ in _candidates(since)
            if pk not in ids and _beat_between(pk, since, until)}
    return ids


def unit_rows(period, starts):
    """Units reporting per bar, split by their owner's tier: each unit once a bar."""
    from datetime import datetime, time

    from django.db.models.functions import TruncDay, TruncMonth, TruncWeek

    from apps.accounts import charts

    trunc = {"day": TruncDay, "week": TruncWeek, "month": TruncMonth}[period.unit]
    tiers = {}
    uploads = (Video.everything.exclude(device=None)
               .filter(uploaded_at__gte=period.since, uploaded_at__lt=period.until)
               .annotate(p=trunc("uploaded_at"))
               .values_list("p", "device_id", "device__owner__profile__tier").distinct())
    for p, device_id, tier in uploads:
        tiers[(charts.bucket_of(p.date(), period.unit), device_id)] = tier or ""
    edges = [timezone.make_aware(datetime.combine(d, time.min)) for d in starts]
    edges.append(period.until)
    for pk, tier in _candidates(period.since):
        for bar, since, until in zip(starts, edges, edges[1:]):
            if (bar, pk) not in tiers and _beat_between(pk, max(since, period.since), until):
                tiers[(bar, pk)] = tier or ""
    return charts.series_rows([(bar, tier, 1.0) for (bar, _), tier in tiers.items()], starts)


def footage(start, end, user=None):
    """Footage analysed from ``start`` to ``end`` (local dates, inclusive),
    each clip once however often it was analysed: a re-extract adds no hours.

    Read from the analysis charges, which name their job; the job names the
    clip and the clip its length. Returns ``{"seconds", "clips", "by_user":
    {user_id: seconds}, "points": [(local date, tier, video_id, seconds)]}``,
    the points for the chart (each clip once per bar).
    """
    charges = UsageEvent.objects.filter(kind="analysis", source_type="job")
    if user is not None:
        charges = charges.filter(user=user)
    events = list(_in(charges, start, end)
                  .values_list("created_at", "user_id", "user__profile__tier", "source_id"))
    job_ids = {int(e[3]) for e in events if str(e[3]).isdigit()}
    jobs = {pk: (vid, float(secs or 0)) for pk, vid, secs in
            Job.objects.filter(pk__in=job_ids).values_list("pk", "video_id", "video__duration_seconds")}
    clips, by_user, points = {}, {}, []
    seen_by_user = set()
    for at, uid, tier, src in events:
        job = jobs.get(int(src)) if str(src).isdigit() else None
        if job is None or job[0] is None:
            continue
        vid, secs = job
        clips[vid] = secs
        if (uid, vid) not in seen_by_user:
            seen_by_user.add((uid, vid))
            by_user[uid] = by_user.get(uid, 0.0) + secs
        points.append((timezone.localtime(at).date(), tier or "", vid, secs))
    return {"seconds": sum(clips.values()), "clips": len(clips), "by_user": by_user,
            "points": points}


def footage_rows(points, starts, unit):
    """Hours analysed per bar and tier, each clip once per bar."""
    from apps.accounts import charts

    seen, out = set(), []
    for day, tier, vid, secs in points:
        bar = charts.bucket_of(day, unit)
        if (bar, vid) in seen:
            continue
        seen.add((bar, vid))
        out.append((bar, tier, secs / 3600))
    return charts.series_rows(out, starts)


def _change(now, before):
    """"+12%" against the period before; None when there is nothing to compare."""
    now, before = float(now or 0), float(before or 0)
    if before <= 0:
        return None
    pct = (now - before) / before * 100
    return f"{pct:+.0f}%"


def period_totals(period):
    """Credits, cost, GPU-hours, hours analysed, by kind, new users and
    monthly active users over ``period`` (a ``period.Period``), with credits,
    cost and hours analysed against the same number of days just before."""
    events = _in(UsageEvent.objects.all(), period.start, period.end)
    agg = events.aggregate(cr=Sum("credits"), cost=Sum("cost_usd"), secs=Sum("gpu_seconds"))
    prev = period.previous()
    before = _in(UsageEvent.objects.all(), prev.start, prev.end).aggregate(
        cr=Sum("credits"), cost=Sum("cost_usd"))
    feet = footage(period.start, period.end)
    feet_before = footage(prev.start, prev.end)["seconds"]
    by_kind = [
        {"kind": UsageEvent.Kind(r["kind"]).label if r["kind"] in UsageEvent.Kind.values else r["kind"],
         "credits": r["cr"] or Decimal(0), "hours": (r["secs"] or 0) / 3600,
         "footage_hours": feet["seconds"] / 3600 if r["kind"] == "analysis" else None}
        for r in events.values("kind").annotate(cr=Sum("credits"), secs=Sum("gpu_seconds"))
        .order_by("-cr")
    ]
    now = timezone.now()
    mau = []
    for first, last in period.months():
        since = timezone.make_aware(timezone.datetime.combine(first, timezone.datetime.min.time()))
        until = min(now, timezone.make_aware(timezone.datetime.combine(
            last + timedelta(days=1), timezone.datetime.min.time())))
        mau.append({"month": first, "n": len(active_user_ids(since, until)),
                    "units": len(units_reporting(since, until)),
                    "to_date": last >= timezone.localdate()})
    return {
        "credits": agg["cr"] or Decimal(0),
        "cost": agg["cost"] or Decimal(0),
        "gpu_hours": (agg["secs"] or 0) / 3600,
        "footage_hours": feet["seconds"] / 3600,
        "footage_clips": feet["clips"],
        "footage": feet,
        "credits_change": _change(agg["cr"], before["cr"]),
        "cost_change": _change(agg["cost"], before["cost"]),
        "footage_change": _change(feet["seconds"], feet_before),
        "previous_days": prev.days,
        "by_kind": by_kind,
        "new_users": User.objects.filter(date_joined__gte=period.since,
                                         date_joined__lt=period.until).count(),
        "new_units": Device.objects.filter(created_at__gte=period.since,
                                           created_at__lt=period.until).count(),
        "mau": mau,
    }


def overview():
    """What the overview shows whatever the period: who there is, who is
    active, storage, tiers and requests."""
    now = timezone.now()
    week_ago = now - timedelta(days=7)
    tiers = dict(UserProfile.objects.filter(user__is_superuser=False)
                 .values_list("tier").annotate(n=Count("id")))
    storage = (Video.everything.exclude(storage_key__startswith="s3://")
               .aggregate(b=Sum("file_size_bytes"))["b"] or 0)
    return {
        "users": User.objects.count(),
        "new_this_week": User.objects.filter(date_joined__gte=week_ago).count(),
        "mau": len(monthly_active_ids(now)),
        # Activated: enrolled and has reported at least once.
        "units": Device.objects.filter(is_active=True).exclude(last_seen_at=None).count(),
        "units_30d": len(units_reporting(now - timedelta(days=30), now)),
        "units_7d": len(units_reporting(week_ago, now)),
        "wau": len(active_user_ids(week_ago, now)),
        "storage_bytes": storage,
        "tiers": [{"label": UserProfile.Tier(t).label, "n": n} for t, n in sorted(tiers.items())],
        "superusers": User.objects.filter(is_superuser=True).count(),
        "out_of_credits": UserProfile.objects.filter(
            tier=UserProfile.Tier.STANDARD, granted_gpu_credits__lte=0, user__is_superuser=False).count(),
        "expiring_soon": UserProfile.objects.filter(
            tier_expires_at__gte=now, tier_expires_at__lte=now + timedelta(days=30)).count(),
        "failed_logins_7d": LoginEvent.objects.filter(success=False, created_at__gte=week_ago).count(),
    }
