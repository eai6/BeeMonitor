"""/platform/: only superusers see it, and every change to an account is audited.

memory/50 §8. The pages render with real data; the actions change what the
credit gate (apps/accounts/quota.py) reads; suspension really locks the account.
"""

from datetime import timedelta
from decimal import Decimal

from django.contrib.auth import get_user_model
from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from apps.accounts import quota
from apps.accounts.models import (AdminAction, APIKey, Coupon, LoginEvent, UsageEvent,
                                  UserProfile)

User = get_user_model()
PAGES = ["platform_admin:overview", "platform_admin:users", "platform_admin:codes",
         "platform_admin:activity"]


def usage(user, credits, kind="analysis", source="1"):
    """Charge ``credits`` of T4 time the way finished work is charged."""
    return quota.charge(user, kind, float(credits) * 3600, quota.VIDEO_INSTANCE, "job", source,
                        units=600)


class AccessTests(TestCase):
    def setUp(self):
        self.member = User.objects.create_user("member", password="pw-12345678")
        self.staff = User.objects.create_user("staffer", password="pw-12345678", is_staff=True)

    def test_signed_out_people_are_sent_to_sign_in(self):
        for name in PAGES:
            r = self.client.get(reverse(name))
            self.assertEqual(r.status_code, 302, name)
            self.assertIn("/accounts/login/", r["Location"])

    def test_members_and_staff_get_not_found_everywhere(self):
        target = User.objects.create_user("t")
        for user in (self.member, self.staff):
            self.client.force_login(user)
            for name in PAGES:
                self.assertEqual(self.client.get(reverse(name)).status_code, 404, (user, name))
            self.assertEqual(self.client.get(reverse("platform_admin:user", args=[target.pk])).status_code, 404)
            r = self.client.post(reverse("platform_admin:user_action", args=[target.pk, "grant"]),
                                 {"credits": "500"})
            self.assertEqual(r.status_code, 404)
        target.profile.refresh_from_db()
        self.assertEqual(target.profile.granted_gpu_credits, 25)

    def test_the_nav_link_is_only_for_superusers(self):
        self.client.force_login(self.member)
        self.assertNotContains(self.client.get(reverse("accounts:profile")), "/platform/")
        admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.client.force_login(admin)
        self.assertContains(self.client.get(reverse("accounts:profile")), "/platform/")


class PagesTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.alice = User.objects.create_user("alice", email="alice@lab.edu", password="pw-12345678")
        self.bob = User.objects.create_user("bob", email="bob@lab.edu")
        usage(self.alice, "3.5", source="a1")
        usage(self.alice, "1.0", kind="sampling", source="a2")
        usage(self.bob, "30", source="b1")  # past the 25 starting credits
        self.client.force_login(self.admin)

    def test_every_page_renders(self):
        for name in PAGES:
            self.assertEqual(self.client.get(reverse(name)).status_code, 200, name)
        r = self.client.get(reverse("platform_admin:user", args=[self.alice.pk]))
        self.assertContains(r, "alice@lab.edu")
        self.assertContains(r, "4.5")  # credits this month

    def test_overview_totals_come_from_usage_events(self):
        ctx = self.client.get(reverse("platform_admin:overview")).context
        self.assertEqual(ctx["o"]["users"], 3)
        self.assertEqual(ctx["p"]["credits"], Decimal("34.5"))

    def test_users_table_sorts_searches_and_flags_who_is_out_of_credits(self):
        rows = self.client.get(reverse("platform_admin:users")).context["page"].object_list
        self.assertEqual([r["user"].username for r in rows][:2], ["bob", "alice"])
        status = {r["user"].username: r["status"][0] for r in rows}
        self.assertEqual(status["bob"], "Out of credits")
        rows = self.client.get(reverse("platform_admin:users"), {"q": "alice"}).context["page"].object_list
        self.assertEqual([r["user"].username for r in rows], ["alice"])
        rows = self.client.get(reverse("platform_admin:users"),
                               {"status": "out_of_credits"}).context["page"].object_list
        self.assertEqual([r["user"].username for r in rows], ["bob"])

    def test_a_usage_join_does_not_multiply_totals(self):
        # Several clips and several charges: subqueries, not joins, so 4.5 stays 4.5.
        from apps.videos.models import Video
        for i in range(3):
            Video.objects.create(user=self.alice, title=f"c{i}.mp4",
                                 file_size_bytes=1000, storage_key=f"raw/{i}.mp4")
        rows = self.client.get(reverse("platform_admin:users"), {"q": "alice"}).context["page"].object_list
        u = rows[0]["user"]
        self.assertEqual(u.period_credits, Decimal("4.5"))
        self.assertEqual((u.clips, u.storage_bytes), (3, 3000))

    def test_csv_export(self):
        r = self.client.get(reverse("platform_admin:users"), {"format": "csv"})
        self.assertEqual(r["Content-Type"], "text/csv")
        body = r.content.decode()
        self.assertIn("alice,alice@lab.edu", body)
        self.assertEqual(len(body.strip().splitlines()), 4)


class PeriodTests(TestCase):
    """The overview, the users table and a user's page count over any period
    (?range= or ?from=&to=); this month so far when none is given."""

    def setUp(self):
        self.admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.alice = User.objects.create_user("alice", email="alice@lab.edu", password="pw-12345678")
        self.client.force_login(self.admin)
        self.now = usage(self.alice, "2", source="n1")
        self.old = usage(self.alice, "5", source="o1")
        UsageEvent.objects.filter(pk=self.old.pk).update(created_at=timezone.now() - timedelta(days=70))

    def test_presets_and_any_range(self):
        from apps.platform_admin import period as periods
        today = timezone.localdate()
        self.assertEqual(periods.from_request({}).start, today.replace(day=1))
        p = periods.from_request({"range": "3m"})
        self.assertTrue(85 <= p.days <= 93)
        self.assertEqual(p.unit, "week")
        self.assertEqual(periods.from_request({"range": "12m"}).unit, "month")
        p = periods.from_request({"from": "2026-01-01", "to": "2026-01-10"})
        self.assertEqual((p.days, p.unit, p.key), (10, "day", "custom"))
        self.assertEqual(p.previous().end.isoformat(), "2025-12-31")
        # A To in the future stops at today.
        self.assertEqual(periods.from_request({"from": "2026-01-01", "to": "2999-01-01"}).end, today)

    def test_the_overview_counts_the_period_asked_for(self):
        month = self.client.get(reverse("platform_admin:overview")).context["p"]
        three = self.client.get(reverse("platform_admin:overview"), {"range": "3m"}).context["p"]
        self.assertEqual(month["credits"], Decimal("2"))
        self.assertEqual(three["credits"], Decimal("7"))

    def test_the_users_table_and_csv_follow_the_period(self):
        rows = self.client.get(reverse("platform_admin:users"), {"range": "3m"}).context["page"].object_list
        self.assertEqual(rows[0]["user"].period_credits, Decimal("7"))
        body = self.client.get(reverse("platform_admin:users"), {"range": "3m", "format": "csv"}).content.decode()
        self.assertIn("credits_in_period", body)
        self.assertIn(",7.00,", body)

    def test_a_users_page_follows_the_period(self):
        r = self.client.get(reverse("platform_admin:user", args=[self.alice.pk]), {"range": "3m"})
        self.assertEqual(r.context["u"].period_credits, Decimal("7"))

    def test_every_preset_and_the_footage_chart_render(self):
        for q in ({"range": "3m"}, {"range": "12m"}, {"range": "year"}, {"range": "all"},
                  {"from": "2026-11-01", "to": "2026-11-20"}, {"chart": "footage", "range": "12m"}):
            self.assertEqual(self.client.get(reverse("platform_admin:overview"), q).status_code, 200, q)


class HoursAnalyzedTests(TestCase):
    """Hours analysed: the footage of the clips analysed, each clip once."""

    def test_a_re_extract_adds_no_hours(self):
        from apps.analysis.models import Job
        from apps.platform_admin import stats
        from apps.videos.models import Video
        alice = User.objects.create_user("alice")
        video = Video.objects.create(user=alice, title="c.mp4", storage_key="r/c.mp4",
                                     file_size_bytes=1, duration_seconds=1800)
        first = Job.objects.create(user=alice, video=video, status="completed", modal_job_id="f1")
        again = Job.objects.create(user=alice, video=video, status="completed", modal_job_id="f2")
        usage(alice, "1", source=str(first.pk))
        usage(alice, "1", source=str(again.pk))
        today = timezone.localdate()
        feet = stats.footage(today, today)
        self.assertEqual((feet["seconds"], feet["clips"]), (1800, 1))
        self.assertEqual(feet["by_user"], {alice.pk: 1800})
        rows, series = stats.footage_rows(feet["points"], [today], "day")
        self.assertEqual(rows[0]["total"], 0.5)


class MonthlyActiveUserTests(TestCase):
    """Active = did something in BeeMonitor: a run, a review, a label. A
    sign-in, or a unit's schedule launching a run, is not activity."""

    def setUp(self):
        from apps.pipelines.models import Pipeline
        self.doer = User.objects.create_user("doer")
        self.visitor = User.objects.create_user("visitor")
        self.unit_owner = User.objects.create_user("unitowner")
        self.pipeline = Pipeline.objects.create(user=self.doer, title="P")

    def launch(self, user, scheduled=False, when=None):
        from apps.pipelines.models import PipelineRun
        return PipelineRun.objects.create(pipeline=self.pipeline, user=user, scheduled=scheduled,
                                          started_at=when or timezone.now())

    def test_only_people_who_did_something_count(self):
        from apps.platform_admin import stats
        self.launch(self.doer)
        self.launch(self.unit_owner, scheduled=True)
        User.objects.filter(pk=self.visitor.pk).update(last_login=timezone.now())
        self.assertEqual(stats.monthly_active_ids(), {self.doer.pk})
        self.assertEqual(stats.status(self.doer)[0], "Active")
        self.assertEqual(stats.status(self.visitor)[0], "Inactive")

    def test_a_review_counts(self):
        from apps.pipelines.models import EventReview
        from apps.platform_admin import stats
        run = self.launch(self.doer, when=timezone.now() - timedelta(days=90))
        EventReview.objects.create(run=run, user=self.visitor, event_key="exit|r1|1|5", action="exit",
                                   verdict="accepted")
        self.assertEqual(stats.monthly_active_ids(), {self.visitor.pk})

    def test_the_overview_shows_monthly_active_users_per_month(self):
        admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.client.force_login(admin)
        self.launch(self.doer)
        ctx = self.client.get(reverse("platform_admin:overview"), {"range": "3m"}).context
        self.assertEqual(ctx["o"]["mau"], 1)
        self.assertEqual(ctx["p"]["mau"][-1]["n"], 1)
        self.assertTrue(ctx["p"]["mau"][-1]["to_date"])
        self.assertIn(len(ctx["p"]["mau"]), (3, 4))


class UnitTests(TestCase):
    """Units: activated = enrolled and reported once; reporting = a heartbeat
    or an upload in the window, each unit once."""

    def setUp(self):
        from apps.devices.models import Device
        self.owner = User.objects.create_user("owner")
        now = timezone.now()
        self.on = Device.objects.create(owner=self.owner, name="A", key_hash="ua", prefix="bmk_ua",
                                        last_seen_at=now)
        self.quiet = Device.objects.create(owner=self.owner, name="B", key_hash="ub", prefix="bmk_ub",
                                           last_seen_at=now - timedelta(days=60))
        Device.objects.create(owner=self.owner, name="C", key_hash="uc", prefix="bmk_uc")

    def beat(self, device, when):
        from apps.devices.models import DeviceHealthSample
        DeviceHealthSample.objects.create(device=device, minute=when.replace(second=0, microsecond=0))

    def test_activated_and_reporting(self):
        from apps.platform_admin import stats
        from apps.videos.models import Video
        now = timezone.now()
        self.beat(self.on, now - timedelta(hours=1))
        self.beat(self.on, now - timedelta(hours=2))
        Video.objects.create(user=self.owner, device=self.on, title="c.mp4", storage_key="u/c.mp4",
                             file_size_bytes=1)
        self.beat(self.quiet, now - timedelta(days=60))
        o = stats.overview()
        self.assertEqual((o["units"], o["units_30d"], o["units_7d"]), (2, 1, 1))

    def test_the_units_chart_counts_each_unit_once_a_bar(self):
        from apps.accounts import charts
        from apps.platform_admin import period as periods, stats
        now = timezone.now()
        for h in (1, 2, 3):
            self.beat(self.on, now - timedelta(hours=h))
        p = periods.from_request({"range": "3m"})
        rows, series = stats.unit_rows(p, charts.bucket_starts(p.start, p.end, p.unit))
        self.assertEqual(sum(r["total"] for r in rows), 1)
        admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.client.force_login(admin)
        r = self.client.get(reverse("platform_admin:overview"), {"chart": "units", "range": "3m"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.context["p"]["mau"][-1]["units"], 1)


class JobActivityTests(TestCase):
    def test_an_analysis_without_a_run_counts_and_a_scheduled_one_does_not(self):
        from apps.analysis.models import Job
        from apps.pipelines.models import Pipeline, PipelineRun
        from apps.platform_admin import stats
        from apps.videos.models import Video
        person, unit_owner = User.objects.create_user("person"), User.objects.create_user("unitowner")
        v = Video.objects.create(user=person, title="c.mp4", storage_key="j/c.mp4", file_size_bytes=1)
        Job.objects.create(user=person, video=v, modal_job_id="j1")
        auto = Job.objects.create(user=unit_owner, video=v, modal_job_id="j2")
        run = PipelineRun.objects.create(pipeline=Pipeline.objects.create(user=unit_owner, title="P"),
                                         user=unit_owner, scheduled=True, started_at=timezone.now())
        PipelineRun.objects.filter(pk=run.pk).update(gpu_job_id=auto.pk)
        self.assertEqual(stats.monthly_active_ids(), {person.pk})


@override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
class ActionTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.alice = User.objects.create_user("alice", email="alice@lab.edu", password="pw-12345678")
        self.client.force_login(self.admin)

    def act(self, action, **data):
        return self.client.post(reverse("platform_admin:user_action", args=[self.alice.pk, action]), data)

    def last_log(self):
        return AdminAction.objects.first()

    def test_grant_credits_adds_to_the_balance_and_is_audited(self):
        self.act("grant", credits="50", reason="Field season")
        self.assertEqual(quota.available(self.alice), Decimal(75))
        log = self.last_log()
        self.assertEqual((log.actor, log.target, log.action, log.reason),
                         (self.admin, self.alice, "grant_credits", "Field season"))
        self.act("grant", credits="-20")
        self.assertEqual(quota.available(self.alice), Decimal(55))

    def test_pro_with_an_end_date_then_back_to_standard_when_it_ends(self):
        until = timezone.localdate() + timedelta(days=365)
        self.act("tier", tier="pro", until=until.isoformat())
        self.assertTrue(quota.is_unlimited(self.alice))
        UserProfile.objects.filter(user=self.alice).update(tier_expires_at=timezone.now() - timedelta(minutes=1))
        self.assertFalse(quota.is_unlimited(self.alice))
        profile = UserProfile.objects.get(user=self.alice)
        self.assertEqual((profile.tier, profile.tier_expires_at), ("standard", None))
        self.assertEqual(self.last_log().action, "tier_expired")

    def test_pro_needs_a_future_end_date(self):
        self.act("tier", tier="pro", until="")
        self.assertEqual(UserProfile.objects.get(user=self.alice).tier, "standard")
        self.act("tier", tier="enterprise", until="2030-01-01")
        self.assertEqual(UserProfile.objects.get(user=self.alice).tier, "standard")

    def test_suspend_signs_out_blocks_sign_in_and_api_keys(self):
        other = self.client_class()
        other.force_login(self.alice)
        _, raw = APIKey.create_key(self.alice, "k", "live")
        self.act("suspend", reason="abuse")
        self.alice.refresh_from_db()
        self.assertFalse(self.alice.is_active)
        self.assertEqual(other.get(reverse("accounts:profile")).status_code, 302)  # session ended
        self.assertFalse(self.client_class().login(username="alice", password="pw-12345678"))
        r = self.client_class().get("/api/v1/jobs/", HTTP_AUTHORIZATION=f"Bearer {raw}")
        self.assertIn(r.status_code, (401, 403))
        self.assertIn("suspended", r.json()["detail"])
        self.act("reactivate")
        self.alice.refresh_from_db()
        self.assertTrue(self.alice.is_active)

    def test_an_admin_cannot_suspend_themselves(self):
        self.client.post(reverse("platform_admin:user_action", args=[self.admin.pk, "suspend"]))
        self.admin.refresh_from_db()
        self.assertTrue(self.admin.is_active)

    def test_a_temporary_password_works_is_shown_once_and_isnt_logged(self):
        res = self.client.post(reverse("platform_admin:user_action", args=[self.alice.pk, "temp_password"]),
                               follow=True)
        password = res.context["temp_password"]
        self.assertEqual(len(password), 14)
        self.assertContains(res, password)
        self.assertIn("no-store", res["Cache-Control"])
        self.alice.refresh_from_db()
        self.assertTrue(self.alice.check_password(password))
        log = self.last_log()
        self.assertEqual(log.action, "temp_password")
        self.assertNotIn(password, f"{log.summary}{log.detail}")
        again = self.client.get(reverse("platform_admin:user", args=[self.alice.pk]))
        self.assertNotContains(again, password)

    def test_an_admin_cant_set_their_own_this_way(self):
        before = self.admin.password
        self.client.post(reverse("platform_admin:user_action", args=[self.admin.pk, "temp_password"]))
        self.admin.refresh_from_db()
        self.assertEqual(self.admin.password, before)

    def test_only_a_platform_admin_can_set_one(self):
        self.client.force_login(self.alice)
        before = self.alice.password
        res = self.client.post(reverse("platform_admin:user_action", args=[self.alice.pk, "temp_password"]))
        self.assertIn(res.status_code, (302, 403, 404))
        self.alice.refresh_from_db()
        self.assertEqual(self.alice.password, before)

    def test_send_password_reset_emails_a_link(self):
        self.act("reset")
        self.assertEqual(len(mail.outbox), 1)
        self.assertIn("/accounts/reset/", mail.outbox[0].body)
        self.assertEqual(self.last_log().action, "password_reset")

    def test_unknown_action_is_not_found(self):
        self.assertEqual(self.act("delete").status_code, 404)


class CodesTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.client.force_login(self.admin)

    def test_create_and_deactivate_are_audited(self):
        self.client.post(reverse("platform_admin:codes"), {
            "code": "FIELD-2026", "coupon_type": "credits", "credits_amount": "20",
            "upgrade_tier": "pro", "upgrade_duration_days": "30", "max_redemptions": "50",
            "is_active": "on", "note": "workshop"})
        c = Coupon.objects.get(code="FIELD-2026")
        self.assertEqual((c.credits_amount, c.upgrade_tier, c.note), (20, "", "workshop"))
        self.client.post(reverse("platform_admin:code_deactivate", args=[c.pk]))
        c.refresh_from_db()
        self.assertFalse(c.is_active)
        self.assertEqual(list(AdminAction.objects.values_list("action", flat=True)),
                         ["deactivate_code", "create_code"])

    def test_a_plan_trial_code_ends(self):
        Coupon.objects.create(code="PROTRIAL", coupon_type="tier_upgrade", upgrade_tier="pro",
                              upgrade_duration_days=30)
        alice = User.objects.create_user("alice")
        self.client.force_login(alice)
        self.client.post(reverse("accounts:redeem_coupon"), {"coupon_code": "protrial"})
        profile = UserProfile.objects.get(user=alice)
        self.assertEqual(profile.tier, "pro")
        self.assertAlmostEqual(profile.tier_expires_at, timezone.now() + timedelta(days=30),
                               delta=timedelta(minutes=1))

    def test_the_old_staff_coupon_page_is_gone(self):
        staff = User.objects.create_user("staffer", is_staff=True)
        self.client.force_login(staff)
        self.assertEqual(self.client.get("/accounts/coupons/").status_code, 403)


class TrackingTests(TestCase):
    def setUp(self):
        self.alice = User.objects.create_user("alice", password="pw-12345678")

    def test_sign_ins_and_failures_are_recorded(self):
        self.client.post(reverse("accounts:login"), {"username": "alice", "password": "wrong"},
                         HTTP_USER_AGENT="Firefox", REMOTE_ADDR="10.0.0.9")
        self.client.post(reverse("accounts:login"), {"username": "alice", "password": "pw-12345678"})
        self.client_class().post(reverse("accounts:login"), {"username": "nobody", "password": "x"})
        events = list(LoginEvent.objects.order_by("created_at", "id"))
        self.assertEqual([(e.user, e.success) for e in events],
                         [(self.alice, False), (self.alice, True), (None, False)])
        self.assertEqual((events[0].ip, events[0].user_agent), ("10.0.0.9", "Firefox"))
        self.assertEqual(events[2].username, "nobody")

    def test_api_sign_in_is_recorded(self):
        self.client.post("/api/v1/auth/login/", {"username": "alice", "password": "pw-12345678"})
        e = LoginEvent.objects.get()
        self.assertEqual((e.user, e.success, e.method), (self.alice, True, "api"))

    def test_old_sign_ins_are_pruned(self):
        LoginEvent.objects.create(user=self.alice, success=True,
                                  created_at=timezone.now() - timedelta(days=91))
        self.client.post(reverse("accounts:login"), {"username": "alice", "password": "pw-12345678"})
        self.assertEqual(LoginEvent.objects.count(), 1)

    def test_last_seen_is_written_at_most_every_five_minutes(self):
        self.client.force_login(self.alice)
        self.client.get(reverse("accounts:profile"))
        first = UserProfile.objects.get(user=self.alice).last_seen_at
        self.assertIsNotNone(first)
        self.client.get(reverse("accounts:profile"))
        self.assertEqual(UserProfile.objects.get(user=self.alice).last_seen_at, first)

    def test_last_seen_counts_api_key_calls(self):
        _, raw = APIKey.create_key(self.alice, "k", "live")
        self.client.get("/api/v1/jobs/", HTTP_AUTHORIZATION=f"Bearer {raw}")
        self.assertIsNotNone(UserProfile.objects.get(user=self.alice).last_seen_at)


class OtherUsersClipsTests(TestCase):
    """Platform admins can see and analyse any user's clips, never delete them
    or change their units; everyone else still sees only their own."""

    def setUp(self):
        from apps.devices.models import Device
        from apps.videos.models import Video

        self.admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.alice = User.objects.create_user("alice", password="pw-12345678")
        self.bob = User.objects.create_user("bob", password="pw-12345678")
        self.unit = Device.objects.create(owner=self.alice, name="Amber Osmia", key_hash="h", prefix="p")
        self.clip = Video.objects.create(user=self.alice, device=self.unit, title="alice-clip.mp4",
                                         storage_key="raw/a.mp4", file_size_bytes=10,
                                         status=Video.Status.READY, duration_seconds=60)

    def test_their_clips_lists_one_users_clips(self):
        self.client.force_login(self.admin)
        r = self.client.get(reverse("analysis:processing"), {"owner": self.alice.pk})
        self.assertContains(r, "alice-clip.mp4")
        self.assertContains(r, "alice's clips")
        self.assertContains(self.client.get(reverse("platform_admin:user", args=[self.alice.pk])),
                            f"?owner={self.alice.pk}")

    def test_other_users_still_see_nothing_of_alices(self):
        self.client.force_login(self.bob)
        self.assertNotContains(self.client.get(reverse("analysis:processing"), {"owner": self.alice.pk}),
                               "alice-clip.mp4")
        self.assertEqual(self.client.get(reverse("videos:detail", args=[self.clip.pk])).status_code, 404)

    def test_an_admin_can_analyse_it_and_the_job_is_theirs(self):
        from unittest import mock
        from apps.analysis.models import Job
        self.client.force_login(self.admin)
        with mock.patch("apps.analysis.views._spawn_gpu_batch"):
            r = self.client.post(reverse("analysis:batch"), {"video_ids": [self.clip.pk]},
                                 HTTP_X_REQUESTED_WITH="XMLHttpRequest")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(Job.objects.get().user, self.admin)

    def test_an_admin_cannot_delete_it_here_or_on_the_unit(self):
        from apps.videos.models import Video
        self.client.force_login(self.admin)
        self.assertEqual(self.client.post(reverse("videos:delete", args=[self.clip.pk])).status_code, 404)
        self.client.post(reverse("videos:batch_delete"), {"video_ids": [self.clip.pk]})
        self.assertEqual(self.client.post(reverse("videos:device_delete", args=[self.clip.pk])).status_code, 404)
        clip = Video.objects.get(pk=self.clip.pk)
        self.assertFalse(clip.device_delete_requested)
        r = self.client.get(reverse("videos:detail", args=[self.clip.pk]))
        self.assertNotContains(r, "Delete Video")
        self.assertContains(r, "alice's clip")

    def test_an_admin_sees_the_unit_as_a_viewer(self):
        self.assertEqual(self.unit.role_for(self.admin), "viewer")
        self.assertFalse(self.unit.can(self.admin, "manager"))
        self.assertIsNone(self.unit.role_for(self.bob))

    def admin_job(self, status="completed"):
        from apps.analysis.models import Job, JobResult
        job = Job.objects.create(user=self.admin, video=self.clip, config={}, status=status,
                                 modal_job_id="admin-job")
        JobResult.objects.create(job=job, events_csv_path="processed/e.csv", total_events=7)
        return job

    def test_the_owner_never_sees_an_admins_job_on_their_clip(self):
        job = self.admin_job()
        self.client.force_login(self.alice)
        hub = self.client.get(reverse("analysis:processing"))
        self.assertEqual([v.job_status for v in hub.context["videos"]], [None])
        self.assertEqual(list(hub.context["recent_jobs"]), [])
        detail = self.client.get(reverse("videos:detail", args=[self.clip.pk]))
        self.assertEqual(list(detail.context["jobs"]), [])
        self.assertEqual(self.client.get(reverse("analysis:detail", args=[job.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("analysis:results", args=[job.pk])).status_code, 404)
        from apps.analysis.models import JobResult
        self.assertFalse(JobResult.objects.for_viewer(self.alice).exists())

    def test_the_admin_still_sees_it(self):
        job = self.admin_job()
        self.client.force_login(self.admin)
        hub = self.client.get(reverse("analysis:processing"), {"owner": self.alice.pk})
        self.assertEqual([v.job_status for v in hub.context["videos"]], ["completed"])
        self.assertEqual(self.client.get(reverse("analysis:detail", args=[job.pk])).status_code, 200)

    def test_the_owners_own_jobs_are_unaffected(self):
        from apps.analysis.models import Job
        Job.objects.create(user=self.alice, video=self.clip, config={}, status="completed",
                           modal_job_id="alice-job")
        self.admin_job()
        self.assertEqual(Job.objects.for_viewer(self.alice).count(), 1)
        # Queueing and polling see both.
        self.assertEqual(Job.objects.count(), 2)


@override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
class RequestTests(TestCase):
    """Users ask for credits, Pro or longer storage; an admin approves or
    declines on /platform/requests/ (memory/50 §4)."""

    def setUp(self):
        self.admin = User.objects.create_superuser("boss", "boss@example.com", "pw-12345678")
        self.alice = User.objects.create_user("alice", email="alice@lab.edu", password="pw-12345678")

    def ask(self, **data):
        self.client.force_login(self.alice)
        return self.client.post(reverse("accounts:request_create"),
                                {"contact_email": "alice@lab.edu", "note": "field season", **data})

    def decide(self, req, decision, **data):
        self.client.force_login(self.admin)
        return self.client.post(reverse("platform_admin:request_decide", args=[req.pk]),
                                {"decision": decision, **data})

    def test_asking_for_credits_tells_the_admins_and_shows_on_the_account_page(self):
        from apps.accounts.models import AccountRequest
        self.ask(kind="credits", credits="200")
        req = AccountRequest.objects.get()
        self.assertEqual((req.kind, req.credits, req.status), ("credits", 200, "pending"))
        self.assertEqual([m.to for m in mail.outbox], [["boss@example.com"]])
        self.assertContains(self.client.get(reverse("accounts:usage")), "Waiting for approval")
        # One open request of a kind at a time.
        self.ask(kind="credits", credits="50")
        self.assertEqual(AccountRequest.objects.count(), 1)

    def test_approving_credits_adds_the_amount_the_admin_chose(self):
        from apps.accounts.models import AccountRequest
        self.ask(kind="credits", credits="200")
        req = AccountRequest.objects.get()
        mail.outbox.clear()
        self.decide(req, "approve", credits="150", note="Enjoy the season")
        self.assertEqual(quota.available(self.alice), Decimal(175))
        req.refresh_from_db()
        self.assertEqual((req.status, req.credits, req.decided_by), ("approved", 150, self.admin))
        self.assertEqual(AdminAction.objects.first().action, "request_approved")
        self.assertEqual(mail.outbox[0].to, ["alice@lab.edu"])
        self.assertIn("Enjoy the season", mail.outbox[0].body)

    def test_approving_pro_makes_the_account_pro_until_the_date(self):
        from apps.accounts.models import AccountRequest
        self.ask(kind="pro", organization="Pollinator Lab")
        until = timezone.localdate() + timedelta(days=365)
        self.decide(AccountRequest.objects.get(), "approve", until=until.isoformat())
        profile = UserProfile.objects.get(user=self.alice)
        self.assertEqual((profile.tier, profile.tier_expires_at.date()), ("pro", until))
        self.assertTrue(quota.is_unlimited(self.alice))

    def test_approving_storage_records_the_date(self):
        from apps.accounts.models import AccountRequest
        until = timezone.localdate() + timedelta(days=200)
        self.ask(kind="storage", until=until.isoformat())
        self.decide(AccountRequest.objects.get(), "approve")
        self.assertEqual(UserProfile.objects.get(user=self.alice).raw_retention_until, until)

    def test_declining_changes_nothing(self):
        from apps.accounts.models import AccountRequest
        self.ask(kind="credits", credits="200")
        self.decide(AccountRequest.objects.get(), "decline", note="Not this time")
        self.assertEqual(AccountRequest.objects.get().status, "declined")
        self.assertEqual(quota.available(self.alice), Decimal(25))

    def test_only_admins_decide(self):
        from apps.accounts.models import AccountRequest
        self.ask(kind="credits", credits="200")
        req = AccountRequest.objects.get()
        r = self.client.post(reverse("platform_admin:request_decide", args=[req.pk]), {"decision": "approve"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(quota.available(self.alice), Decimal(25))

    def test_bad_requests_are_refused(self):
        from apps.accounts.models import AccountRequest
        self.ask(kind="storage", until="2001-01-01")
        self.ask(kind="credits", credits="0")
        UserProfile.objects.filter(user=self.alice).update(tier="pro")
        self.ask(kind="pro")
        self.assertFalse(AccountRequest.objects.exists())

    def test_the_requests_page_lists_whats_waiting(self):
        self.ask(kind="credits", credits="200")
        self.client.force_login(self.admin)
        r = self.client.get(reverse("platform_admin:requests"))
        self.assertContains(r, "200 credits")
        self.assertEqual(r.context["pending_requests"], 1)
