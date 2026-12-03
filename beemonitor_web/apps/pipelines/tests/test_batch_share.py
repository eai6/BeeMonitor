"""A batch's public share link (memory/47).

Anyone with the link can review the batch without signing in, and the link
reaches that batch and nothing else: not another batch's clips, not re-running,
not GPU time or error text, and not site or location unless the owner says so.
"""
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from apps.analysis.models import Job, JobResult
from apps.devices.models import Device
from apps.pipelines import sharing
from apps.pipelines.models import BatchShare, Pipeline, PipelineRun
from apps.videos.models import Video

User = get_user_model()

BATCH = "3f2a91c0-0000-4000-8000-00000000a11c"
OTHER_BATCH = "3f2a91c0-0000-4000-8000-00000000b22d"


class _SharedBatch(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user("owner", password="x")
        self.device = Device.objects.create(
            owner=self.owner, name="Unit 3", key_hash="hs1", prefix="bmk_s1",
            location="North meadow plot 4")
        self.pipeline = Pipeline.objects.create(user=self.owner, title="Pollen assay")
        self.video, self.job = self._clip(BATCH, "a")
        self.other_video, self.other_job = self._clip(OTHER_BATCH, "b")
        failed_video = Video.objects.create(
            user=self.owner, device=self.device, title="f", storage_key="s/f.mp4",
            file_size_bytes=1, status=Video.Status.READY, recorded_at=timezone.now(),
            duration_seconds=600.0)  # a known length: the owner's page won't probe S3
        PipelineRun.objects.create(
            pipeline=self.pipeline, user=self.owner, batch_id=BATCH, status="failed",
            steps=[{"id": "v", "block_type": "input.video",
                    "config": {"video_id": str(failed_video.pk)}}],
            context={"v": {"artifact": "video", "video_id": failed_video.pk},
                     "t": {"error": "Traceback: /opt/program/secret_path.py exploded"}})

    def _clip(self, batch_id, name):
        video = Video.objects.create(
            user=self.owner, device=self.device, title=name, storage_key=f"s/{name}.mp4",
            file_size_bytes=1, status=Video.Status.READY, recorded_at=timezone.now(),
            duration_seconds=600.0)
        job = Job.objects.create(user=self.owner, video=video, status="completed", modal_job_id=f"m-{name}",
                                 execution_seconds=1234)
        JobResult.objects.create(job=job, tracking_csv_path=f"1/{name}/tracking_results.csv")
        PipelineRun.objects.create(
            pipeline=self.pipeline, user=self.owner, batch_id=batch_id, status="completed",
            steps=[{"id": "v", "block_type": "input.video",
                    "config": {"video_id": str(video.pk)}}],
            context={"v": {"artifact": "video", "video_id": video.pk},
                     "t": {"job_id": job.pk,
                           "result": {"tracking_csv_path": f"1/{name}/tracking_results.csv"}},
                     "i": {"artifact": "table", "table_kind": "interactions",
                           "interaction_count": 3, "total_duration_sec": 12.5,
                           "per_reference": [
                               {"id": "reference_12", "label": "Reference 12",
                                "interactions": 2, "partners": 2, "duration_sec": 10.0},
                               {"id": "reference_5", "label": "Reference 5",
                                "interactions": 1, "partners": 1, "duration_sec": 2.5}]}})
        return video, job

    def _turn_on(self, **options):
        self.client.force_login(self.owner)
        data = {"show_videos": "on", **options}
        self.client.post(reverse("pipelines:batch_share", args=[BATCH]), data)
        self.client.logout()
        return BatchShare.objects.get(batch_id=BATCH, revoked_at=None)

    def _public(self, share, name="public_batch", *args):
        return self.client.get(reverse(name, args=[share.token, *args]))


class BatchShareTests(_SharedBatch):
    # ── the owner ────────────────────────────────────────────────────────────

    def test_the_owner_turns_a_link_on_with_videos_and_without_locations(self):
        share = self._turn_on()

        self.assertTrue(share.show_videos)
        self.assertFalse(share.show_locations)
        self.client.force_login(self.owner)
        html = self.client.get(reverse("pipelines:batch_detail", args=[BATCH])).content.decode()
        self.assertIn(f"/s/{share.token}/", html)
        self.assertIn("Turn off link", html)

    def test_only_the_launcher_can_share(self):
        stranger = User.objects.create_user("stranger", password="x")
        self.client.force_login(stranger)

        r = self.client.post(reverse("pipelines:batch_share", args=[BATCH]), {"show_videos": "on"})

        self.assertEqual(r.status_code, 404)
        self.assertFalse(BatchShare.objects.exists())

    def test_turning_off_kills_the_link_and_turning_on_makes_a_new_one(self):
        old = self._turn_on()
        self.client.force_login(self.owner)
        self.client.post(reverse("pipelines:batch_share", args=[BATCH]), {"action": "off"})
        self.client.logout()

        r = self._public(old)
        self.assertEqual(r.status_code, 404)
        self.assertContains(r, "isn't shared any more", status_code=404)

        new = self._turn_on()
        self.assertNotEqual(new.token, old.token)
        self.assertEqual(self._public(old).status_code, 404)
        self.assertEqual(self._public(new).status_code, 200)

    # ── the public page ──────────────────────────────────────────────────────

    def test_anyone_with_the_link_sees_the_results_without_signing_in(self):
        share = self._turn_on()

        r = self._public(share)

        self.assertEqual(r.status_code, 200)
        self.assertEqual(r["X-Robots-Tag"], "noindex, nofollow")
        html = r.content.decode()
        self.assertIn("Pollen assay", html)
        self.assertIn(f"/s/{share.token}/data/interactions.csv", html)

    def test_it_is_the_batch_page_read_only(self):
        """The batch page's Outcome card and clip table (memory/89), not the
        old contact-time page."""
        share = self._turn_on()

        html = self._public(share).content.decode()

        self.assertIn("Outcome", html)
        for column in ("Tracks", "Events", "Interactions", "Reviewed", "Length"):
            self.assertIn(f'<div class="text-right">{column}</div>', html)
        self.assertIn('data-f-inter="3"', html)     # the clip's interactions
        self.assertNotIn("Contact time by reference", html)
        self.assertNotIn("reference_12", html)
        # A clip opens its own read-only page, under the link.
        self.assertIn(f'data-href="/s/{share.token}/clips/{self.job.pk}/"', html)
        # Nothing of the owner's page: no select boxes, no clip file names,
        # no reviewers' names in the filter.
        self.assertNotIn("data-pick", html)
        self.assertNotIn("data-f-by", html)
        self.assertNotIn('title="Unit 3 · a"', html)

    def test_the_public_page_leaves_out_what_is_private(self):
        html = self._public(self._turn_on()).content.decode()

        self.assertNotIn("North meadow", html)       # location is off
        self.assertNotIn("secret_path", html)        # no error text
        self.assertIn("didn't finish", html)
        self.assertNotIn("GPU time", html)
        self.assertNotIn(reverse("pipelines:run_on_videos"), html)
        self.assertNotIn("/analysis/", html)         # nothing that needs a login
        self.assertNotIn("/videos/", html)

    def test_locations_show_when_the_owner_shares_them(self):
        html = self._public(self._turn_on(show_locations="on")).content.decode()

        self.assertIn("North meadow plot 4", html)

    def test_views_are_counted(self):
        share = self._turn_on()
        self._public(share)
        self._public(share)

        self.assertEqual(BatchShare.objects.get(pk=share.pk).view_count, 2)

    # ── media and tables under the link ─────────────────────────────────────

    def test_a_clip_in_the_batch_streams_with_a_short_lived_url(self):
        share = self._turn_on()
        s3 = mock.Mock()
        s3.generate_presigned_url.return_value = "https://s3.example/clip?sig"

        with mock.patch("config.storage.get_s3_client", return_value=s3):
            r = self._public(share, "public_video", self.video.pk)

        self.assertEqual(r.status_code, 302)
        self.assertEqual(r["Location"], "https://s3.example/clip?sig")
        self.assertEqual(s3.generate_presigned_url.call_args.args[2],
                         sharing.PUBLIC_MEDIA_HOURS)

    def test_the_link_cannot_reach_another_batchs_clips(self):
        share = self._turn_on()

        with mock.patch("config.storage.get_s3_client") as s3:
            self.assertEqual(self._public(share, "public_video", self.other_video.pk).status_code, 404)
            self.assertEqual(self._public(share, "public_thumbnail", self.other_video.pk).status_code, 404)
            self.assertEqual(self._public(share, "public_overlay", self.other_job.pk).status_code, 404)
        s3.assert_not_called()

    def test_with_videos_off_there_is_no_player_and_no_media(self):
        share = self._turn_on(show_videos="")
        share.show_videos = False
        share.save()

        html = self._public(share).content.decode()
        self.assertNotIn("data-original", html)
        self.assertNotIn("clip-viewer", html)
        self.assertEqual(self._public(share, "public_video", self.video.pk).status_code, 404)
        self.assertEqual(self._public(share, "public_overlay", self.job.pk).status_code, 404)

    def test_public_csvs_drop_site_and_location_unless_shared(self):
        share = self._turn_on()
        table = ("interactions_batch_3f2a91c0.csv",
                 ["video_title", "device_name", "site_name", "location", "duration_sec"],
                 [{"video_title": "a", "device_name": "Unit 3", "site_name": "Meadow",
                   "location": "North meadow plot 4", "duration_sec": 1.0}])

        with mock.patch.object(sharing, "batch_csv", return_value=table):
            body = self._public(share, "public_batch_csv", "interactions").getvalue().decode()
        self.assertTrue(body.startswith("video_title,device_name,duration_sec"))
        self.assertNotIn("North meadow", body)

        share.show_locations = True
        share.save()
        with mock.patch.object(sharing, "batch_csv", return_value=table):
            body = self._public(share, "public_batch_csv", "interactions").getvalue().decode()
        self.assertIn("North meadow plot 4", body)

    def test_an_unknown_token_is_the_link_off_page(self):
        r = self.client.get(reverse("public_batch", args=["not-a-real-token"]))

        self.assertEqual(r.status_code, 404)
        self.assertContains(r, "isn't shared any more", status_code=404)


class SharedClipPageTests(_SharedBatch):
    """A shared clip's page: the signed-in clip page, read-only (memory/89)."""

    def setUp(self):
        super().setUp()
        self.share = self._turn_on()
        patcher = mock.patch("apps.analysis.views._load_csv_from_storage", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def page(self, job=None):
        return self._public(self.share, "public_clip", (job or self.job).pk)

    def test_it_opens_without_signing_in(self):
        r = self.page()

        self.assertEqual(r.status_code, 200)
        self.assertEqual(r["X-Robots-Tag"], "noindex, nofollow")
        html = r.content.decode()
        self.assertIn("Video with tracks", html)
        self.assertIn(f'data-overlay="/s/{self.share.token}/tracks/{self.job.pk}.json?v=', html)
        self.assertIn(f"/s/{self.share.token}/clip/{self.video.pk}/video", html)
        self.assertIn(f"/s/{self.share.token}/clips/{self.job.pk}/interactions.csv", html)
        self.assertIn(f'href="/s/{self.share.token}/"', html)     # back to the batch

    def test_it_is_read_only(self):
        html = self.page().content.decode()

        for private in ('data-review-url="', 'data-ireview-url="', 'data-add-url="',
                        "<button type=\"button\" data-rv-done", 'data-crops-url="',
                        'data-group-url="', "Fix tube positions",
                        "Render video", "GPU time", "/analysis/", "/videos/", "Logout"):
            self.assertNotIn(private, html)

    def test_its_scripts_are_loaded(self):
        """The signed-in base loads Alpine and the share base didn't, so every
        Show / Hide table on a shared clip page was stuck open. Read from the
        templates, not a page, so it holds whatever a clip has in it."""
        from django.template.loader import get_template

        def source(name):
            return get_template(name).template.source

        shared = ["analysis/results.html", "analysis/_track_overlay.html",
                  "pipelines/batch_public.html", "pipelines/_clip_rows.html",
                  "pipelines/_batch_outcome.html", "pipelines/_clip_filter.html"]
        used = "".join(source(n) for n in shared)
        base = source("public/base.html")
        if "x-data" in used or "x-show" in used:
            self.assertIn("alpinejs", base)
        if "hx-get" in used or "hx-post" in used:
            self.assertIn("htmx", base)

    def test_only_this_batchs_clips(self):
        self.assertEqual(self.page(self.other_job).status_code, 404)
        self.assertEqual(self._public(self.share, "public_clip_csv", self.other_job.pk,
                                      "interactions").status_code, 404)

    def test_its_tables_download_under_the_link(self):
        r = self._public(self.share, "public_clip_csv", self.job.pk, "interactions")

        self.assertEqual(r.status_code, 200)
        self.assertEqual(r["Content-Type"], "text/csv")
        self.assertIn(f"interactions_job_{self.job.pk}.csv", r["Content-Disposition"])

    def test_its_events_and_interactions_reach_the_player(self):
        """Read live for a visitor who isn't signed in, as for a reviewer."""
        r = self.client.get(reverse("public_overlay", args=[self.share.token, self.job.pk])
                            + "?part=events")

        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("events", body)
        self.assertIn("interactions", body)
        self.assertFalse(body.get("can_regroup"))
