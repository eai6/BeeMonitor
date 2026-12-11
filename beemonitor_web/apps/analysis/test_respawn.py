"""A deploy must not fail a user's run: a job a restart caught mid-submission
is re-spawned up to _MAX_RESPAWNS times before it is failed."""

from datetime import timedelta
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.utils import timezone

from apps.analysis import views
from apps.analysis.models import Job
from apps.videos.models import Video

User = get_user_model()


class RespawnTests(TestCase):
    def setUp(self):
        user = User.objects.create_user("respawn", password="x")
        video = Video.objects.create(
            user=user, title="clip", storage_key="rs/c.mp4", file_size_bytes=1,
            status=Video.Status.READY, recorded_at=timezone.now())
        self.job = Job.objects.create(user=user, video=video, status="processing")

    def handle(self):
        self.job.refresh_from_db()
        with mock.patch("apps.analysis.views.spawn_gpu_job_async") as spawn, \
                mock.patch("apps.analysis.views._notify_pipeline"):
            views._handle_unspawned_job(self.job, timedelta(minutes=30))
        self.job.refresh_from_db()
        return spawn.called

    def test_three_restarts_in_a_row_still_get_it_to_the_gpu(self):
        for _ in range(views._MAX_RESPAWNS):
            self.assertTrue(self.handle())
            self.assertEqual(self.job.status, "processing")
        self.assertFalse(self.handle())
        self.assertEqual(self.job.status, "failed")
        self.assertIn("Never reached the GPU", self.job.error_message)

    def test_a_job_already_re_spawned_once_by_the_old_code_gets_two_more(self):
        Job.objects.filter(pk=self.job.pk).update(config={"respawn_attempted": True})
        self.assertTrue(self.handle())
        self.assertTrue(self.handle())
        self.assertFalse(self.handle())

    def test_inside_the_grace_period_nothing_happens(self):
        with mock.patch("apps.analysis.views.spawn_gpu_job_async") as spawn:
            views._handle_unspawned_job(self.job, timedelta(minutes=1))
        self.assertFalse(spawn.called)
