"""Update with a change that needs the GPU (memory/76): the clips are marked
to run again in one go and started a few at a time by the reconciler, so a
batch of thousands neither holds the request for hours nor stops part way at
a deploy."""

import uuid
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings

from apps.analysis import views as analysis_views
from apps.pipelines import engine, regroup
from apps.pipelines.models import Pipeline, PipelineRun
from apps.videos.models import Video

STEPS = [
    {"id": "in", "block_type": "input.video", "config": {}},
    {"id": "det", "block_type": "detect.objects", "config": {"label": "flower"}},
]


class RerunOnGpuTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user("bee")
        self.pipeline = Pipeline.objects.create(user=self.user, title="p", steps=STEPS)
        batch = uuid.uuid4()
        self.runs = []
        for i in range(5):
            video = Video.objects.create(user=self.user, title=f"c{i}",
                                         storage_key=f"k/c{i}.mp4", file_size_bytes=1)
            old = [{"id": "in", "block_type": "input.video",
                    "config": {"video_id": str(video.pk)}}]
            self.runs.append(PipelineRun.objects.create(
                pipeline=self.pipeline, user=self.user, batch_id=batch, steps=old,
                status=PipelineRun.Status.COMPLETED, step_status={"in": "done"},
                context={"in": {"video_id": str(video.pk)}}))
        for target in ("apps.accounts.quota.check", "apps.analysis.views._drain_queue"):
            p = mock.patch(target)
            p.start()
            self.addCleanup(p.stop)

    def test_every_clip_is_marked_and_only_a_few_start_in_the_request(self):
        with mock.patch.object(regroup, "RERUN_NOW", 2), \
                mock.patch.object(engine, "advance_run") as advance:
            started = regroup.rerun_on_gpu(self.runs, self.pipeline, self.user)
        self.assertEqual(started, 5)
        self.assertEqual(advance.call_count, 2)
        for run in PipelineRun.objects.all():
            self.assertEqual(run.status, PipelineRun.Status.RUNNING)
            self.assertEqual(run.step_status, {"in": "pending", "det": "pending"})
            self.assertEqual(run.context, {})
            self.assertTrue(run.rerun_votes)
            self.assertEqual([s["id"] for s in run.steps], ["in", "det"])
            video_id = next(s for s in run.steps if s["id"] == "in")["config"]["video_id"]
            self.assertTrue(Video.objects.filter(pk=video_id).exists())

    def test_the_reconciler_starts_the_marked_clips(self):
        with mock.patch.object(regroup, "RERUN_NOW", 0), \
                mock.patch.object(engine, "advance_run"):
            regroup.rerun_on_gpu(self.runs, self.pipeline, self.user)
        with mock.patch.object(engine, "advance_run") as advance:
            engine.reconcile_user_runs(self.user)
        self.assertEqual({c.args[0] for c in advance.call_args_list},
                         {r.pk for r in self.runs})

    def test_a_marked_run_queues_its_gpu_job_when_advanced(self):
        from apps.analysis.models import Job

        with mock.patch.object(regroup, "RERUN_NOW", 0):
            regroup.rerun_on_gpu(self.runs[:1], self.pipeline, self.user)
        engine.advance_run(self.runs[0].pk)
        run = PipelineRun.objects.get(pk=self.runs[0].pk)
        self.assertEqual(run.step_status["det"], PipelineRun.STEP_RUNNING)
        self.assertTrue(Job.objects.filter(pk=run.context["det"]["job_id"]).exists())


class InFlightCapTests(TestCase):
    @override_settings(GPU_PRIMARY_BACKEND="sagemaker", SAGEMAKER_MAX_CONCURRENT=6)
    def test_sagemaker_keeps_its_cap(self):
        self.assertEqual(analysis_views.gpu_in_flight_cap(), 6)

    @override_settings(GPU_PRIMARY_BACKEND="ec2_batch", SAGEMAKER_MAX_CONCURRENT=6,
                       GPU_EC2_MAX_IN_FLIGHT=32)
    def test_ec2_batch_lets_more_out(self):
        self.assertEqual(analysis_views.gpu_in_flight_cap(), 32)

