"""EC2 Batch transport and SageMaker failover (memory/94).

S3 and SageMaker are in-memory fakes; the claim race is the If-None-Match
create, which the fake honours like S3 does.
"""

import io
import json
from datetime import datetime, timedelta, timezone as dt_tz
from unittest import mock

from botocore.exceptions import ClientError
from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.utils import timezone

from apps.analysis import gpu_transport as gt
from apps.analysis.models import Job
from apps.videos.models import Video

IN, OUT = "sm-in", "sm-out"
SETTINGS = dict(GPU_PRIMARY_BACKEND="ec2_batch", GPU_FAILOVER_AFTER_MIN=15,
                GPU_BATCH_REQUEST_PREFIX="batch-requests/",
                SAGEMAKER_INPUT_BUCKET=IN, SAGEMAKER_OUTPUT_BUCKET=OUT,
                SAGEMAKER_ENDPOINT_NAME="sm-main", SAGEMAKER_SAM3_ENDPOINT_NAME="sm-sam3")


def _err(code):
    return ClientError({"Error": {"Code": code}}, "op")


class FakeS3:
    def __init__(self):
        self.objects = {}   # (bucket, key) -> (body, last_modified)

    def put_object(self, Bucket, Key, Body, ContentType=None, IfNoneMatch=None):
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _err("PreconditionFailed")
        self.objects[(Bucket, Key)] = (Body, datetime.now(dt_tz.utc))

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise _err("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)][0])}

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise _err("404")
        return {"LastModified": self.objects[(Bucket, Key)][1]}

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)

    def has(self, bucket, key):
        return (bucket, key) in self.objects

    def body(self, bucket, key):
        return self.objects[(bucket, key)][0]


class FakeSageMaker:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def invoke_endpoint_async(self, **kw):
        if self.fail:
            raise _err("ServiceUnavailable")
        self.calls.append(kw)
        return {"OutputLocation": f"s3://{OUT}/{kw['InferenceId']}-sm.out",
                "FailureLocation": f"s3://{OUT}/failures/{kw['InferenceId']}-sm.out"}


@override_settings(**SETTINGS)
class TransportTests(TestCase):
    def setUp(self):
        self.s3, self.sm = FakeS3(), FakeSageMaker()
        for name, fake in (("_s3", self.s3), ("_sagemaker_runtime", self.sm)):
            p = mock.patch.object(gt, name, return_value=fake)
            p.start()
            self.addCleanup(p.stop)

    def _send(self, rid="j1", endpoint="sm-main", **kw):
        legacy = mock.Mock(side_effect=AssertionError("SageMaker must not be called"))
        return gt.send(rid, {"job_id": rid, "task": "x"}, endpoint, legacy, **kw)

    def _due(self, record):
        return datetime.fromisoformat(record["failover_at"]) + timedelta(seconds=1)

    # ── send ────────────────────────────────────────────────────────────────

    @override_settings(GPU_PRIMARY_BACKEND="sagemaker")
    def test_sagemaker_primary_runs_the_callers_own_invoke(self):
        sent = gt.send("j1", {}, "sm-main", lambda: ("s3://o/j1.out", "s3://o/f/j1.out"))
        self.assertEqual((sent.output_uri, sent.failure_uri), ("s3://o/j1.out", "s3://o/f/j1.out"))
        self.assertEqual(sent.record, {"backend": "sagemaker"})
        self.assertEqual(self.s3.objects, {})

    def test_ec2_writes_the_request_into_its_lane(self):
        sent = self._send("j1", "sm-main")
        self.assertEqual(json.loads(self.s3.body(IN, "batch-requests/main/j1.json")),
                         {"job_id": "j1", "task": "x"})
        self.assertEqual(sent.output_uri, f"s3://{OUT}/batch-output/j1.out")
        self.assertEqual(sent.failure_uri, f"s3://{OUT}/batch-failure/j1.err")
        self.assertEqual(sent.record["backend"], "ec2_batch")
        self.assertEqual(sent.record["endpoint"], "sm-main")

    def test_the_sam3_endpoint_picks_the_sam3_lane(self):
        self._send("j2", "sm-sam3")
        self.assertTrue(self.s3.has(IN, "batch-requests/sam3/j2.json"))

    # ── failover ────────────────────────────────────────────────────────────

    def test_nothing_moves_before_the_delay(self):
        rec = self._send().record
        self.assertIsNone(gt.fail_over_if_due(rec, now=timezone.now()))

    def test_a_stranded_request_moves_to_its_endpoint(self):
        rec = self._send("j3", "sm-sam3", sm_invoke={"RequestTTLSeconds": 10800}).record
        moved = gt.fail_over_if_due(rec, now=self._due(rec))
        self.assertEqual(moved.output_uri, f"s3://{OUT}/j3-sm.out")
        self.assertEqual(moved.record["backend"], "sagemaker")
        self.assertEqual(self.s3.body(OUT, "batch-output/j3.started"), gt.FAILOVER_CLAIM)
        self.assertFalse(self.s3.has(IN, "batch-requests/sam3/j3.json"))  # withdrawn
        call = self.sm.calls[0]
        self.assertEqual(call["EndpointName"], "sm-sam3")
        self.assertEqual(call["InputLocation"], f"s3://{IN}/failover/j3.json")
        self.assertEqual(call["RequestTTLSeconds"], 10800)
        self.assertEqual(call["InvocationTimeoutSeconds"], 3600)
        self.assertEqual(json.loads(self.s3.body(IN, "failover/j3.json"))["job_id"], "j3")

    def test_a_job_queued_behind_live_workers_waits(self):
        rec = self._send().record
        due = self._due(rec)
        # A live worker touched the lane a minute before the check.
        self.s3.objects[(OUT, "batch-output/lanes/main.alive")] = (b"", due - timedelta(minutes=1))
        self.assertIsNone(gt.fail_over_if_due(rec, now=due))
        self.assertEqual(self.sm.calls, [])

    def test_a_job_the_worker_started_is_never_duplicated(self):
        rec = self._send().record
        self.s3.put_object(OUT, "batch-output/j1.started", gt.WORKER_CLAIM, IfNoneMatch="*")
        moved = gt.fail_over_if_due(rec, now=self._due(rec))
        self.assertEqual(moved.output_uri, "")
        self.assertTrue(moved.record["started"])
        self.assertEqual(self.sm.calls, [])
        self.assertIsNone(gt.fail_over_if_due(moved.record, now=self._due(rec)))

    def test_a_finished_job_is_left_for_the_poller(self):
        rec = self._send().record
        self.s3.put_object(OUT, "batch-output/j1.out", b"{}")
        self.assertIsNone(gt.fail_over_if_due(rec, now=self._due(rec)))

    def test_another_process_moving_it_first_is_left_alone(self):
        rec = self._send().record
        self.s3.put_object(OUT, "batch-output/j1.started", gt.FAILOVER_CLAIM, IfNoneMatch="*")
        self.assertIsNone(gt.fail_over_if_due(rec, now=self._due(rec)))
        self.assertEqual(self.sm.calls, [])

    def test_a_failed_invoke_puts_the_job_back_on_ec2(self):
        rec = self._send().record
        self.sm.fail = True
        self.assertIsNone(gt.fail_over_if_due(rec, now=self._due(rec)))
        self.assertFalse(self.s3.has(OUT, "batch-output/j1.started"))
        self.assertTrue(self.s3.has(IN, "batch-requests/main/j1.json"))

    def test_a_sagemaker_record_never_fails_over(self):
        self.assertIsNone(gt.fail_over_if_due({"backend": "sagemaker"}))
        self.assertIsNone(gt.fail_over_if_due(None))


@override_settings(**SETTINGS)
class JobPollFailoverTests(TestCase):
    """The tracking poller moves a stranded Job and then polls the new place."""

    def setUp(self):
        self.s3, self.sm = FakeS3(), FakeSageMaker()
        for name, fake in (("_s3", self.s3), ("_sagemaker_runtime", self.sm)):
            p = mock.patch.object(gt, name, return_value=fake)
            p.start()
            self.addCleanup(p.stop)
        user = get_user_model().objects.create_user("bee")
        video = Video.objects.create(user=user, title="c", storage_key="k/c.mp4", file_size_bytes=1)
        self.sent = gt.send("modal_x", {"job_id": "modal_x"}, "sm-main",
                            mock.Mock(side_effect=AssertionError))
        self.job = Job.objects.create(
            user=user, video=video, status="processing", modal_job_id="modal_x",
            modal_call_id=self.sent.output_uri, started_at=timezone.now(),
            config={"gpu": self.sent.record, "failure_location": self.sent.failure_uri})

    def test_the_job_points_at_sagemaker_after_failover(self):
        from apps.analysis import views

        due = datetime.fromisoformat(self.sent.record["failover_at"]) + timedelta(seconds=1)
        with mock.patch("django.utils.timezone.now", return_value=due):
            self.assertTrue(views._fail_over_job(self.job))
        job = Job.objects.get(pk=self.job.pk)
        self.assertEqual(job.modal_call_id, f"s3://{OUT}/modal_x-sm.out")
        self.assertEqual(job.config["failure_location"], f"s3://{OUT}/failures/modal_x-sm.out")
        self.assertEqual(job.config["gpu"]["failed_over_from"], "ec2_batch")
