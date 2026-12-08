"""The EC2 Batch worker (memory/94): message parsing, skip rules, the claim.

S3 is an in-memory fake with conditional puts, so the claim race is tested
without AWS and without depending on moto's If-None-Match support.
"""

import importlib.util
import io
import json
import sys
from pathlib import Path
from unittest import mock

import pytest
from botocore.exceptions import ClientError

_BACKEND = Path(__file__).resolve().parents[2] / "sagemaker_backend"
sys.path.insert(0, str(_BACKEND))  # batch_worker does `import inference`
try:
    _spec = importlib.util.spec_from_file_location("sm_batch_worker", _BACKEND / "batch_worker.py")
    bw = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(bw)
finally:
    sys.path.remove(str(_BACKEND))

IN, OUT = "in-bucket", "out-bucket"
KEY = "batch-requests/sam3/pl_abc-c1.json"
JOB = "pl_abc-c1"
PAYLOAD = {"job_id": JOB, "user_id": 1, "video_blob_path": "v.mp4"}


def _err(code, op):
    return ClientError({"Error": {"Code": code}}, op)


class FakeS3:
    def __init__(self, deny_missing=False):
        self.objects = {}
        self.deny_missing = deny_missing  # no s3:ListBucket: missing reads as 403

    def put_object(self, Bucket, Key, Body, ContentType=None, IfNoneMatch=None):
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _err("PreconditionFailed", "PutObject")
        self.objects[(Bucket, Key)] = Body if isinstance(Body, bytes) else Body.encode()

    def _missing(self, op):
        return _err("AccessDenied" if self.deny_missing else "NoSuchKey", op)

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise self._missing("GetObject")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise _err("404", "HeadObject")
        return {}


class Engine:
    def __init__(self):
        self.cleaned = []

    def cleanup(self, job_id):
        self.cleaned.append(job_id)


@pytest.fixture
def s3():
    fake = FakeS3()
    fake.put_object(IN, KEY, json.dumps(PAYLOAD))
    with mock.patch.dict(bw._clients, {"s3": fake}):
        yield fake


def _run(s3, predict=None):
    engine = Engine()
    predict = predict or (lambda payload, eng: {"status": "completed", "job_id": payload["job_id"]})
    with mock.patch.object(bw.inference, "predict_fn", side_effect=predict) as p:
        outcome = bw.run_one(engine, OUT, IN, KEY)
    return outcome, p, engine


# ── Messages ─────────────────────────────────────────────────────────────────

def test_job_id_is_the_file_name_under_the_lane():
    assert bw.job_id_of("batch-requests/main/42.json") == "42"
    assert bw.job_id_of(KEY) == JOB


def test_an_eventbridge_event_yields_its_request():
    body = json.dumps({"detail-type": "Object Created",
                       "detail": {"bucket": {"name": IN}, "object": {"key": KEY}}})
    assert bw.requests_in(body) == [(IN, KEY)]


def test_an_s3_notification_is_accepted_and_unquoted():
    body = json.dumps({"Records": [{"s3": {"bucket": {"name": IN},
                                          "object": {"key": "batch-requests/main/a+b.json"}}}]})
    assert bw.requests_in(body) == [(IN, "batch-requests/main/a b.json")]


@pytest.mark.parametrize("body", [
    "not json",
    json.dumps({"Event": "s3:TestEvent"}),
    json.dumps({"detail": {"bucket": {"name": IN}, "object": {"key": "other/x.json"}}}),
    json.dumps([1, 2]),
])
def test_messages_that_are_not_requests_are_ignored(body):
    assert bw.requests_in(body) == []


# ── Running a job ────────────────────────────────────────────────────────────

def test_a_job_runs_and_writes_the_sagemaker_output(s3):
    outcome, predict, engine = _run(s3)
    assert outcome == "ran"
    predict.assert_called_once()
    assert json.loads(s3.objects[(OUT, f"batch-output/{JOB}.out")]) == {
        "status": "completed", "job_id": JOB}
    assert s3.objects[(OUT, f"batch-output/{JOB}.started")] == bw.WORKER_CLAIM
    assert engine.cleaned == [JOB]


def test_a_handler_error_becomes_the_failure_file(s3):
    def boom(payload, eng):
        raise RuntimeError("CUDA out of memory")
    outcome, _, engine = _run(s3, boom)
    assert outcome == "failed"
    assert s3.objects[(OUT, f"batch-failure/{JOB}.err")] == b"CUDA out of memory"
    assert (OUT, f"batch-output/{JOB}.out") not in s3.objects
    assert engine.cleaned == [JOB]


def test_a_repeat_delivery_of_a_finished_job_is_skipped(s3):
    s3.put_object(OUT, f"batch-output/{JOB}.out", b"{}")
    outcome, predict, _ = _run(s3)
    assert outcome == "done-already"
    predict.assert_not_called()


def test_a_withdrawn_request_is_skipped(s3):
    del s3.objects[(IN, KEY)]
    outcome, predict, _ = _run(s3)
    assert outcome == "withdrawn"
    predict.assert_not_called()
    assert (OUT, f"batch-failure/{JOB}.err") not in s3.objects


def test_access_denied_on_the_request_fails_the_job_instead_of_crashing(s3):
    del s3.objects[(IN, KEY)]
    s3.deny_missing = True
    outcome, predict, _ = _run(s3)
    assert outcome == "unreadable"
    predict.assert_not_called()
    assert b"access denied" in s3.objects[(OUT, f"batch-failure/{JOB}.err")]


# ── The claim ────────────────────────────────────────────────────────────────

def test_a_job_failover_claimed_first_is_not_run(s3):
    s3.put_object(OUT, f"batch-output/{JOB}.started", bw.FAILOVER_CLAIM, IfNoneMatch="*")
    outcome, predict, _ = _run(s3)
    assert outcome == "failed-over"
    predict.assert_not_called()


def test_a_job_a_crashed_worker_claimed_runs_again(s3):
    s3.put_object(OUT, f"batch-output/{JOB}.started", bw.WORKER_CLAIM, IfNoneMatch="*")
    outcome, predict, _ = _run(s3)
    assert outcome == "ran"
    predict.assert_called_once()


def test_failover_cannot_claim_a_job_the_worker_started(s3):
    """What Django's failover will do (Phase 3): the same conditional create."""
    assert bw.claim(OUT, JOB) is True
    with pytest.raises(ClientError) as exc:
        s3.put_object(OUT, f"batch-output/{JOB}.started", bw.FAILOVER_CLAIM, IfNoneMatch="*")
    assert exc.value.response["Error"]["Code"] == "PreconditionFailed"


# ── The lane's sign of life ──────────────────────────────────────────────────

def test_the_lane_marker_is_touched_at_most_once_a_minute(s3):
    alive = bw._Alive(OUT, "sam3")
    with mock.patch.object(s3, "put_object", wraps=s3.put_object) as put:
        alive.touch(force=True)
        alive.touch()
        alive.touch()
    assert put.call_count == 1
    assert (OUT, "batch-output/lanes/sam3.alive") in s3.objects
