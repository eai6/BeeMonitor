"""EC2 GPU worker for AWS Batch (memory/94, ported from EcoMorph).

Same image and the same inference handler as the SageMaker endpoints, run as a
queue worker instead of an HTTP server:

    Django puts  s3://<input>/batch-requests/<lane>/<job_id>.json
    S3 event  -> EventBridge -> SQS for that lane (GPU_QUEUE_URL)
    this loop -> inference.input_fn / predict_fn / output_fn
              -> s3://<output>/batch-output/<job_id>.out   (the JSON SageMaker writes)
                 s3://<output>/batch-failure/<job_id>.err  (error text, as SageMaker's)

The request body is the SageMaker async payload byte for byte, and Django polls
the two result keys with the code it already uses for SageMaker.

Before it runs a job the worker claims it by creating
``batch-output/<job_id>.started`` with a conditional put (If-None-Match: *).
Django's failover claims the same key the same way, with the body "failover",
before it moves a job to SageMaker. S3 lets only one of those creates succeed,
so a job is either run here or moved, never both. A long video that has
started is never sent to SageMaker a second time. A worker that finds its own
kind of claim already there is a repeat delivery after a crash, and runs the job.

While it is up the worker touches ``batch-output/lanes/<lane>.alive`` about once
a minute. Failover only moves a job when its lane has shown no sign of life for
the failover delay: a job queued behind busy workers waits for them, and only a
lane that got no capacity at all sends its jobs to SageMaker.

The engine loads once. The worker exits after IDLE_EXIT_S with an empty queue,
so AWS Batch terminates the instance and cost goes back to zero.

Run in the container as:  python /opt/program/batch_worker.py
"""

import json
import logging
import os
import sys
import threading
import time
import urllib.parse

import boto3
from botocore.exceptions import ClientError

import inference

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("beemonitor.batch_worker")

REQUEST_PREFIX = "batch-requests/"
OUTPUT_PREFIX = "batch-output/"
FAILURE_PREFIX = "batch-failure/"
# The claim body. Django's failover writes FAILOVER_CLAIM; anything else is a worker's.
WORKER_CLAIM = b"worker"
FAILOVER_CLAIM = b"failover"
IDLE_EXIT_S = int(os.environ.get("IDLE_EXIT_S", "180"))
# SQS hides a received message for this long. The heartbeat keeps extending it
# while a job runs, so a long video is never handed to a second worker, and a
# crashed worker's job comes back within this window.
VISIBILITY_S = 300
HEARTBEAT_S = 120
# How often the lane's .alive marker is refreshed (Django reads its age).
ALIVE_EVERY_S = 60

_clients = {}


def _client(name):
    if name not in _clients:
        _clients[name] = boto3.client(name)
    return _clients[name]


def _code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


def job_id_of(key: str) -> str:
    """batch-requests/<lane>/<job_id>.json -> <job_id> (the file name)."""
    name = key.rsplit("/", 1)[-1]
    return name[:-5] if name.endswith(".json") else name


def requests_in(body: str):
    """(bucket, key) pairs from a queue message.

    Messages arrive through EventBridge ("Object Created" events); a direct S3
    event notification is accepted too.
    """
    try:
        event = json.loads(body)
    except json.JSONDecodeError:
        logger.warning("Skipping a message that isn't JSON")
        return []
    if not isinstance(event, dict) or event.get("Event") == "s3:TestEvent":
        return []
    detail = event.get("detail")
    if isinstance(detail, dict):
        bucket = detail.get("bucket", {}).get("name")
        key = detail.get("object", {}).get("key", "")
        return [(bucket, key)] if bucket and key.startswith(REQUEST_PREFIX) else []
    out = []
    for rec in event.get("Records", []):
        s3rec = rec.get("s3", {})
        bucket = s3rec.get("bucket", {}).get("name")
        key = urllib.parse.unquote_plus(s3rec.get("object", {}).get("key", ""))
        if bucket and key.startswith(REQUEST_PREFIX):
            out.append((bucket, key))
    return out


def _exists(bucket: str, key: str) -> bool:
    try:
        _client("s3").head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def claim(output_bucket: str, job: str) -> bool:
    """Claim the job for this worker. False when failover has already moved it."""
    s3 = _client("s3")
    key = f"{OUTPUT_PREFIX}{job}.started"
    for _ in range(3):
        try:
            s3.put_object(Bucket=output_bucket, Key=key, Body=WORKER_CLAIM,
                          ContentType="text/plain", IfNoneMatch="*")
            return True
        except ClientError as exc:
            # 409: another create of the same key is in flight. Look again.
            if _code(exc) not in ("PreconditionFailed", "412",
                                  "ConditionalRequestConflict", "409"):
                raise
        try:
            held = s3.get_object(Bucket=output_bucket, Key=key)["Body"].read()
        except ClientError as exc:
            if _code(exc) in ("NoSuchKey", "404"):
                continue
            raise
        # A worker's claim is a repeat delivery after a crash: run it again.
        return held.strip() != FAILOVER_CLAIM
    raise RuntimeError(f"{job}: could not claim {key}")


class _Alive:
    """The lane's sign of life: batch-output/lanes/<lane>.alive, at most once
    per ALIVE_EVERY_S. Best-effort: a failed touch only risks an early failover."""

    def __init__(self, output_bucket: str, lane: str):
        self.bucket = output_bucket
        self.key = f"{OUTPUT_PREFIX}lanes/{lane}.alive"
        self.last = 0.0
        self.lock = threading.Lock()

    def touch(self, force: bool = False) -> None:
        with self.lock:
            if not force and time.time() - self.last < ALIVE_EVERY_S:
                return
            self.last = time.time()
        try:
            _client("s3").put_object(Bucket=self.bucket, Key=self.key, Body=b"",
                                     ContentType="text/plain")
        except Exception:  # noqa: BLE001
            logger.warning("Could not touch %s", self.key, exc_info=True)


class _Heartbeat:
    """Extend a message's visibility while its job runs, and keep the lane alive."""

    def __init__(self, queue_url: str, receipt: str, alive=None):
        self.queue_url = queue_url
        self.receipt = receipt
        self.alive = alive
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.wait(ALIVE_EVERY_S):
            if self.alive is not None:
                self.alive.touch()
            if time.time() - self.last_extend < HEARTBEAT_S:
                continue
            self.last_extend = time.time()
            try:
                _client("sqs").change_message_visibility(
                    QueueUrl=self.queue_url, ReceiptHandle=self.receipt,
                    VisibilityTimeout=VISIBILITY_S,
                )
            except ClientError:
                logger.exception("Visibility heartbeat failed")

    def __enter__(self):
        self.last_extend = time.time()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        return False


def _fail(output_bucket: str, job: str, message: str) -> None:
    _client("s3").put_object(Bucket=output_bucket, Key=f"{FAILURE_PREFIX}{job}.err",
                             Body=message.encode("utf-8"), ContentType="text/plain")


def run_one(engine, output_bucket: str, bucket: str, key: str) -> str:
    """Run one request. Returns what happened, for the log and the tests."""
    s3 = _client("s3")
    job = job_id_of(key)
    out_key = f"{OUTPUT_PREFIX}{job}.out"
    if _exists(output_bucket, out_key):
        logger.info("%s: already done, skipping a repeat delivery", job)
        return "done-already"
    if not claim(output_bucket, job):
        logger.info("%s: moved to SageMaker by failover, skipping", job)
        return "failed-over"
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        code = _code(exc)
        if code in ("NoSuchKey", "404"):
            # Django deleted the request: the job was cancelled or moved.
            logger.info("%s: request withdrawn, skipping", job)
            return "withdrawn"
        if code in ("AccessDenied", "403"):
            # Without s3:ListBucket a deleted key reads as AccessDenied, not
            # NoSuchKey. Either way this worker can't run it: say so in the
            # failure file instead of crashing into the dead-letter queue.
            logger.error("%s: access denied reading %s", job, key)
            _fail(output_bucket, job, f"Batch worker could not read {key}: access denied")
            return "unreadable"
        raise

    t0 = time.time()
    try:
        payload = inference.input_fn(body, inference.JSON_CONTENT_TYPE)
        prediction = inference.predict_fn(payload, engine)
        result, _ = inference.output_fn(prediction, inference.JSON_CONTENT_TYPE)
        s3.put_object(Bucket=output_bucket, Key=out_key, Body=result.encode("utf-8"),
                      ContentType="application/json")
        logger.info("%s: done in %.1fs", job, time.time() - t0)
        return "ran"
    except Exception as exc:  # noqa: BLE001 — report it to Django, keep the worker alive
        logger.exception("%s: failed", job)
        _fail(output_bucket, job, str(exc))
        return "failed"
    finally:
        # A long-lived worker serves job after job: files left in the work dir
        # filled the disk once already (inference.py, "No space left on device").
        # predict_fn cleans up a tracking run; this covers anything else.
        cleanup = getattr(engine, "cleanup", None)
        if cleanup is not None:
            try:
                cleanup(job)
            except Exception:  # noqa: BLE001
                logger.warning("%s: could not clean up", job, exc_info=True)


def main() -> int:
    queue_url = os.environ["GPU_QUEUE_URL"]
    output_bucket = os.environ["SM_OUTPUT_BUCKET"]
    alive = _Alive(output_bucket, os.environ.get("GPU_LANE", "main"))
    sqs = _client("sqs")

    logger.info("Loading inference engine ...")
    t0 = time.time()
    engine = inference.model_fn()
    logger.info("Engine ready in %.1fs", time.time() - t0)

    idle_since = time.time()
    alive.touch(force=True)
    while True:
        alive.touch()
        resp = sqs.receive_message(
            QueueUrl=queue_url, MaxNumberOfMessages=1, WaitTimeSeconds=20,
            VisibilityTimeout=VISIBILITY_S,
        )
        messages = resp.get("Messages", [])
        if not messages:
            if time.time() - idle_since >= IDLE_EXIT_S:
                logger.info("Queue empty for %ss, exiting", IDLE_EXIT_S)
                return 0
            continue
        msg = messages[0]
        with _Heartbeat(queue_url, msg["ReceiptHandle"], alive):
            for bucket, key in requests_in(msg["Body"]):
                run_one(engine, output_bucket, bucket, key)
        sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=msg["ReceiptHandle"])
        idle_since = time.time()


if __name__ == "__main__":
    sys.exit(main())
