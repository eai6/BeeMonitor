"""Where a GPU request runs: EC2 through AWS Batch, or SageMaker async (memory/94).

Every GPU call site (tracking, annotate render, transcode, pre-annotate,
sampling) sends through ``send``. Each still owns its SageMaker invoke code and
passes it in as a callable: with ``GPU_PRIMARY_BACKEND=sagemaker`` that code runs
exactly as before and nothing else happens.

With ``ec2_batch`` the same payload JSON goes to
``s3://<input>/batch-requests/<lane>/<request_id>.json``. The lane's worker
(sagemaker_backend/batch_worker.py) writes
``s3://<output>/batch-output/<request_id>.out`` or ``batch-failure/<request_id>.err``,
so the callers' pollers read the result exactly as they read SageMaker's.

``send`` returns a small JSON *record* the caller stores beside its output URI.
Its pollers call ``fail_over_if_due(record)`` while no result has landed. That
moves the request to the matching SageMaker endpoint, once, when:

  * it has waited ``GPU_FAILOVER_AFTER_MIN``, and
  * no worker has claimed it (``batch-output/<id>.started``), and
  * its lane has shown no sign of life for that long either
    (``batch-output/lanes/<lane>.alive``): a job queued behind busy workers
    waits for them; only a lane that got no EC2 capacity fails over.

Moving a job is a race with the worker, settled by S3: both create
``<id>.started`` with If-None-Match, and only one create succeeds. The worker
writes "worker", failover writes "failover". A job that has started is never
duplicated.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Callable

from django.conf import settings
from django.utils import timezone
from django.utils.dateparse import parse_datetime

logger = logging.getLogger(__name__)

EC2 = "ec2_batch"
SAGEMAKER = "sagemaker"
OUTPUT_PREFIX = "batch-output/"
FAILURE_PREFIX = "batch-failure/"
WORKER_CLAIM = b"worker"
FAILOVER_CLAIM = b"failover"
# SageMaker async's maximum; the callers' own invokes use it too.
DEFAULT_SM_INVOKE = {"InvocationTimeoutSeconds": 3600}
_MISSING = {"NoSuchKey", "404", "NotFound"}
_TAKEN = {"PreconditionFailed", "412", "ConditionalRequestConflict", "409"}


@dataclass
class Sent:
    output_uri: str
    failure_uri: str
    record: dict = field(default_factory=dict)


def primary() -> str:
    return EC2 if getattr(settings, "GPU_PRIMARY_BACKEND", SAGEMAKER) == EC2 else SAGEMAKER


def lane_for(endpoint: str) -> str:
    """``sam3`` exactly where the SAM 3 endpoint was picked, else ``main``."""
    sam3 = getattr(settings, "SAGEMAKER_SAM3_ENDPOINT_NAME", "")
    return "sam3" if sam3 and endpoint == sam3 else "main"


def _s3():
    import boto3
    from botocore.config import Config
    return boto3.client("s3", region_name=getattr(settings, "AWS_REGION", "us-east-1"),
                        config=Config(connect_timeout=10, read_timeout=60,
                                      retries={"mode": "adaptive", "max_attempts": 5}))


def _sagemaker_runtime():
    import boto3
    from botocore.config import Config
    return boto3.client("sagemaker-runtime",
                        region_name=getattr(settings, "AWS_REGION", "us-east-1"),
                        config=Config(connect_timeout=10, read_timeout=60,
                                      retries={"mode": "adaptive", "max_attempts": 5}))


def _code(exc) -> str:
    return str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))


def _buckets() -> tuple[str, str]:
    inp = settings.SAGEMAKER_INPUT_BUCKET
    out = settings.SAGEMAKER_OUTPUT_BUCKET
    if not inp or not out:
        raise RuntimeError("SAGEMAKER_INPUT_BUCKET and SAGEMAKER_OUTPUT_BUCKET must be set")
    return inp, out


def send(request_id: str, payload: dict, endpoint: str,
         sagemaker: Callable[[], tuple[str, str]], *, sm_invoke: dict | None = None) -> Sent:
    """Send one GPU request on the primary backend.

    ``request_id`` names the result files (``<request_id>.out``) and must be
    unique and slash-free. ``endpoint`` is the SageMaker endpoint the request
    would use, which picks the lane and is the failover target. ``sagemaker``
    is the caller's own invoke, returning (output_uri, failure_uri).
    ``sm_invoke`` are extra invoke_endpoint_async arguments for failover.
    """
    if primary() != EC2:
        out, fail = sagemaker()
        return Sent(out, fail or "", {"backend": SAGEMAKER})

    if "/" in request_id:
        raise ValueError(f"request id {request_id!r} must not contain '/'")
    inp, out = _buckets()
    lane = lane_for(endpoint)
    key = f"{settings.GPU_BATCH_REQUEST_PREFIX}{lane}/{request_id}.json"
    _s3().put_object(Bucket=inp, Key=key, Body=json.dumps(payload).encode("utf-8"),
                     ContentType="application/json")
    failover_at = timezone.now() + timedelta(minutes=settings.GPU_FAILOVER_AFTER_MIN)
    record = {
        "backend": EC2, "request_id": request_id, "lane": lane, "endpoint": endpoint,
        "request_key": key, "failover_at": failover_at.isoformat(),
        "sm_invoke": {**DEFAULT_SM_INVOKE, **(sm_invoke or {})},
    }
    return Sent(f"s3://{out}/{OUTPUT_PREFIX}{request_id}.out",
                f"s3://{out}/{FAILURE_PREFIX}{request_id}.err", record)


@dataclass
class Moved:
    """What a poller stores after ``fail_over_if_due``. ``output_uri`` is empty
    when only the record changed (the worker has the job; stop checking)."""
    record: dict
    output_uri: str = ""
    failure_uri: str = ""


def _exists(s3, bucket, key) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception as exc:  # noqa: BLE001
        if _code(exc) in _MISSING:
            return False
        raise


def _lane_quiet(s3, bucket, lane, since) -> bool:
    """No worker in this lane has touched its .alive marker since ``since``."""
    try:
        head = s3.head_object(Bucket=bucket, Key=f"{OUTPUT_PREFIX}lanes/{lane}.alive")
    except Exception as exc:  # noqa: BLE001
        if _code(exc) in _MISSING:
            return True
        raise
    return head["LastModified"] < since


def fail_over_if_due(record: dict | None, now=None) -> Moved | None:
    """Move an EC2 request nobody picked up to SageMaker. None = nothing to do.

    Safe to call on every poll and from several processes at once: the S3
    claim lets exactly one of them (or the worker) have the job.
    """
    if not record or record.get("backend") != EC2 or record.get("started"):
        return None
    now = now or timezone.now()
    due = parse_datetime(record.get("failover_at") or "")
    if due is None or now < due:
        return None
    inp, out = _buckets()
    rid = record["request_id"]
    s3 = _s3()
    if (_exists(s3, out, f"{OUTPUT_PREFIX}{rid}.out")
            or _exists(s3, out, f"{FAILURE_PREFIX}{rid}.err")):
        return None  # a result is there: the poller reads it
    quiet_since = now - timedelta(minutes=settings.GPU_FAILOVER_AFTER_MIN)
    if not _lane_quiet(s3, out, record["lane"], quiet_since):
        return None  # workers are up and busy: it is queued, not stranded

    try:
        body = s3.get_object(Bucket=inp, Key=record["request_key"])["Body"].read()
    except Exception as exc:  # noqa: BLE001
        if _code(exc) in _MISSING:
            return None  # withdrawn (cancelled) or expired: nothing to move
        raise

    claim_key = f"{OUTPUT_PREFIX}{rid}.started"
    try:
        s3.put_object(Bucket=out, Key=claim_key, Body=FAILOVER_CLAIM,
                      ContentType="text/plain", IfNoneMatch="*")
    except Exception as exc:  # noqa: BLE001
        if _code(exc) not in _TAKEN:
            raise
        # Taken. By a worker: it runs there, stop checking. By another web
        # process's failover: that process updates the record.
        try:
            held = s3.get_object(Bucket=out, Key=claim_key)["Body"].read().strip()
        except Exception:  # noqa: BLE001
            return None
        if held == FAILOVER_CLAIM:
            return None
        logger.info("gpu %s: picked up on EC2 (%s lane)", rid, record["lane"])
        return Moved({**record, "started": True})

    # Ours. Withdraw the request (a late worker finds the claim and skips it
    # anyway) and invoke SageMaker with the same payload.
    try:
        s3.delete_object(Bucket=inp, Key=record["request_key"])
        sm_key = f"failover/{rid}.json"
        s3.put_object(Bucket=inp, Key=sm_key, Body=body, ContentType="application/json")
        resp = _sagemaker_runtime().invoke_endpoint_async(
            EndpointName=record["endpoint"], InputLocation=f"s3://{inp}/{sm_key}",
            ContentType="application/json", InferenceId=rid,
            **(record.get("sm_invoke") or DEFAULT_SM_INVOKE))
    except Exception:
        # Put it back on EC2: drop our claim, restore the request. The next
        # poll tries again.
        logger.exception("gpu %s: failover to %s failed; left on EC2", rid, record["endpoint"])
        try:
            s3.delete_object(Bucket=out, Key=claim_key)
            s3.put_object(Bucket=inp, Key=record["request_key"], Body=body,
                          ContentType="application/json")
        except Exception:  # noqa: BLE001
            logger.exception("gpu %s: could not restore the EC2 request", rid)
        return None

    output_uri = resp["OutputLocation"]
    failure_uri = resp.get("FailureLocation") or output_uri.replace(".out", ".failure")
    logger.warning("gpu %s: no EC2 capacity in the %s lane after %s min; moved to %s",
                   rid, record["lane"], settings.GPU_FAILOVER_AFTER_MIN, record["endpoint"])
    return Moved({"backend": SAGEMAKER, "failed_over_from": EC2, "request_id": rid,
                  "lane": record["lane"], "endpoint": record["endpoint"],
                  "failed_over_at": now.isoformat()},
                 output_uri, failure_uri)
