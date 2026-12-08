"""Start GPU workers for one lane's queued requests (memory/94).

Runs on every request event (EventBridge, S3 Object Created under
batch-requests/<lane>/) and every 5 minutes as a backstop. It compares the
queue's backlog with the Batch worker jobs already submitted or running, and
submits the difference, up to MAX_WORKERS. Workers exit on their own when the
queue is empty, so this never stops anything.
"""

import math
import os

import boto3

sqs = boto3.client("sqs")
batch = boto3.client("batch")

QUEUE_URL = os.environ["GPU_QUEUE_URL"]
JOB_QUEUE = os.environ["BATCH_JOB_QUEUE"]
JOB_DEFINITION = os.environ["BATCH_JOB_DEFINITION"]
JOB_NAME = os.environ.get("JOB_NAME", "beemonitor-gpu-worker")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "4"))
# Requests one worker is expected to clear before another is worth starting.
# BeeMonitor sets 1: a video runs 10 min to hours.
PER_WORKER = int(os.environ.get("REQUESTS_PER_WORKER", "1"))
ACTIVE = ("SUBMITTED", "PENDING", "RUNNABLE", "STARTING", "RUNNING")


def _backlog() -> int:
    """Waiting + in-flight messages (in-flight = a worker is running it)."""
    attrs = sqs.get_queue_attributes(
        QueueUrl=QUEUE_URL,
        AttributeNames=["ApproximateNumberOfMessages",
                        "ApproximateNumberOfMessagesNotVisible"],
    )["Attributes"]
    return (int(attrs["ApproximateNumberOfMessages"])
            + int(attrs["ApproximateNumberOfMessagesNotVisible"]))


def _active_workers() -> int:
    n = 0
    for status in ACTIVE:
        pages = batch.get_paginator("list_jobs").paginate(
            jobQueue=JOB_QUEUE, jobStatus=status)
        n += sum(len(p["jobSummaryList"]) for p in pages)
    return n


def wanted_workers(backlog: int, max_workers: int = MAX_WORKERS,
                   per_worker: int = PER_WORKER) -> int:
    return min(max_workers, math.ceil(backlog / per_worker)) if backlog > 0 else 0


def handler(event, context):
    backlog = _backlog()
    # EventBridge delivers a request event to the queue and to this function at
    # the same time, so the queue may not show it yet: count it ourselves.
    if event.get("detail-type") == "Object Created":
        backlog = max(backlog, 1)
    active = _active_workers()
    wanted = wanted_workers(backlog)
    start = max(0, wanted - active)
    for _ in range(start):
        batch.submit_job(jobName=JOB_NAME, jobQueue=JOB_QUEUE,
                         jobDefinition=JOB_DEFINITION)
    print(f"backlog={backlog} active={active} wanted={wanted} started={start}")
    return {"backlog": backlog, "active": active, "started": start}
