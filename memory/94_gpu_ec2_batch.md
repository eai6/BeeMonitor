# 94 · GPU jobs on EC2 via AWS Batch, SageMaker as failover

Status (2026-12-08): **live.** Image 0925075 on both endpoints and both lanes;
gpu-batch stack up; smoke test passed on both lanes (~5 min request → result
incl. cold start; sam3 got a g6.2xlarge, main a g4dn.xlarge; both idled out);
web flipped to `ec2_batch` at ~14:38 ET. Still to do from Phase 4: one real
10-min clip per lane, then 5–10 clips (scaling, idle exit, no false failovers).
- Phase 1: `sagemaker_backend/batch_worker.py`, COPY in `Dockerfile.gpu`,
  `cloud/tests/test_batch_worker.py`.
- Phase 2: `infra/aws-gpu-batch/` (both lanes, scaler Lambda).
- Phase 3: `beemonitor_web/apps/analysis/gpu_transport.py` + the 5 call sites
  and their pollers, settings, web env, Django IAM (in the SageMaker stack's
  `django-invoke` policy). Tests: `apps/analysis/test_gpu_transport.py`.

## Problem
Both GPU endpoints depend on SageMaker's ml.* GPU pool. On 2026-12-08,
`beemonitor-sm-dev-sam3` asked for an ml.g5.xlarge at 10:27 and still had none
at 12:10, so every SAM 3 job (tracking, pre-annotate, sampling) was stuck.
EcoMorph hit the same shortage on 2026-12-07 and moved its GPU work to plain EC2
through AWS Batch (bigger pool, many instance types and AZs); live since
2026-12-07. This copies that design. SageMaker stays as the automatic failover.

## Reference implementation (read it, don't import it)
EcoMorph repo `/Users/edwardamoah/Documents/GitHub/EcoMorph`:
- `gpu_batch/infra/__main__.py`: Pulumi stack (SQS + DLQ, S3→EventBridge,
  Batch compute env, job queue, job def, scaler Lambda, 5-min tick)
- `gpu_batch/infra/scaler/lambda_function.py`: starts workers for the backlog
- `gpu_batch/infra/Pulumi.dev.yaml`: instance-type list, max-workers
- `sagemaker_backend/batch_worker.py`: the worker ported here
- `apps/cloud/analysis/services.py`: failover (`_should_fail_over`,
  `fail_over`, `_FAILOVER_TO`), plus its `memory/gpu_ec2_batch_plan.md` and
  `memory/gpu_failover_plan.md`

## Current state (audit, 2026-12-08)
- Endpoints in `infra/aws-sagemaker/__main__.py`: main `beemonitor-sm-dev`
  (ml.g4dn.xlarge) and `beemonitor-sm-dev-sam3` (ml.g5.xlarge). Same image,
  `sagemaker_backend/Dockerfile.gpu` (SAM 3 + BioCLIP baked in, HF offline).
  Both scale to zero (HasBacklogWithoutCapacity). Max capacity 4 each.
- Container: `serve.py` (Flask) → `inference.py` `model_fn` / `input_fn` /
  `predict_fn` (dispatches on `task`) / `output_fn`. Pipeline errors come back
  as `{"status":"failed"}`. Cancellation is a marker in the processed bucket,
  polled every 15 s. `sample_label` writes its own result file.
- Django calls SageMaker on 5 paths: `analysis/views.py` `_launch_gpu` (via
  `_put_inference_payload` + `_invoke_endpoint_async`), annotate render,
  `videos/transcode.py`, `annotations/views.py` (pre-annotate),
  `annotations/sampling_remote.py`. `Job.modal_call_id` stores the **output
  URI**, `config["failure_location"]` the failure URI.
  `_poll_sagemaker_results` just GETs those URIs.
- YOLO tracking is **CPU-bound** (~1–4.5 GB GPU, ~616 s per 10-min clip on a
  T4). SAM 3 needs a 24 GB GPU, one job per GPU (2026-09-09: 9 of 12 failed
  packed 3 per g5).
- Input bucket `beemonitor-sm-dev-input-<acct>` has no notification config, so
  EventBridge delivery clashes with nothing.
- Shared quota: "Running On-Demand G and VT instances" 768 vCPU with EcoMorph;
  both stacks at max workers use < 150.

## Target design
```
Django puts s3://beemonitor-sm-dev-input-<acct>/batch-requests/<lane>/<job_id>.json
  S3 Object Created → EventBridge rule per lane
     → SQS queue per lane (+ DLQ, maxReceiveCount 3)
     → scaler Lambda per lane → batch:SubmitJob
  Batch compute env per lane (EC2 on-demand, min 0) → worker = SAME image,
     `python /opt/program/batch_worker.py`
  → s3://beemonitor-sm-dev-output-<acct>/batch-output/<job_id>.out
    (failures: batch-failure/<job_id>.err; claim: batch-output/<job_id>.started)
  queue empty IDLE_EXIT_S (180) → worker exits → instance terminates
```
| Lane | Replaces | Instance types (cheapest first) | Job resources |
|---|---|---|---|
| `main` | beemonitor-sm-dev | g4dn.xlarge, g4dn.2xlarge, g6.xlarge, g5.xlarge, g6.2xlarge, g5.2xlarge | 1 GPU, 3 vCPU, 14000 MiB |
| `sam3` | beemonitor-sm-dev-sam3 | g6.xlarge, g5.xlarge, g6.2xlarge, g5.2xlarge, g6e.xlarge, g6.4xlarge, g5.4xlarge, gr6.4xlarge, g6e.2xlarge (all ≥ 24 GB GPU) | 1 GPU, 3 vCPU, 14000 MiB |

- One job per worker, one worker per GPU. Max-workers 4 per lane to start.
- No g7/g7e: the image is CUDA 12.6, no Blackwell kernels.
- Scale to zero only. **No warm instances, no min ≥ 1.**
- Request and result JSON are byte-identical to the SageMaker async path.

## The claim (decided in Phase 1, replaces the plan's plain "started" marker)
A plain marker races: failover could check "no marker", the worker could then
start, and the job would run twice. Both sides instead **create**
`batch-output/<job_id>.started` with a conditional put (`IfNoneMatch="*"`);
S3 lets exactly one succeed.
- Worker: body `worker`. On 412 it reads the marker: `failover` → skip;
  `worker` → a repeat delivery after a crash, run it again.
- Django failover (Phase 3): put body `failover` with `IfNoneMatch="*"`.
  Success → it owns the job: delete the request, invoke SageMaker, update
  `modal_call_id` / `failure_location` / `backend`. 412 → the worker has it;
  never move it.
- Django's App Runner role therefore also needs **PutObject on
  `batch-output/*.started`** (output bucket), besides the IAM below.
- Cancel stays as today (the processed-bucket marker) plus deleting the request;
  a worker that finds the request gone skips it.
- A 403 on the request GET (no ListBucket) writes `.err` instead of crashing
  into the DLQ. The job role still gets prefix-scoped ListBucket.
- `boto3>=1.35.16` in `requirements.gpu.txt` for `IfNoneMatch`.

## The lane's sign of life (decided in Phase 3)
A 15-min timer alone fails over jobs that are only queued: 6 in flight on 4
workers means clips 5–6 wait 10+ min behind running ones. So the worker touches
`batch-output/lanes/<lane>.alive` about once a minute while up (env
`GPU_LANE`), and Django fails a job over only when **all** hold:
waited `GPU_FAILOVER_AFTER_MIN`, no `.out`/`.err`, lane `.alive` older than
`GPU_FAILOVER_AFTER_MIN` (or missing), and the failover claim wins.
Failover = "EC2 got no capacity", never "EC2 is busy".

## Django transport (as built)
- `gpu_transport.send(request_id, payload, endpoint, sagemaker_callable,
  sm_invoke=...)`. With `sagemaker` primary it just runs the caller's own
  invoke (unchanged code). With `ec2_batch` it writes the request and returns
  the batch `.out`/`.err` URIs plus a JSON record (`backend`, `lane`,
  `endpoint`, `request_key`, `failover_at`, `sm_invoke`).
- Records live in existing JSON fields, no migration: `Job.config["gpu"]`,
  chunk dicts `["gpu"]`, `Job.config["annotate"]["gpu"]`,
  `Video.metadata["transcode"]["gpu"]`, `PreAnnotationTask.params["gpu"]`,
  `SamplingBatch.params["gpu"]`. `backend` there is the billing split.
- `fail_over_if_due(record)` is called by each poller when no result has
  landed. On a win: delete the request, copy the payload to
  `<input>/failover/<id>.json`, invoke the endpoint with `sm_invoke`. If the
  invoke fails, it drops its claim and restores the request (retries next poll).
- Pre-annotate: on EC2 writing the request is the send, so the cancel re-check
  runs before it. A cancel after that is the documented "result discarded".
- Cancel needs nothing new: the worker runs `predict_fn`, which honours the
  processed-bucket cancel marker (memory/49).

## Infra: new Pulumi project `infra/aws-gpu-batch/` (Phase 2)
Port EcoMorph's stack, looping over lanes `["main", "sam3"]`. Use the SageMaker
stack's buckets and ECR image **by name**; create neither.
- default VPC public subnets, public IP, SG with no inbound (no NAT)
- launch template root ≥ 100 GB gp3, iops 8000, throughput 1000 (image ~9.7 GB;
  the pull dominates cold start)
- `ECS_AL2023_NVIDIA` AMI, `BEST_FIT_PROGRESSIVE`, `ignore_changes` on
  `desiredVcpus`
- job queue `job_state_time_limit_actions`: CANCEL RUNNABLE after 1200 s,
  reason `CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY`
- job def: command `python /opt/program/batch_worker.py`; retry 2 attempts,
  attempt timeout **6 h**; env `GPU_QUEUE_URL`, `SM_OUTPUT_BUCKET`,
  `IDLE_EXIT_S`, plus the SageMaker Model's env (`AWS_S3_BUCKET_RAW_VIDEOS`,
  `_PROCESSED`, `_MODELS`, `_USER_CONFIGS`, `AWS_REGION`)
- job role = the SageMaker execution role's S3 rights + SQS
  receive/delete/change-visibility on its lane queue + `s3:ListBucket` on the
  input bucket (prefix-scoped)
- SQS visibility 300 s, extended by the worker heartbeat (every 120 s)
- scaler counts the triggering event as backlog ≥ 1, plus a 5-min tick
- the one `aws.s3.BucketNotification(eventbridge=True)` on the input bucket
  lives in this stack; note that in the SageMaker stack
- `image-tag` = the SageMaker stack's tag; deploy stays manual

## Django (Phase 3): confirm with the user before editing settings or web infra
- Settings: `GPU_PRIMARY_BACKEND` (`ec2_batch` | `sagemaker`, default
  `sagemaker`), `GPU_FAILOVER_AFTER_MIN` (15), `GPU_BATCH_REQUEST_PREFIX`.
  Wire in `infra/aws/__main__.py` next to the other GPU env.
- One transport function for all 5 call paths. `ec2_batch`: put the payload at
  `batch-requests/<lane>/<job_id>.json` (lane `sam3` exactly where the SAM 3
  endpoint is picked today), `modal_call_id = s3://<output>/batch-output/<id>.out`,
  `failure_location = s3://<output>/batch-failure/<id>.err`. Pollers unchanged.
- Store `config["backend"]`, `config["failover_at"]`.
- Failover in `apps/analysis/reconcile.py` and the sampling collector, via the
  claim above. Each job at most once.
- `_drain_queue` / `SAGEMAKER_MAX_CONCURRENT` unchanged. Chunking unchanged.
- IAM: PutObject + DeleteObject on `batch-requests/*`, Get on `batch-output/*`
  and `batch-failure/*`, PutObject on `batch-output/*.started`.

## Out of scope
Removing the endpoints; spot; second region; warm pools; packing jobs per GPU;
sharing EcoMorph's compute env; the training image.

## Phases
| Phase | Work |
|---|---|
| 1 ✅ | worker + Dockerfile + tests; CI builds the image |
| 2 | `infra/aws-gpu-batch/`; user runs `pulumi up`; smoke test one `detect_photo` and one SAM 3 pre-annotate per lane |
| 3 | Django transport + failover + settings + IAM; deploy with `GPU_PRIMARY_BACKEND=sagemaker` |
| 4 | Flip to `ec2_batch`; one real 10-min clip per lane; then 5–10 clips |

## Risks
- 403 vs 404 on deleted keys (handled, above).
- Image tag drift between the job def and SageMaker: failover would run other code.
- Cold start ~6–10 min (image pull) on both backends; hence 15-min failover.
- A job stuck RUNNABLE is cancelled after 20 min; the scaler tick resubmits;
  Django's failover covers the job.
- User runs `pulumi up` (profile ecomorph); never set instance counts by hand.

## Deploy runbook (Phases 2–4, user runs every pulumi command)
1. Push. CI builds the GPU image (tag = the push's head SHA).
2. Verify the tag in ECR. Set it in BOTH `infra/aws-sagemaker/Pulumi.dev.yaml`
   (`image-tag`, `sam3-image-tag` is unused) and
   `infra/aws-gpu-batch/Pulumi.dev.yaml` (`image-tag`).
3. `cd infra/aws-sagemaker && pulumi up`: new image + Django IAM (withdraw,
   claim). Must come before step 4's web flip.
4. `cd infra/aws-gpu-batch && pulumi stack init dev` (first time; adds the
   encryption salt), then `pulumi up`. Smoke: put one `detect_photo` request
   at `batch-requests/main/smoke-1.json` and one pre-annotate at
   `batch-requests/sam3/smoke-2.json`; expect `batch-output/smoke-*.out`.
5. Web: `cd infra/aws && pulumi config set gpu-primary-backend ec2_batch &&
   pulumi up`. Then one real 10-min clip per lane, then 5–10 clips (watch
   scaling, idle exit, no failovers while workers are alive).
6. Back out: `pulumi config set gpu-primary-backend sagemaker && pulumi up`
   (in-flight EC2 jobs still finish; their pollers still read batch-output).
