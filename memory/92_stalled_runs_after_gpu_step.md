# 92 · Runs stalled between their GPU step and the web steps after it

Status: **fixed** (2026-12-04), not yet deployed at time of writing.

## What happened

Biodiversity Flower Experiment batch (8009 clips): 30 runs stayed "running"
for hours. Each one: Detect ✓ done, MOT — Track Objects **pending**,
Interactions and Identify Species pending. No GPU job was processing
(`reconcile pass: jobs_checked 0`), and the reconciler logged no errors.

## Why

`on_job_finished` saves the GPU step done in one transaction, then calls
`advance_run`, which runs the local steps (MOT, Interactions, …) on the web.
Web workers restart often (gunicorn recycling about every 50 min, plus
out-of-memory SIGKILLs: 01:11, 02:35, 15:00, 18:00 UTC on 2026-12-04). A worker
killed between the two leaves the run with steps pending and **none running**.
`reconcile_user_runs` only replayed steps that were *running* with a job, so
nothing ever touched these runs again.

## Fix

`reconcile_user_runs`: a run with a pending step and none running is advanced
(`advance_run(run_pk, skip_locked=True)`: a run another worker is advancing
right now is left to it). Covers a `start_run` cut off before its first
advance too. Test: `ReconcileTests.test_a_run_stopped_after_its_gpu_step_is_finished`.

Once deployed, the reconciler (every 2 min) finishes the stalled runs by itself.

## Not done

Why the workers are being killed for memory is a separate question (web at
1 vCPU / 4 GB).
