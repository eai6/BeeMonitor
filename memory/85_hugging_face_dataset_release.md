# 85 · The 2024 paper archive: data, models and code on Hugging Face

## The ask

Publish what is behind the paper where people can get it and cite it:

- every clip of the 2024 field season from the two sites, for reproducibility;
- the insect detector the paper used (the platform YOLO26m) and the nest
  detector, with their training data;
- the source code at a fixed release, with a clear account of how the
  platform is run and deployed.

Records are made by script, not by hand. Revised 2026-11-27 from the user's
comments on the first draft; the commented draft is in the session
scratchpad, not the repo.

## Decided

| Question | Decision |
|---|---|
| Where | Hugging Face, **personal account**, public dataset. One repo holds videos, tables, models, training sets and a code snapshot; one DOI. |
| Licence | Videos and tables **CC BY 4.0**; models and code AGPL-3.0. |
| Sites | **Site 1 / Site 2** (`mendels` → Site 1, `natalies` → Site 2; nesting's `Mendels` / `Natalie` likewise). Folders `site_1/`, `site_2/`. |
| Videos | **All clips of the two sites**: 6,305 clips, 1.263 TB. Location1 / Location2 are left out. |
| Insect model | **The platform YOLO26m** only. The built-in YOLO26n is not archived. |
| Nest model | `models/nest_detection.pt` (YOLOv12m). |
| Event classifier | Not archived (removed from the platform). |
| BeeMachine, SAM 3 | Linked, not republished. |
| Colab training sets | The user exports Roboflow `Osmia-cornifrons-Monitoring-22` (nest) as YOLO format, puts the zip in a local file, and it's added later. |
| Code | A GitHub release `paper-v1.0` (GitHub makes the zip itself) **and** that zip in the Hugging Face repo under `code/`, so the one DOI covers it. No Zenodo. |
| Running it | **Level 1 only for now:** a guide that reproduces the CV evaluation from the archived clips. Plus a doc page that says plainly how the platform is run and deployed. A local platform and self-deploy to AWS are later. |

## Research (2026-11-27)

- **Hugging Face storage needs no application.** On a free account, public
  storage is "best-effort", and the docs have said "usually up to 5 TB for
  impactful work". Our 1.26 TB is under that, so we can start straight away.
  Two risks:
  - The current docs no longer give a free-tier number; they list PRO
    ($9/month) with 10 TB included. If uploads get refused partway, PRO is
    the no-wait fallback.
  - Forum users report uploads blocked with "storage patterns tripped our
    internal systems" until Hugging Face verifies the account. Modest commits
    (one site-day each), and an email to Hugging Face before the big upload,
    lower that risk.

  Private storage is capped at 100 GB, so the whole archive can't be staged
  privately.
  [Storage limits](https://huggingface.co/docs/hub/en/storage-limits),
  [Repository recommendations](https://huggingface.co/docs/hub/en/repositories-recommendations)
- **Layout limits.** Under 100k files per repo and 10k per folder. Our
  largest site-day folder holds 154 clips; each clip is 100–300 MB.
- **Uploads.** `HfApi.upload_folder` splits a big folder into several
  commits, and a re-run skips files already committed.
  [Upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload)
- **Video datasets.** `metadata.csv`, whose `file_name` column is each
  clip's path. [Video dataset](https://huggingface.co/docs/hub/datasets-video)
- **DOI.**
  - Settings → Generate DOI. DataCite mints it, for a public repo.
  - The DOI points at that version. Later commits are still allowed, and a
    new version gets a new DOI.
  - A repo with a DOI can't be deleted, renamed or made private.
  - [DOI](https://huggingface.co/docs/hub/en/doi)
- **Zenodo (not used).** Zenodo archives on a *published GitHub release*,
  not on pushes or tags. The repo has tags (`v0.1.0`–`v0.1.6`) but no
  releases, so the worry about many records wouldn't have applied. It's
  dropped anyway, because the code zip on Hugging Face is simpler and shares
  the data's DOI.
- **A GitHub release on its own** gives a downloadable zip but no DOI, and it
  can be deleted. The copy on Hugging Face is the one that's kept.
- **Model licence.** Ultralytics' position is that models trained with its
  code are AGPL-3.0. [Ultralytics licence](https://www.ultralytics.com/license)

## Audit (what is there)

- **Clips:** `research/data/files.csv` lists 6,305 clips, 1.263 TB.
  - Site 1: 3,098 clips, 0.77 TB.
  - Site 2: 3,207 clips, 0.49 TB.
  - 5,930 completed, 375 failed.
- **CV evaluation, two sites:** 147 clips (Site 1 59, Site 2 88), 34.3 GB,
  2024-04-30 to 05-28. All 147 are in `files.csv`. The other 261 reviewed
  clips are Location1 / Location2 from July 2026, and they're left out.
- **Tables:**
  - `trips.csv`: 21,378 rows.
  - `review_events.csv`: 5,698 rows, 3,152 of them from the two sites.
  - `review_trips.csv`: 1,298 rows, 990 from the two sites.
  - `nesting.csv`: 314 rows.
- **Storage:**
  - Clips are in S3 `beemonitor-dev-raw-videos-<account>`, under uuid keys
    that only the database knows (`Video.storage_key`).
  - Clips older than 90 days are GLACIER_IR. Some are in Glacier Flexible
    and need a restore first (`memory/glacier_revive.py`).
- **Models:**
  - Insect detector: YOLO26m, class `insect`, the TrainedModel of the
    2026-10-29 job in the S3 models bucket.
    - Its training set is 12,467 frames from 1,496 clips. The job's
      `training/<job>/manifest.json` is **gone**: the SageMaker input bucket
      expires everything after 7 days. The platform keeps no frame list
      either (`trained_on` holds counts only).
    - So `export_hf_release training` rebuilds the set from the job's
      project, with the job's filters and the trainer's split rule. It
      refuses to publish if the frame count differs from the count the job
      recorded, and it reports frames edited since the job started.
    - It has no Location1 / Location2 frames (the user, 2026-11-27).
  - Nest detector: YOLOv12m (`models/nest_detection.pt`), classes `hotel`
    and `nest`, 150 epochs. Trained on Colab from Roboflow
    `Osmia-cornifrons-Monitoring-22`.

## The design

### The Hugging Face dataset `<user>/beemonitor-2024`

```
README.md                    dataset card: configs, licences, citation, links
metadata.csv                 one row per clip: file_name, site, date, times, fps,
                             run_status, events…, in_cv_evaluation
videos/site_1/<date>/<clip>.mp4
videos/site_2/<date>/<clip>.mp4
tables/trips.csv, review_events.csv, review_trips.csv, review_clips.csv, nesting.csv
models/insect_detector_yolo26m/   best.pt, args.yaml, results.csv, README.md
models/nest_detector_yolo12m/     nest_detection.pt, README.md
training_data/insect_detector_yolo26m.zip   images/, labels/, data.yaml (the job's split)
training_data/nest_detector_yolo12m.zip     from Roboflow, when you hand it over
code/BeeMonitor-paper-v1.0.zip   the GitHub release's source zip
REPRODUCE.md                 the CV-evaluation guide (level 1)
```

- **Anonymised:**
  - Reviewers become `reviewer_1…n`; the key stays local.
  - Sites are renamed in paths, titles, tables and training-frame names.
  - Internal columns are dropped: run_id, video_id, device ids, error text.
  - Review rows from Location1 / Location2 are dropped, so the tables match
    the videos.
- **Model READMEs** give architecture, classes, training settings (from the
  checkpoint's `train_args`), validation metrics, licence, and how to run the
  model, with links to BeeMachine and SAM 3.

### The export runs in AWS, from the platform's own code

The laptop has 4.7 GB free, so the clips can't pass through it.

- **Code:** `upload_to_hf.py` becomes a management command,
  `export_hf_release`, in the web app.
  - It reads clips, keys, reviews and trips straight from the database, so
    the separate manifest export step (`export_video_manifest`) goes away.
  - It moves one site-day at a time: S3 → temporary disk → one Hub commit →
    delete. A re-run skips what's already on the Hub.
  - The Hugging Face token comes from an environment variable or secret,
    never from the database or the repo.
- **Where it runs:** a **one-off ECS Fargate task using the web image**:
  - It uses the same code and database, and the clips never leave AWS
    except to the Hub.
  - Fargate gives up to 200 GB of temporary disk, and a site-day is at most
    ~45 GB.
  - It's not the App Runner web process. That box is 1 vCPU / 4 GB with
    little disk, an upload of a terabyte would slow the site, and we don't
    resize it.
  - It needs a small Pulumi addition, which you run: a task definition, and
    a role with read access to the raw-videos and models buckets and to the
    database.
  - The fallback is an EC2 instance in us-east-1 with the same command.
- **A platform button for it** is still not planned. It's one release, and a
  command does it.

### People in the footage

No scan (the user, 2026-11-27): the cameras point at the bee hotels, not
at people. The card says people may appear briefly and asks anyone who
wants a clip removed to open a discussion.

### The code release

1. A security pass (below) on the commit to release.
2. Tag `paper-v1.0` on the commit the paper's numbers came from, and publish
   a GitHub release. Its notes link the Hugging Face dataset.
3. Download the release's source zip and add it under `code/` on the Hub
   before the DOI is generated.
4. Add `CITATION.cff` to the repo: GitHub shows a "Cite this repository"
   button, and it points at the dataset's DOI.

No GHCR image for now: with levels 2 and 3 deferred, it would be an image
nobody can run on its own.

### Security pass before going public

The repo is public already, but this release points people at it. Check:

- **Secret scan:** gitleaks over the whole git history, plus the working
  tree, notebooks and their outputs, and `memory/`.
- **Pulumi stack files:** `infra/aws/Pulumi.dev.yaml` and
  `infra/Pulumi.dev.yaml`. Confirm that every sensitive value is `secure:`
  (encrypted), and that nothing plain is a key, password or token.
- **Exposure that isn't a secret:** the account id 495331821764, the role
  ARNs, bucket names and our domain are in workflows and docs. They aren't
  credentials, but confirm that every bucket blocks public access and that
  the OIDC role trusts only `eai6/BeeMonitor`.
- **Personal data:**
  - People's names: site codes in code and docs, and usernames in
    `memory/`.
  - Your email anywhere in tracked files.
  - GPS coordinates in tables or docs. The two sites' coordinates are
    already in the memory notes.
- **What the archive itself contains:** the uploader's `check` already
  fails if a username or real site name is left. Extend it to the training
  zip's file names and the code zip.

### Running the platform: what's documented now

- **`REPRODUCE.md` (level 1):**
  1. Install `src/beemonitor`.
  2. Download the 147 CV clips and the YOLO26m weights from the Hub.
  3. Run the analyzer on CPU or GPU.
  4. Compare with `tables/review_events.csv` and `review_trips.csv` to get
     the paper's precision and recall.
- **A "Running and deploying the platform" doc page:**
  - What it's made of: Django on App Runner, S3, SageMaker async GPU, and
    Pulumi stacks.
  - That it needs an AWS account with GPU quota (g4dn / g5) and accepting
    the SAM 3 licence.
  - The order of steps, as far as they're known today.
  - What's still tied to our account (domain, SES, CORS, role ARNs, buckets
    created outside Pulumi), stated plainly as not yet turnkey.
- **Later (not now):**
  - Level 2, a local platform: compose, MinIO, a `load_release` command.
  - Level 3, deploying to one's own AWS. Research the more secure design
    first: every account-specific value becomes a stack setting,
    least-privilege roles, OIDC trust built from the deployer's own repo,
    and no shared account ids or domains. It should be dynamic for whoever
    deploys.

## Cost (approximate, check before running)

| Item | Rate | For 1.26 TB |
|---|---|---|
| S3 → internet (to the Hub) | ~$0.09/GB | ~$115 |
| Glacier Instant Retrieval reads | $0.03/GB | ~$38 |
| Fargate 2 vCPU / 8 GB + 200 GB disk, ~20 h | ~$0.12/h | ~$3 |
| Person scan on CPU (if done on Fargate, ~24 h at 4 vCPU) | ~$0.20/h | ~$5 |
| Hugging Face public storage | free (best-effort) | $0 |

Total about $160. PRO ($9/month) only if the free tier refuses.

## Steps

1. **Security pass**; fix whatever it finds.
2. **Build:**
   - `export_hf_release`: tables, videos, models, training and code;
     `check` and `verify`.
   - Site renaming to Site 1 / Site 2.
   - Dropping the Location rows.
   - The person scan.
   - `REPRODUCE.md`, the deploy doc page, the dataset card, `CITATION.cff`.
3. **Pulumi (you):** the Fargate task and role. Then `check` in AWS, and
   restore any Glacier Flexible clips.
4. **Test privately:** a private repo with the tables, models, training
   zip and ~20 clips. Look at the viewer, stream a clip, and run the model
   on it.
5. **Run the person scan;** you decide on the flagged clips.
6. **Email Hugging Face** that a 1.26 TB public research dataset is coming.
   Make the repo public, then upload all videos; run `verify` until nothing
   is missing.
7. **Release:** tag `paper-v1.0`, publish the GitHub release, and add its
   zip under `code/`.
8. **Generate the DOI** (it locks the repo), then put it in the paper,
   README, `CITATION.cff` and the dataset card.
9. **Later:** add the nest training zip when you hand it over. That's a new
   commit and, if wanted, a new DOI version.

## Security pass result (2026-11-27)

- **gitleaks** over all 991 commits and the working tree: no real secret in
  anything tracked.
  - False positives: test passwords, a `bmk_live_xxx` placeholder, and
    Azurite's well-known public dev key in `memory/07`.
  - `.env` (an Anthropic key) and `credentials/pulumi.txt` (AWS keys) are
    gitignored and were never committed.
- **Pulumi stack files:** every sensitive value is `secure:`. Those values
  can be guessed offline only if the passphrase is weak.
- **No key-like strings in tracked files:** no presigned URLs, private keys,
  AKIA/ASIA, `ghp_`, `hf_` or `sk-ant` strings. Production refuses the dev
  `SECRET_KEY`.
- **Was committed, removed in 1793bc5 (still in history):**
  `beemonitor_web/db.sqlite3`, a local dev database. It holds one superuser
  password hash (pbkdf2) and no API keys, data sources, devices or tokens.
- **Open:** the migration `accounts/0005` creates the public coupon
  `BEEMONITOR-ENTERPRISE` (one redemption, one year of enterprise). Check in
  the admin whether it has been redeemed in production; if not, deactivate
  it.
- **Code zip:** the GitHub release zip contains only tracked files. Never
  zip the working folder.

## Settled after the second round (2026-11-27)

- **CV evaluation:** filtered to the 147 clips from the two sites.
  `REPRODUCE.md` and the card report the two-site numbers.
- **YOLO26m training set:** it has no Location1 / Location2 frames, so it's
  published exactly as trained.
- **Nest training set:** the user believes the Roboflow export is free to
  publish.

## Not doing

- No platform button or page for releases.
- No re-encoding, except blurring flagged clips if you choose that.
- No republishing of BeeMachine or SAM 3.
- No GHCR image, local platform or self-deploy kit for now.

## Built (2026-11-27)

- **`manage.py export_hf_release <step>`**
  (`apps/videos/management/commands/`), with the pure logic in
  `apps/videos/hf_release/` (anonymiser, layout, name scan, split) and its
  templates (card, REPRODUCE, model READMEs).
  - Steps: `check`, `tables`, `models`, `training`, `code`, `videos`,
    `verify`, and `all` (tables, models, training, videos, verify).
  - Clip keys come straight from the database, so `export_video_manifest`
    is deleted. `research/hf_release/` is replaced.
  - The paper's CSVs are read from `s3://<models>/hf_release/inputs/`,
    because `research/data` is gitignored and holds the raw names.
  - The reviewer key and the check report go to `hf_release/private/` in
    the models bucket.
  - Before every upload, the scan stops if a table or path holds a reviewer,
    a real site name or an email address.
  - The nest model comes from the models bucket, `v1/nest_detection.pt`.
- **`huggingface_hub>=1.0,<2`** is in `base.txt`; `base.lock` resolves
  1.33.0, and no other pin changed.
- **`infra/aws`, `hf-export` flag:**
  - the `hf-token` secret (value set by hand);
  - the `beemonitor-dev-jobs` ECS cluster;
  - a Fargate task (2 vCPU / 8 GB, 200 GiB disk, the web image) whose
    task role reads the three buckets and writes only `hf_release/*`;
  - the export `hf_export_run_task` (in the public subnet with a public
    IP, so no NAT charge).
- **Tests:** `apps/videos/test_hf_release.py` (9).

## Runbook

1. Push. CI builds the web image with the command.
2. `pulumi config set hf-export true && pulumi up` (you).
3. Put the Hub write token in `beemonitor-dev/hf-token`, and copy
   `research/data/*.csv` to `s3://<models>/hf_release/inputs/`.
4. Run `check` (the run-task output, step `check`). Restore any clips in
   Glacier Flexible.
5. Run `tables`, `models --insect-job N`, `training --insect-job N`, and
   `videos --limit 1`. The repo is created public; look at it.
6. Email Hugging Face, then run `videos` (about 15–20 h), then `verify`.
7. Tag `paper-v1.0`, publish the GitHub release, then run `code`.
8. Generate the DOI.

## What the user does before the first run

1. **AWS login:** `aws sso login --profile ecomorph`. Claude then copies
   `research/data/*.csv` to `s3://beemonitor-dev-models-495331821764/hf_release/inputs/`
   and checks the clips' storage classes.
2. **The training job number: 10** (`--insect-job 10`). Found by opening the October 29 YOLO26m job on the
   platform (Training). The number in its URL, `/training/<number>/`, is
   `--insect-job`.
3. **OK to commit and push.** CI builds the web image with the command.
   Don't watch the deploy.
4. **Pulumi, after CI has pushed the image:**
   `cd infra/aws && pulumi config set hf-export true && pulumi up`. Check the
   preview: it should only create the hf-* resources, the jobs cluster and
   the `hf-token` secret. It prints `hf_export_run_task`.
5. **The Hugging Face write token:** huggingface.co → Settings → Access
   Tokens → Create new token → "Write". Name it `beemonitor-archive`. Store
   it without pasting it into chat:
   `read -s T; aws secretsmanager put-secret-value --secret-id beemonitor-dev/hf-token --secret-string "$T" --profile ecomorph; unset T`

## Status (2026-11-28)

- **Published:** `eai6/beemonitor-2024` is public. `verify` passes: all 6,304
  clips (1,263 GB) are there at the right size, plus the card,
  `REPRODUCE.md`, the tables, both models and the YOLO26m training zip.
- **Transfer:** 98 site-days ran 03:37–08:53 UTC with no errors; check
  estimated the cost at about $126.
- **Left out:** 1 clip, which is linked from someone's own bucket.
- **Still to do:**
  - the `paper-v1.0` GitHub release, then `code`;
  - the nest training zip (Roboflow -22 export, from the user);
  - optionally, a note on the 3 frames of job 10 edited after it started;
  - ~~then the DOI~~: done by the user, 10.57967/hf/11917 (2026-11-28,
    DataCite version a9b73bb). It resolves to the repo's main page; the repo
    still accepts uploads (paper-v1.0 re-cut to dd3cd9b on 2026-12-05).
