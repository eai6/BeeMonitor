"""Publish the 2024 paper archive as a Hugging Face dataset (memory/85).

Runs where the clips are: a one-off ECS task on the web image in our AWS
account (infra/aws, ``hf-export``), so 1.26 TB never passes through a laptop.
Every step can be re-run; what is already on the Hub is skipped.

    python manage.py export_hf_release check    --repo eai6/beemonitor-2024
    python manage.py export_hf_release tables   --repo eai6/beemonitor-2024
    python manage.py export_hf_release models   --repo eai6/beemonitor-2024 --insect-job 123
    python manage.py export_hf_release training --repo eai6/beemonitor-2024 --insect-job 123
    python manage.py export_hf_release videos   --repo eai6/beemonitor-2024 [--limit 2] [--dry-run]
    python manage.py export_hf_release code     --repo eai6/beemonitor-2024 --code-tag paper-v1.0
    python manage.py export_hf_release hardware --repo eai6/beemonitor-2024 [--ref main]
    python manage.py export_hf_release notebook --repo eai6/beemonitor-2024 [--ref main]
    python manage.py export_hf_release upload   --repo eai6/beemonitor-2024 \
        --src nest.zip --dest training_data/nest_detector_yolo12m.zip
    python manage.py export_hf_release verify   --repo eai6/beemonitor-2024
    python manage.py export_hf_release all      --repo eai6/beemonitor-2024 --insect-job 123

``all`` is tables, models, training, videos, verify. The Hub token is
``HF_TOKEN`` (a write token, from Secrets Manager). What must not be published
(the reviewer key, the check report) goes to the models bucket under
``hf_release/private/``.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.videos import hf_release as rel

PRIVATE_PREFIX = "hf_release/private/"
# The paper's CSVs as they are (names and all): research/data is gitignored, so
# the image doesn't have them; they're copied here, privately, for the task.
INPUTS_PREFIX = "hf_release/inputs/"
NEEDS_RESTORE = {"GLACIER", "DEEP_ARCHIVE"}
EGRESS_PER_GB = 0.09
RETRIEVAL_PER_GB = {"GLACIER_IR": 0.03, "STANDARD_IA": 0.01}
NEST_MODEL_KEY = "v1/nest_detection.pt"      # apps/training/model_classes.BUILTIN_NEST_KEY
STEPS = ("check", "tables", "models", "training", "code", "hardware", "notebook", "upload", "videos", "verify",
         "all")
# The figures notebook, by itself at the root, beside the tables it reads: (repo path, dataset path).
NOTEBOOK = ("research/beemonitor_figures.ipynb", "beemonitor_figures.ipynb")
# The unit's build files, from the code on GitHub (the image doesn't hold them).
# Two versions. The 2024 unit (the paper's) had the 12 MP Pi camera, its case
# and the 2024 energy module: its bill of parts (hardware/Bill_of_Parts_2024.csv),
# and the body and lid as first
# committed (before the Arducam 64 MP case of 2026-09). The current unit is in
# the assembly manual. The tripod and power connectors never changed.
# Each entry: dataset path -> (repo path, git ref or None for --ref).
OLD_CASE = "aea2d99ed9317c2a3115dd5534899e27aa32b84b"   # aea2d99, 2026-01-25: the Pi camera case
HARDWARE_FILES = {
    "2024_paper_unit/Bill_of_Parts.csv": ("hardware/Bill_of_Parts_2024.csv", None),
    "2024_paper_unit/enclosure/enclosure_body.stl": ("hardware/enclosure/enclosure_body.stl", OLD_CASE),
    "2024_paper_unit/enclosure/enclosure_lid.stl": ("hardware/enclosure/enclosure_lid.stl", OLD_CASE),
    "2024_paper_unit/enclosure/enclosure_tripod_connector.stl": ("hardware/enclosure/enclosure_tripod_connector.stl", None),
    "2024_paper_unit/enclosure/power_cable_connector.stl": ("hardware/enclosure/power_cable_connector.stl", None),
    "current_unit/BeeMonitor-Assembly-Manual.pdf": ("docs/assets/BeeMonitor-Assembly-Manual.pdf", None),
    "current_unit/enclosure/enclosure_body.stl": ("hardware/enclosure/enclosure_body.stl", None),
    "current_unit/enclosure/enclosure_lid.stl": ("hardware/enclosure/enclosure_lid.stl", None),
    "current_unit/enclosure/enclosure_tripod_connector.stl": ("hardware/enclosure/enclosure_tripod_connector.stl", None),
    "current_unit/enclosure/power_cable_connector.stl": ("hardware/enclosure/power_cable_connector.stl", None),
}


def _s3():
    import boto3
    from botocore.config import Config

    return boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"),
                        config=Config(max_pool_connections=32,
                                      retries={"max_attempts": 10, "mode": "adaptive"}))


class Command(BaseCommand):
    help = "Publish the 2024 paper archive (videos, tables, models, training data, code) to Hugging Face."

    def add_arguments(self, parser):
        parser.add_argument("step", choices=STEPS)
        parser.add_argument("--repo", required=True, help="e.g. eai6/beemonitor-2024")
        parser.add_argument("--private", action="store_true",
                            help="create the repo private (a test: private storage is capped at 100 GB)")
        parser.add_argument("--data", default="",
                            help="the paper's CSVs: a folder, or s3://bucket/prefix/ (default: "
                                 "research/data if it is here, else the models bucket's "
                                 f"{INPUTS_PREFIX})")
        parser.add_argument("--work", default="/tmp/hf_release", help="local working folder")
        parser.add_argument("--insect-job", type=int, help="TrainingJob pk of the paper's YOLO26m")
        parser.add_argument("--code-tag", default="paper-v1.0", help="GitHub release tag of the code. Not v*: "
                                 "a v* tag publishes an edge bundle the field units update to")
        parser.add_argument("--ref", default="", help="hardware: the git ref to take the files from "
                                                      "(default: --code-tag)")
        parser.add_argument("--src", default="", help="upload: a file in the models bucket's "
                                                      f"{INPUTS_PREFIX} (prepared and checked by hand)")
        parser.add_argument("--dest", default="", help="upload: its path in the dataset")
        parser.add_argument("--limit", type=int, default=0, help="videos: stop after this many site-days")
        parser.add_argument("--dry-run", action="store_true", help="videos: list what would be sent")

    # ── setup ────────────────────────────────────────────────────────────────

    def handle(self, *args, **opts):
        self.opts = opts
        self.work = Path(opts["work"])
        self.build = self.work / "build"
        self.work.mkdir(parents=True, exist_ok=True)
        self.data = self.inputs(opts["data"])
        if not (self.data / "files.csv").exists():
            raise CommandError(f"{self.data / 'files.csv'} not found: pass --data")
        steps = (["tables", "models", "training", "videos", "verify"]
                 if opts["step"] == "all" else [opts["step"]])
        for step in steps:
            self.stdout.write(self.style.MIGRATE_HEADING(f"── {step}"))
            getattr(self, f"step_{step}")()

    def inputs(self, where: str) -> Path:
        """The folder of the paper's CSVs, fetched from S3 if they're there."""
        local = Path(settings.BASE_DIR).parent / "research" / "data"
        if not where:
            where = (str(local) if (local / "files.csv").exists()
                     else f"s3://{settings.AWS_S3_BUCKET_MODELS}/{INPUTS_PREFIX}")
        if not where.startswith("s3://"):
            return Path(where)
        bucket, _, prefix = where[5:].partition("/")
        dest = self.work / "inputs"
        dest.mkdir(parents=True, exist_ok=True)
        s3 = _s3()
        for obj in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", []):
            if obj["Key"].endswith(".csv"):
                s3.download_file(bucket, obj["Key"], str(dest / Path(obj["Key"]).name))
        self.say(f"the paper's CSVs from {where}")
        return dest

    def say(self, msg):
        self.stdout.write(msg)
        self.stdout.flush()

    def api(self):
        from huggingface_hub import HfApi

        if not hasattr(self, "_api"):
            self._api = HfApi()
            self._api.create_repo(self.opts["repo"], repo_type="dataset",
                                  private=self.opts["private"], exist_ok=True)
        return self._api

    def remote_files(self) -> dict[str, int]:
        from huggingface_hub.hf_api import RepoFile

        return {f.path: f.size for f in self.api().list_repo_tree(
            self.opts["repo"], repo_type="dataset", recursive=True) if isinstance(f, RepoFile)}

    def save_private(self, name: str, body: str):
        """Keep something that must not be published, in our own bucket."""
        bucket = settings.AWS_S3_BUCKET_MODELS
        if not bucket:
            path = self.work / "private" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
            self.say(f"  kept {path} (not uploaded)")
            return
        _s3().put_object(Bucket=bucket, Key=PRIVATE_PREFIX + name, Body=body.encode())
        self.say(f"  kept s3://{bucket}/{PRIVATE_PREFIX}{name} (not uploaded)")

    # ── the clips and their rows ─────────────────────────────────────────────

    def release(self):
        """(metadata rows, copy plan, anonymiser, skipped): built once per run."""
        if hasattr(self, "_release"):
            return self._release
        from apps.videos.models import Video

        files = rel.read_csv(self.data / "files.csv")
        reviewed = rel.read_csv(self.data / "review_clips.csv")
        cv = {r["video_title"] for r in reviewed if rel.in_archive(r)}
        ids = [int(r["video_id"]) for r in files if (r.get("video_id") or "").strip()]
        videos = {str(pk): {"storage_key": key, "file_size_bytes": size, "source_id": src}
                  for pk, key, size, src in Video.objects.filter(pk__in=ids).values_list(
                      "pk", "storage_key", "file_size_bytes", "source_id")}
        anon = rel.Anonymiser()
        # Reviewers are numbered by the tables, in a fixed order, so the key is
        # the same on every run.
        rel.build_tables(self.data, self.work / "scratch", anon)
        rows, plan, skipped = rel.build_metadata(files, cv, videos, anon)
        self._release = rows, plan, anon, skipped
        return self._release

    # ── check ────────────────────────────────────────────────────────────────

    def step_check(self):
        """Every clip in S3: there, its storage class, its size, what it costs to send."""
        from botocore.exceptions import ClientError

        rows, plan, _, skipped = self.release()
        s3, bucket = _s3(), settings.AWS_S3_BUCKET_RAW_VIDEOS

        def head(c):
            try:
                h = s3.head_object(Bucket=bucket, Key=c["key"])
            except ClientError as e:
                return {**c, "state": "missing " + e.response["Error"]["Code"]}
            cls = h.get("StorageClass", "STANDARD")
            restored = 'ongoing-request="false"' in (h.get("Restore") or "")
            state = "needs restore" if cls in NEEDS_RESTORE and not restored else "ok"
            return {**c, "class": cls, "bytes": h["ContentLength"], "state": state}

        with ThreadPoolExecutor(32) as pool:
            found = list(pool.map(head, plan))
        gb = Counter()
        for r in found:
            gb[r.get("class", "-")] += r.get("bytes", 0) / 1e9
        states = Counter(r["state"] for r in found)
        total = sum(gb.values())
        cost = total * EGRESS_PER_GB + sum(g * RETRIEVAL_PER_GB.get(c, 0) for c, g in gb.items())
        self.say(f"{len(found):,} clips, {total:,.1f} GB "
                 f"({sum(r['in_cv_evaluation'] == 'true' for r in rows)} in the CV evaluation)")
        for c, g in gb.most_common():
            self.say(f"  {c}: {g:,.1f} GB")
        for s, n in states.most_common():
            self.say(f"  {s}: {n}")
        for why, n in skipped.items():
            self.say(f"  left out, {why}: {n}")
        self.say(f"sending it out of AWS: about ${cost:,.0f}")
        out = io.StringIO()
        w = csv.DictWriter(out, ["path", "key", "class", "bytes", "state"], extrasaction="ignore")
        w.writeheader()
        w.writerows(found)
        self.save_private("check.csv", out.getvalue())
        if states.get("needs restore"):
            self.say("restore those first (memory/glacier_revive.py), then check again; "
                     "`videos` skips them until then")

    # ── tables ───────────────────────────────────────────────────────────────

    def step_tables(self):
        rows, plan, anon, _ = self.release()
        out = self.build / "tables_release"
        shutil.rmtree(out, ignore_errors=True)
        counts = rel.build_tables(self.data, out, anon)
        rel.write_csv(out / "metadata.csv", rows, rel.fields_of(rows))
        dates = sorted(r["date"] for r in rows)
        values = {
            "REPO": self.opts["repo"], "CODE_TAG": self.opts["code_tag"],
            "N_CLIPS": f"{len(rows):,}",
            "N_CV": f"{sum(r['in_cv_evaluation'] == 'true' for r in rows):,}",
            "TB": f"{sum(c['size'] for c in plan) / 1e12:.2f}",
            "CV_GB": f"{sum(c['size'] for c, r in zip(plan, rows) if r['in_cv_evaluation'] == 'true') / 1e9:.0f}",
            "FIRST_DAY": dates[0] if dates else "", "LAST_DAY": dates[-1] if dates else "",
        }
        (out / "README.md").write_text(rel.render((rel.HERE / "dataset_card.md").read_text(), **values))
        (out / "REPRODUCE.md").write_text(rel.render((rel.HERE / "REPRODUCE.md").read_text(), **values))
        self.refuse_names(out, anon)
        self.save_private("reviewer_key.csv", "username,published_as\n" + "".join(
            f"{u},{a}\n" for u, a in anon.reviewers.items()))
        self.api().upload_folder(repo_id=self.opts["repo"], repo_type="dataset", folder_path=str(out),
                                 commit_message="Tables, clip metadata, dataset card and guide")
        self.say(f"{len(rows):,} clips in metadata.csv; tables: "
                 + ", ".join(f"{k} {v:,}" for k, v in counts.items()))

    def refuse_names(self, folder: Path, anon):
        found = rel.scan_folder(folder, rel.forbidden_terms(anon.reviewers))
        if found:
            for path, hits in list(found.items())[:20]:
                self.stderr.write(f"  {path}: {', '.join(hits)}")
            raise CommandError(f"{len(found)} file(s) still name a person or a site: nothing uploaded")

    # ── models ───────────────────────────────────────────────────────────────

    def insect_job(self):
        from apps.training.models import CustomModel, TrainingJob

        pk = self.opts["insect_job"]
        if not pk:
            raise CommandError("pass --insect-job <TrainingJob pk> (the paper's YOLO26m)")
        job = TrainingJob.objects.select_related("project").get(pk=pk)
        model = CustomModel.objects.filter(training_job=job).exclude(storage_key="").first()
        if model is None:
            raise CommandError(f"training job {pk} has no trained model")
        return job, model

    def step_models(self):
        job, model = self.insect_job()
        s3, bucket = _s3(), settings.AWS_S3_BUCKET_MODELS
        out = self.build / "models_release"
        shutil.rmtree(out, ignore_errors=True)

        insect = out / "models" / "insect_detector_yolo26m"
        insect.mkdir(parents=True)
        s3.download_file(bucket, model.storage_key, str(insect / "best.pt"))
        m = job.metrics or {}
        em = m.get("epoch_metrics") or []
        if em:
            rel.write_csv(insect / "results.csv", em, rel.fields_of(em))
        dataset = rel.rename_sites(dict(m.get("dataset") or {}))
        training = {
            "base_model": job.base_model, "epochs": job.epochs, "image_size": job.image_size,
            "batch_size": job.batch_size, "val_percent": job.val_percent,
            "hyperparams": job.hyperparams or {}, "frame_filter": job.frame_filter,
            "class_subset": job.class_subset or [], "frames_with_class": job.frames_with_class,
            "gpu_tier": job.gpu_tier,
            "trained": job.completed_at.date().isoformat() if job.completed_at else "",
            "classes": model.classes, "dataset": dataset,
            "train_count": m.get("train_count"), "val_count": m.get("val_count"),
            "best_epoch": m.get("best_epoch"),
            "metrics": {k: m.get(k) for k in ("mAP50", "mAP50_95", "precision", "recall")},
        }
        (insect / "training.json").write_text(json.dumps(training, indent=2, default=str))
        fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "–"   # noqa: E731
        (insect / "README.md").write_text(rel.render(
            (rel.HERE / "insect_detector.md").read_text(),
            BASE_MODEL=job.base_model, CLASSES=", ".join(f"`{c}`" for c in model.classes or []),
            TRAINED=training["trained"], EPOCHS_RUN=len(em) or job.epochs, EPOCHS=job.epochs,
            BEST_EPOCH=m.get("best_epoch") or "–", IMGSZ=job.image_size, BATCH=job.batch_size,
            FRAMES=f"{dataset.get('frames', 0):,}", CLIPS=f"{dataset.get('videos', 0):,}",
            N_TRAIN=f"{m.get('train_count') or 0:,}", N_VAL=f"{m.get('val_count') or 0:,}",
            MAP50=fmt(m.get("mAP50")), MAP5095=fmt(m.get("mAP50_95")),
            PRECISION=fmt(m.get("precision")), RECALL=fmt(m.get("recall"))))

        nest = out / "models" / "nest_detector_yolo12m"
        nest.mkdir(parents=True)
        s3.download_file(bucket, NEST_MODEL_KEY, str(nest / "nest_detection.pt"))
        shutil.copyfile(rel.HERE / "nest_detector.md", nest / "README.md")

        self.refuse_names(out, self.release()[2])
        self.api().upload_folder(repo_id=self.opts["repo"], repo_type="dataset", folder_path=str(out),
                                 commit_message="The insect and nest detectors")
        self.say(f"insect detector (job {job.pk}, {model.storage_key}) and nest detector uploaded")

    # ── training data ────────────────────────────────────────────────────────

    def step_training(self):
        """Rebuild the YOLO26m training set from the job's project, as the
        trainer built it, and check it against what the job recorded."""
        import cv2

        job, _ = self.insect_job()
        from apps.annotations.models import Annotation
        from apps.training.views import _build_training_payload

        # The payload builder records a dataset summary on the job; this is a
        # read, so keep the job as it is.
        job.save = lambda *a, **k: None
        recorded = dict((job.metrics or {}).get("dataset") or {})
        classes, video_annotations = _build_training_payload(job)
        frames = [(va["video_blob_path"], fr) for va in video_annotations for fr in va["frames"]]
        # A job trained by clip recorded which clip went to which split; an
        # older one (job 10) split by file name, which yolo_split repeats.
        by_title = {t: sp for sp, titles in (recorded.get("splits") or {}).items() for t in titles}
        split_of = {fr["filename"]: by_title[va.get("video_title")] for va in video_annotations
                    for fr in va["frames"] if va.get("video_title") in by_title}
        later = Annotation.objects.filter(project=job.project, updated_at__gt=job.created_at)
        self.say(f"{len(frames):,} frames from {len(video_annotations):,} clips now; the job "
                 f"recorded {recorded.get('frames', '?')} frames from {recorded.get('videos', '?')} clips")
        if later.exists():
            self.say(f"  {later.count():,} of the project's frames were changed after the job started: "
                     "their labels are today's, not the ones trained on")
        if recorded.get("frames") and recorded["frames"] != len(frames):
            raise CommandError("the frame count differs from the job's: not publishing a set "
                               "that isn't the one the model was trained on")

        root = self.build / "training" / "insect_detector_yolo26m"
        shutil.rmtree(root.parent, ignore_errors=True)
        if split_of and len(split_of) != len(frames):
            raise CommandError("the job's recorded split doesn't cover every frame")
        splits = ("train", "val", "test") if "test" in split_of.values() else ("train", "val")
        for split in splits:
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        val = set() if split_of else rel.yolo_split([fr["filename"] for _, fr in frames], job.val_percent)
        s3 = _s3()
        raw, processed = settings.AWS_S3_BUCKET_RAW_VIDEOS, settings.AWS_S3_BUCKET_PROCESSED
        missing, by_video, n = [], {}, Counter()

        def place(fr, write):
            split = split_of.get(fr["filename"]) or ("val" if fr["filename"] in val else "train")
            stem = rel.Anonymiser.title(Path(fr["filename"]).stem)
            write(root / "images" / split / f"{stem}.jpg")
            (root / "labels" / split / f"{stem}.txt").write_text(fr["label"] or "")
            n[split] += 1

        for blob, fr in frames:
            if fr.get("image_key") and processed:
                try:
                    body = s3.get_object(Bucket=processed, Key=fr["image_key"])["Body"].read()
                except Exception:
                    pass
                else:
                    place(fr, lambda dest, b=body: dest.write_bytes(b))
                    continue
            by_video.setdefault(blob, []).append(fr)
        self.say(f"  {sum(n.values()):,} saved frames; {sum(map(len, by_video.values())):,} "
                 f"to cut from {len(by_video):,} clips")
        local = self.work / "cut.mp4"
        for i, (blob, frs) in enumerate(by_video.items(), 1):
            try:
                s3.download_file(raw, blob, str(local))
            except Exception as e:
                missing += [f["filename"] for f in frs]
                self.say(f"  clip {blob}: {e}")
                continue
            cap = cv2.VideoCapture(str(local))
            for fr in sorted(frs, key=lambda f: int(f["frame_number"])):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr["frame_number"]))
                ok, img = cap.read()
                if ok:
                    place(fr, lambda dest, im=img: cv2.imwrite(str(dest), im))
                else:
                    missing.append(fr["filename"])
            cap.release()
            local.unlink(missing_ok=True)
            if i % 50 == 0:
                self.say(f"  {i}/{len(by_video)} clips cut")
        if missing:
            raise CommandError(f"{len(missing)} frames could not be read (e.g. {missing[:3]}): "
                               "restore their clips and run again")

        names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
        (root / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\n"
                                        + ("test: images/test\n" if "test" in splits else "")
                                        + f"nc: {len(classes)}\nnames:\n{names}\n")
        self.refuse_names(root, self.release()[2])
        self.say(f"  train {n['train']:,}, val {n['val']:,}, test {n['test']:,} (the job recorded "
                 f"{(job.metrics or {}).get('train_count')} / {(job.metrics or {}).get('val_count')})")

        out = self.build / "training_release" / "training_data"
        out.mkdir(parents=True, exist_ok=True)
        zpath = out / "insect_detector_yolo26m.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:     # JPEGs don't compress
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(root.parent))
        shutil.rmtree(root.parent, ignore_errors=True)
        self.api().upload_folder(repo_id=self.opts["repo"], repo_type="dataset",
                                 folder_path=str(out.parent),
                                 commit_message="Training data of the insect detector")
        self.say(f"  {zpath.name}: {zpath.stat().st_size / 1e9:.1f} GB uploaded")

    # ── code ─────────────────────────────────────────────────────────────────

    def step_code(self):
        """The GitHub release's source zip: only what is committed, nothing local."""
        tag = self.opts["code_tag"]
        out = self.build / "code_release" / "code"
        out.mkdir(parents=True, exist_ok=True)
        zpath = out / f"BeeMonitor-{tag}.zip"
        url = f"https://github.com/eai6/BeeMonitor/archive/refs/tags/{tag}.zip"
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(zpath, "wb") as f:
                shutil.copyfileobj(r, f)
        except Exception as e:
            raise CommandError(f"could not fetch {url} ({e}): publish the GitHub release first")
        self.api().upload_folder(repo_id=self.opts["repo"], repo_type="dataset",
                                 folder_path=str(out.parent),
                                 commit_message=f"Source code at {tag}")
        self.say(f"{zpath.name}: {zpath.stat().st_size / 1e6:.0f} MB uploaded")

    # ── hardware ─────────────────────────────────────────────────────────────

    def step_hardware(self):
        """The case's STL files, the bill of parts and the assembly manual."""
        ref = self.opts["ref"] or self.opts["code_tag"]
        out = self.build / "hardware_release" / "hardware"
        shutil.rmtree(out.parent, ignore_errors=True)
        for dest, (src, at) in HARDWARE_FILES.items():
            url = f"https://raw.githubusercontent.com/eai6/BeeMonitor/{at or ref}/{src}"
            path = out / dest
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
                    shutil.copyfileobj(r, f)
            except Exception as e:
                raise CommandError(f"could not fetch {url} ({e})")
        (out / "README.md").write_text(rel.render((rel.HERE / "hardware.md").read_text(), REF=ref))
        # delete_patterns: files under hardware/ that are no longer in the set
        # (an earlier layout) go in the same commit.
        self.api().upload_folder(repo_id=self.opts["repo"], repo_type="dataset",
                                 folder_path=str(out.parent), delete_patterns=["hardware/**"],
                                 commit_message=f"Hardware: the 2024 unit (parts list, Pi camera case) and the current unit (manual, case) ({ref})")
        self.say(f"{len(HARDWARE_FILES)} hardware files from {ref} uploaded")

    # ── notebook ─────────────────────────────────────────────────────────────

    def step_notebook(self):
        """The figures notebook at the root: beside tables/ and metadata.csv it
        reads them as they are. Refused if it names a site or a reviewer."""
        ref = self.opts["ref"] or self.opts["code_tag"]
        src, dest = NOTEBOOK
        url = f"https://raw.githubusercontent.com/eai6/BeeMonitor/{ref}/{src}"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                body = r.read()
        except Exception as e:
            raise CommandError(f"could not fetch {url} ({e})")
        hits = rel.scan_text(rel.notebook_text(body), rel.forbidden_terms(self.release()[2].reviewers))
        if hits:
            raise CommandError(f"{src} at {ref} names {sorted(set(hits))}: not uploaded")
        self.api().upload_file(path_or_fileobj=body, path_in_repo=dest, repo_id=self.opts["repo"],
                               repo_type="dataset", commit_message=f"The figures notebook ({ref})")
        self.say(f"{dest} from {ref}: {len(body) / 1e6:.1f} MB uploaded")

    # ── upload ───────────────────────────────────────────────────────────────

    def step_upload(self):
        """One file prepared elsewhere (e.g. the nest model's Roboflow export,
        anonymised by hand) from our private inputs folder onto the Hub."""
        src, dest = self.opts["src"], self.opts["dest"]
        if not src or not dest:
            raise CommandError("pass --src <file in hf_release/inputs/> and --dest <path in the dataset>")
        local = self.work / "upload" / Path(src).name
        local.parent.mkdir(parents=True, exist_ok=True)
        _s3().download_file(settings.AWS_S3_BUCKET_MODELS, INPUTS_PREFIX + src, str(local))
        if local.suffix == ".zip":
            terms = rel.forbidden_terms(self.release()[2].reviewers)
            with zipfile.ZipFile(local) as z:
                bad = [n for n in z.namelist() if rel.scan_text(n, terms)]
            if bad:
                raise CommandError(f"{len(bad)} file names in {src} name a person or a site, e.g. {bad[:3]}")
        self.api().upload_file(path_or_fileobj=str(local), path_in_repo=dest, repo_id=self.opts["repo"],
                               repo_type="dataset", commit_message=f"Add {dest}")
        self.say(f"{dest}: {local.stat().st_size / 1e6:.1f} MB uploaded")

    # ── videos ───────────────────────────────────────────────────────────────

    def step_videos(self):
        from boto3.s3.transfer import TransferConfig

        _, plan, _, _ = self.release()
        there = self.remote_files()
        todo = [c for c in plan if there.get(c["path"]) != c["size"]]
        groups = rel.site_day_groups(todo)
        self.say(f"{len(todo):,} of {len(plan):,} clips to send, in {len(groups)} site-days "
                 f"({sum(c['size'] for c in todo) / 1e9:,.0f} GB)")
        if self.opts["dry_run"]:
            for g, clips in list(groups.items())[:20]:
                self.say(f"  {g}: {len(clips)} clips, {sum(c['size'] for c in clips) / 1e9:.1f} GB")
            return
        s3, bucket = _s3(), settings.AWS_S3_BUCKET_RAW_VIDEOS
        transfer = TransferConfig(max_concurrency=16, multipart_chunksize=64 * 1024 * 1024)
        stage = self.work / "stage"
        held = []
        for i, (g, clips) in enumerate(list(groups.items())[:self.opts["limit"] or None], 1):
            need = sum(c["size"] for c in clips)
            shutil.rmtree(stage, ignore_errors=True)
            stage.mkdir(parents=True)
            free = shutil.disk_usage(stage).free
            if need * 1.05 > free:
                raise CommandError(f"{g} needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free")
            sent = 0
            for c in clips:
                dest = stage / c["path"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    s3.download_file(bucket, c["key"], str(dest), Config=transfer)
                except Exception as e:
                    held.append((c["path"], str(e)[:120]))
                    dest.unlink(missing_ok=True)
                    continue
                if c["size"] and dest.stat().st_size != c["size"]:
                    raise CommandError(f"{c['path']}: {dest.stat().st_size} bytes, expected {c['size']}")
                sent += 1
            if sent:
                self.api().upload_folder(repo_id=self.opts["repo"], repo_type="dataset",
                                         folder_path=str(stage),
                                         commit_message=f"Clips of {g} ({sent})")
            shutil.rmtree(stage, ignore_errors=True)
            self.say(f"[{i}/{len(groups)}] {g}: {sent} clips, {need / 1e9:.1f} GB")
        for path, why in held:
            self.say(f"  not sent (restore it, then run again): {path}: {why}")

    # ── verify ───────────────────────────────────────────────────────────────

    def step_verify(self):
        _, plan, _, _ = self.release()
        there = self.remote_files()
        missing = [c for c in plan if c["path"] not in there]
        wrong = [c for c in plan if c["path"] in there and c["size"] and there[c["path"]] != c["size"]]
        self.say(f"{len(plan) - len(missing) - len(wrong):,} of {len(plan):,} clips on the Hub")
        for name in ("metadata.csv", "README.md", "REPRODUCE.md", NOTEBOOK[1],
                     "models/insect_detector_yolo26m/best.pt", "models/nest_detector_yolo12m/nest_detection.pt",
                     "training_data/insect_detector_yolo26m.zip",
                     "training_data/nest_detector_yolo12m.zip"):
            self.say(f"  {'ok' if name in there else 'MISSING'}: {name}")
        if not any(p.startswith("hardware/current_unit/enclosure/") for p in there):
            self.say("  MISSING: hardware/ (run `hardware`)")
        if not any(p.startswith("code/") for p in there):
            self.say("  MISSING: code/ (run `code` after the GitHub release)")
        for c in missing[:20]:
            self.say(f"  missing: {c['path']}")
        for c in wrong[:20]:
            self.say(f"  wrong size: {c['path']} ({there[c['path']]} vs {c['size']})")
        if missing or wrong:
            raise CommandError(f"{len(missing)} missing, {len(wrong)} the wrong size: run `videos` again")
