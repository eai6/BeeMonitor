"""BeeMonitor SageMaker **training** entrypoint (BYOC).

Runs inside the training image as `docker run <image> train` (via the `train`
wrapper). SageMaker provides:

  * the input "manifest" channel at /opt/ml/input/data/manifest/manifest.json
  * a writable model dir /opt/ml/model  (tarred to model.tar.gz on success)
  * a failure file path /opt/ml/output/failure  (its contents become the
    DescribeTrainingJob FailureReason the Django poller surfaces)

The manifest (written by Django from the annotation project) tells us which
frames of which videos to train on, plus the hyperparameters. We:

  1. download each annotated frame's saved JPEG (from sampling) from the
     processed bucket; only frames without one are cut from their video,
     one video at a time, deleted before the next,
  2. write YOLO label .txt files beside them (80/20 split),
  3. train `YOLO(base_model)` on the assembled dataset,
  4. upload best.pt to the models bucket at the requested key, and
  5. write a result.json (metrics + storage_key) to the output bucket for the
     Django poller — mirroring how the inference container hands back results.

Bucket names come from the container Environment (set on the training job),
matching the inference container's convention.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import boto3
import cv2

MANIFEST = Path("/opt/ml/input/data/manifest/manifest.json")
MODEL_DIR = Path("/opt/ml/model")
FAILURE_FILE = Path("/opt/ml/output/failure")
WORK = Path("/tmp/bm_train")

RAW_VIDEOS_BUCKET = os.environ.get("AWS_S3_BUCKET_RAW_VIDEOS", "")
PROCESSED_BUCKET = os.environ.get("AWS_S3_BUCKET_PROCESSED", "")
MODELS_BUCKET = os.environ.get("AWS_S3_BUCKET_MODELS", "")
OUTPUT_BUCKET = os.environ.get("SAGEMAKER_OUTPUT_BUCKET", "")
REGION = os.environ.get("AWS_REGION", "us-east-1")

_s3 = boto3.client("s3", region_name=REGION)


def log(msg: str) -> None:
    print(f"train: {msg}", flush=True)


def _build_dataset(manifest: dict, ds_dir: Path) -> tuple[Path, int, int]:
    """Assemble the annotated frames + labels into a YOLO tree.

    A frame saved when it was sampled is downloaded as it is. Only frames with
    no saved image are cut from their video, one video at a time (downloaded,
    read in order, deleted), so disk and memory stay at one video plus the
    frames. Downloading every video first (683 clips, ~300 GB, for 5,296
    frames) ran the instance out of space and memory.

    Returns (path to the written data.yaml, n_train, n_val, n_test).

    A clip with a ``split`` (train / val / test, decided by the web app by
    clip, apps/training/splits.py) puts all its frames there. A manifest
    without splits (jobs from before) keeps the old rule: the last
    val_percent of frames by file name are validation, and there is no test.
    """
    classes = manifest["classes"]
    samples = []  # (filename, label_text, video_blob, frame_number, image_key)
    split_of = {}  # filename -> the split its clip was dealt into
    for va in manifest["video_annotations"]:
        for fr in va["frames"]:
            samples.append((fr["filename"], fr["label"], va["video_blob_path"], int(fr["frame_number"]),
                            fr.get("image_key") or ""))
            if va.get("split") in ("train", "val", "test"):
                split_of[fr["filename"]] = va["split"]

    if not samples:
        raise RuntimeError("manifest has no annotated frames to train on")

    # Deterministic split (stable across reruns): sort by filename, last
    # val_percent -> val. Grouping by sorted name keeps adjacent (near-
    # duplicate) frames out of the val set.
    val_pct = min(90, max(1, int(manifest.get("val_percent", 20))))
    samples.sort(key=lambda s: s[0])
    n_val = max(1, len(samples) * val_pct // 100)
    val_set = set(range(len(samples) - n_val, len(samples)))
    # With very few samples, reuse train as val so YOLO has a val set.
    by_clip = bool(split_of) and len(split_of) == len(samples)
    tiny = len(samples) < 5 and not by_clip
    has_test = by_clip and "test" in split_of.values()

    for split in ("train", "val", "test") if has_test else ("train", "val"):
        (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}

    def _place(i, filename, label, write_image):
        stem = Path(filename).stem
        if by_clip:
            targets = [split_of[filename]]
        else:
            targets = ["train", "val"] if tiny else (["val"] if i in val_set else ["train"])
        for split in targets:
            write_image(ds_dir / "images" / split / f"{stem}.jpg")
            (ds_dir / "labels" / split / f"{stem}.txt").write_text(label or "")
            counts[split] += 1

    # The split is decided above, on the full sorted list. Frames saved when
    # they were sampled are downloaded as they are (a few hundred KB each);
    # only frames with no saved image are cut from their video, video by
    # video, in order (sequential reads, no back-seeks).
    extracted = 0
    by_video: dict = {}
    for i, (filename, label, blob, frame_number, image_key) in enumerate(samples):
        if image_key and PROCESSED_BUCKET:
            jpg = WORK / "frame.jpg"
            try:
                _s3.download_file(PROCESSED_BUCKET, image_key, str(jpg))
            except Exception as e:
                log(f"  {filename}: saved frame unreadable ({e}); cutting it from the video")
            else:
                import shutil
                _place(i, filename, label, lambda dest: shutil.copyfile(jpg, dest))
                extracted += 1
                continue
        by_video.setdefault(blob, []).append((frame_number, i, filename, label))
    log(f"{extracted} saved frames downloaded; {sum(len(f) for f in by_video.values())} "
        f"frames to cut from {len(by_video)} videos")

    vids_dir = WORK / "videos"
    vids_dir.mkdir(parents=True, exist_ok=True)
    for v, (blob, frames) in enumerate(by_video.items(), 1):
        local = vids_dir / blob.replace("/", "_")
        log(f"video {v}/{len(by_video)}: s3://{RAW_VIDEOS_BUCKET}/{blob} ({len(frames)} frames)")
        try:
            _s3.download_file(RAW_VIDEOS_BUCKET, blob, str(local))
        except Exception as e:
            log(f"  skip video: could not download ({e})")
            continue
        cap = cv2.VideoCapture(str(local))
        try:
            for frame_number, i, filename, label in sorted(frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = cap.read()
                if not ok or frame is None:
                    log(f"  skip {filename}: could not read frame {frame_number}")
                    continue
                _place(i, filename, label, lambda dest, f=frame: cv2.imwrite(str(dest), f))
                extracted += 1
        finally:
            cap.release()
            local.unlink(missing_ok=True)

    log(f"assembled {extracted}/{len(samples)} frames: "
        + (f"by clip, train {counts['train']} / val {counts['val']} / test {counts['test']}" if by_clip
           else ('tiny: train==val' if tiny else f"train/val, last {val_pct}% val")))

    data_yaml = ds_dir / "data.yaml"
    names_block = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    data_yaml.write_text(
        f"path: {ds_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        + ("test: images/test\n" if has_test else "")
        + f"nc: {len(classes)}\n"
        f"names:\n{names_block}\n"
    )
    return data_yaml, counts["train"], counts["val"], counts["test"]


# Advanced settings the web app may send (beemonitor_web/apps/training/
# hyperparams.py), with their types. Anything else in the manifest is ignored,
# so a bad key can never reach YOLO.train.
HYPERPARAMS = {
    "optimizer": str, "lr0": float, "lrf": float, "momentum": float,
    "weight_decay": float, "warmup_epochs": float, "cos_lr": bool,
    "patience": int, "freeze": int, "seed": int,
    "mosaic": float, "fliplr": float, "flipud": float, "degrees": float,
    "scale": float, "translate": float, "hsv_v": float,
}


def _hyperparams(manifest: dict) -> dict:
    out = {}
    for name, value in (manifest.get("hyperparams") or {}).items():
        cast = HYPERPARAMS.get(name)
        if cast is None or value is None:
            continue
        try:
            out[name] = cast(value)
        except (TypeError, ValueError):
            log(f"ignoring hyperparameter {name}={value!r}")
    # freeze=0 means "freeze nothing"; Ultralytics wants None for that.
    if out.get("freeze") == 0:
        out.pop("freeze")
    return out


def _train(manifest: dict, data_yaml: Path) -> dict:
    from ultralytics import YOLO

    # Fine-tune from existing weights (models bucket) when the manifest asks
    # for it; otherwise start from the pretrained base architecture.
    init_key = manifest.get("init_weights_key") or ""
    if init_key:
        base_path = WORK / "init_weights.pt"
        log(f"fine-tuning from s3://{MODELS_BUCKET}/{init_key}")
        _s3.download_file(MODELS_BUCKET, init_key, str(base_path))
        base = str(base_path)
    else:
        base = manifest.get("base_model", "yolov8n")
        if not base.endswith(".pt"):
            base = f"{base}.pt"
    epochs = int(manifest.get("epochs", 50))
    imgsz = int(manifest.get("imgsz", 640))
    batch = int(manifest.get("batch_size", 16))

    extra = _hyperparams(manifest)

    log(f"training {base} epochs={epochs} imgsz={imgsz} batch={batch} {extra}")
    model = YOLO(base)
    results = model.train(
        data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
        project=str(WORK / "runs"), name="train", exist_ok=True, verbose=True,
        **extra,
    )

    # Locate best.pt.
    best = Path(WORK / "runs" / "train" / "weights" / "best.pt")
    if not best.exists():
        last = Path(WORK / "runs" / "train" / "weights" / "last.pt")
        best = last if last.exists() else None
    if best is None:
        raise RuntimeError("training produced no weights file")

    rd = getattr(results, "results_dict", {}) or {}

    def _m(*keys):
        for k in keys:
            if k in rd:
                return round(float(rd[k]), 4)
        return None

    metrics = {
        "mAP50": _m("metrics/mAP50(B)", "metrics/mAP50"),
        "mAP50_95": _m("metrics/mAP50-95(B)", "metrics/mAP50-95"),
        "precision": _m("metrics/precision(B)", "metrics/precision"),
        "recall": _m("metrics/recall(B)", "metrics/recall"),
    }
    if _segment(manifest):
        # A Segment model is scored on its outlines too (memory/93): (M) = mask.
        metrics.update({
            "mask_mAP50": _m("metrics/mAP50(M)"),
            "mask_mAP50_95": _m("metrics/mAP50-95(M)"),
            "mask_precision": _m("metrics/precision(M)"),
            "mask_recall": _m("metrics/recall(M)"),
        })
    epoch_metrics, best_epoch = _epoch_metrics()
    return {"best": best, "metrics": metrics, "epochs": epochs,
            "epoch_metrics": epoch_metrics, "best_epoch": best_epoch}


def _segment(manifest: dict) -> bool:
    """A Segment job (memory/93): outline labels, -seg weights, mask metrics."""
    return manifest.get("task") == "segment"


def _test_metrics(best: Path, data_yaml: Path, manifest: dict) -> dict:
    """best.pt scored once on the test frames, which training never saw."""
    from ultralytics import YOLO

    r = YOLO(str(best)).val(
        data=str(data_yaml), split="test", imgsz=int(manifest.get("imgsz", 640)),
        batch=int(manifest.get("batch_size", 16)), project=str(WORK / "runs"),
        name="test", exist_ok=True, plots=False, verbose=False,
    )
    box = r.box
    out = {"mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4),
           "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4)}
    seg = getattr(r, "seg", None) if _segment(manifest) else None
    if seg is not None:
        out.update({"mask_mAP50": round(float(seg.map50), 4), "mask_mAP50_95": round(float(seg.map), 4),
                    "mask_precision": round(float(seg.mp), 4), "mask_recall": round(float(seg.mr), 4)})
    return out


def _epoch_metrics() -> tuple[list, "int | None"]:
    """Parse ultralytics' per-epoch results.csv into a compact series for the
    web charts. Column names vary across versions, so match by substring.
    Returns (list of per-epoch dicts, best_epoch): the epoch best.pt came
    from, by ultralytics' fitness = 0.1 * mAP50 + 0.9 * mAP50-95."""
    csv_path = WORK / "runs" / "train" / "results.csv"
    if not csv_path.exists():
        return [], None
    import csv as _csv

    def _num(row, includes, excludes=()):
        for key in row:
            kl = (key or "").lower()
            if all(s in kl for s in includes) and not any(e in kl for e in excludes):
                try:
                    return round(float(row[key]), 5)
                except (TypeError, ValueError):
                    return None
        return None

    out = []
    try:
        with open(csv_path, newline="") as f:
            for i, raw in enumerate(_csv.DictReader(f)):
                row = {(k or "").strip(): v for k, v in raw.items()}
                p = _num(row, ["precision"], ["(m)"])
                r = _num(row, ["recall"], ["(m)"])
                f1 = round(2 * p * r / (p + r), 5) if p and r and (p + r) else None
                ep = _num(row, ["epoch"])
                row_out = {
                    "epoch": int(ep) if ep is not None else i + 1,
                    "mAP50": _num(row, ["map50"], ["95", "(m)"]),
                    "mAP50_95": _num(row, ["map50-95"], ["(m)"]) or _num(row, ["map", "95"], ["(m)"]),
                    "precision": p,
                    "recall": r,
                    "f1": f1,
                    "box_loss": _num(row, ["train", "box", "loss"]) or _num(row, ["box", "loss"]),
                    "cls_loss": _num(row, ["train", "cls", "loss"]) or _num(row, ["cls", "loss"]),
                }
                # A Segment job's mask columns, metrics/mAP50(M) (memory/93).
                mask = _num(row, ["map50", "(m)"], ["95"])
                if mask is not None:
                    row_out["mask_mAP50"] = mask
                out.append(row_out)
    except Exception as e:  # noqa: BLE001 - curves are best-effort
        log(f"epoch-metrics parse failed (non-fatal): {e}")
        return [], None

    best_epoch = None
    best_fit = -1.0
    for row in out:
        m50, m95 = row.get("mAP50"), row.get("mAP50_95")
        if m50 is None and m95 is None:
            continue
        fit = 0.1 * (m50 or 0) + 0.9 * (m95 or 0)
        if fit > best_fit:
            best_fit, best_epoch = fit, row["epoch"]
    return out, best_epoch


_VAL_PRED_CAP = 60  # rendered val-set prediction images uploaded per job


def _save_val_predictions(best: Path, ds_dir: Path, model_key: str) -> list[str]:
    """Run best.pt on the val split, render the predicted boxes onto the
    images, and upload them so the web app can show how the model actually
    behaves on held-out frames. Returns the S3 keys.

    These go to the MODELS bucket, beside best.pt, because they are evidence
    about that specific weights file and should outlive it by exactly as long.
    They used to go to the SageMaker output bucket, which expires everything
    after 7 days -- that bucket exists for transient request/result JSON -- so
    every model older than a week showed a gallery of broken images."""
    from ultralytics import YOLO

    val_dir = ds_dir / "images" / "val"
    frames = sorted(val_dir.glob("*.jpg"))
    if not frames:
        return []
    # Only the frames that are shown, one at a time: predicting the whole val
    # set kept every result (full-size image included) in RAM, and 2,173
    # frames ran the 16 GB instance out of memory (job 11, 2026-11-28).
    model = YOLO(str(best))
    for _ in model.predict(
        source=[str(f) for f in frames[:_VAL_PRED_CAP]], stream=True, save=True, conf=0.25,
        project=str(WORK), name="val_preds", exist_ok=True, verbose=False,
    ):
        pass
    rendered = sorted((WORK / "val_preds").glob("*.jpg"))[:_VAL_PRED_CAP]
    log(f"val predictions: {len(rendered)} of {len(frames)} val frames rendered")
    # Derived from model_key (custom/<user>/<job>/best.pt) so the previews can
    # never drift away from the weights they describe.
    prefix = model_key.rsplit("/", 1)[0] + "/val_preds"
    keys = []
    for f in rendered:
        key = f"{prefix}/{f.name}"
        _s3.upload_file(str(f), MODELS_BUCKET, key)
        keys.append(key)
    log(f"uploaded {len(keys)} val prediction images")
    return keys


def _write_partial_result(result_key, model_key, out, n_train, n_val, n_test, t0) -> None:
    """A completed result as soon as the weights are saved, overwritten by the
    full one at the end. If the steps after it crash, the web app still finds
    the model and its validation metrics instead of only a failure."""
    _s3.put_object(
        Bucket=OUTPUT_BUCKET, Key=result_key, ContentType="application/json",
        Body=json.dumps({
            "status": "completed", "storage_key": model_key, "metrics": out["metrics"],
            "epochs_completed": out["epochs"], "epoch_metrics": out["epoch_metrics"],
            "best_epoch": out["best_epoch"], "train_count": n_train, "val_count": n_val,
            "test_count": n_test, "execution_seconds": round(time.time() - t0, 1),
        }).encode("utf-8"),
    )


def _export_onnx(best: Path, model_key: str) -> None:
    """The model's CPU copy beside best.pt (memory/82): ``best.onnx`` and
    ``best.onnx.json`` with its class names and input size. The web's recount
    worker runs it with OpenCV to find a clip's tubes, without the GPU. Same
    as scripts/export_onnx.py, which does it for models trained before."""
    from ultralytics import YOLO

    model = YOLO(str(best))
    names = [model.names[i] for i in sorted(model.names)]
    imgsz = (getattr(model.model, "args", None) or {}).get("imgsz") or 640
    imgsz = int(imgsz[0] if isinstance(imgsz, (list, tuple)) else imgsz)
    path = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True)
    base = model_key[:-3] if model_key.endswith(".pt") else model_key
    _s3.upload_file(str(path), MODELS_BUCKET, base + ".onnx")
    _s3.put_object(Bucket=MODELS_BUCKET, Key=base + ".onnx.json", ContentType="application/json",
                   Body=json.dumps({"names": names, "imgsz": imgsz, "source": model_key}).encode())
    log(f"uploaded ONNX copy -> s3://{MODELS_BUCKET}/{base}.onnx ({len(names)} classes)")


def main() -> int:
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FAILURE_FILE.parent.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text())
    model_key = manifest["model_key"]      # custom/<user>/<job>/best.pt
    result_key = manifest["result_key"]    # training/<job>/result.json

    try:
        ds_dir = WORK / "dataset"
        data_yaml, n_train, n_val, n_test = _build_dataset(manifest, ds_dir)
        out = _train(manifest, data_yaml)

        # The weights first: SageMaker artifact (model.tar.gz) + an explicit
        # copy to the models bucket so the inference ModelManager can load it
        # by key. Everything after this is extra, so a crash there (job 11 ran
        # out of memory rendering previews) no longer throws the model away.
        import shutil
        shutil.copy(str(out["best"]), str(MODEL_DIR / "best.pt"))
        _s3.upload_file(str(out["best"]), MODELS_BUCKET, model_key)
        log(f"uploaded best.pt -> s3://{MODELS_BUCKET}/{model_key}")
        _write_partial_result(result_key, model_key, out, n_train, n_val, n_test, t0)
        # The CPU copy is for counting tubes from boxes (memory/82); a Segment
        # model runs on the GPU only.
        if not _segment(manifest):
            try:
                _export_onnx(out["best"], model_key)
            except Exception as e:  # noqa: BLE001 - the model is usable without it
                log(f"ONNX export failed (non-fatal; scripts/export_onnx.py can redo it): {e}")

        test_metrics = None
        if n_test:
            try:
                test_metrics = _test_metrics(out["best"], data_yaml, manifest)
                log(f"test set ({n_test} frames): {test_metrics}")
            except Exception as e:  # noqa: BLE001 - the model is fine without it
                log(f"test scoring failed (non-fatal): {e}")

        # Best-effort: rendered predictions on the val set for the web UI.
        val_pred_keys: list[str] = []
        try:
            val_pred_keys = _save_val_predictions(out["best"], ds_dir, model_key)
        except Exception as e:  # noqa: BLE001 - never fail the job over previews
            log(f"val prediction rendering failed (non-fatal): {e}")

        result = {
            "status": "completed",
            "storage_key": model_key,
            "metrics": out["metrics"],
            "epochs_completed": out["epochs"],
            "epoch_metrics": out["epoch_metrics"],
            "best_epoch": out["best_epoch"],
            "train_count": n_train,
            "val_count": n_val,
            "test_count": n_test,
            "test_metrics": test_metrics,
            "val_predictions": val_pred_keys,
            "execution_seconds": round(time.time() - t0, 1),
        }
        _s3.put_object(
            Bucket=OUTPUT_BUCKET, Key=result_key,
            Body=json.dumps(result).encode("utf-8"), ContentType="application/json",
        )
        log(f"done in {result['execution_seconds']}s; metrics={out['metrics']}")
        return 0
    except Exception as e:  # noqa: BLE001 - surface to SageMaker FailureReason
        err = f"{e}\n{traceback.format_exc()}"
        log(f"FAILED: {err}")
        FAILURE_FILE.write_text(str(e)[:1024])
        try:
            _s3.put_object(
                Bucket=OUTPUT_BUCKET, Key=result_key,
                Body=json.dumps({"status": "failed", "error": str(e)[:2000]}).encode("utf-8"),
                ContentType="application/json",
            )
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
