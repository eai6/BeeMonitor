"""Train / validation / test split of a training job's frames, by clip.

All frames of one clip go into one split: neighbouring frames are near-
duplicates, so splitting a clip's frames would put almost the same image in
training and in test and flatter the test score. Clips are shuffled with the
job's own seed (its pk), so a job always gets the same split, then dealt out
until test and validation hold their share of the *frames*. With big clips the
shares land near the targets, not exactly on them; the job records the real
counts and which clip went where.

The trainer (sagemaker_backend/train.py) follows the ``split`` written on each
clip of the manifest. A manifest without it (jobs from before) keeps the old
rule there: the last val_percent of frames by file name.
"""

from __future__ import annotations

import random

SPLITS = ("train", "val", "test")


def assign_splits(video_annotations: list[dict], val_percent: int, test_percent: int,
                  seed: int) -> dict:
    """Write ``split`` on each clip of ``video_annotations`` (in place).

    Returns ``{"frames": {split: n}, "clips": {split: n}}``. With fewer than
    two clips nothing is written: the trainer then reuses training frames for
    validation, as it always has for tiny sets.
    """
    clips = sorted(video_annotations, key=lambda va: va.get("video_blob_path", ""))
    total = sum(len(va["frames"]) for va in clips)
    frames = dict.fromkeys(SPLITS, 0)
    counts = dict.fromkeys(SPLITS, 0)
    if len(clips) < 2 or total == 0:
        return {"frames": frames, "clips": counts}

    random.Random(seed).shuffle(clips)
    want_test = total * max(0, test_percent) / 100 if len(clips) >= 3 else 0
    want_val = total * max(1, val_percent) / 100
    for va in clips:
        n = len(va["frames"])
        if frames["test"] < want_test:
            split = "test"
        elif frames["val"] < want_val:
            split = "val"
        else:
            split = "train"
        va["split"] = split
        frames[split] += n
        counts[split] += 1

    # A clip bigger than the shares can leave nothing to train on: give
    # training the last clip dealt to a held-out split.
    if counts["train"] == 0:
        va = clips[-1]
        frames[va["split"]] -= len(va["frames"])
        counts[va["split"]] -= 1
        va["split"] = "train"
        frames["train"] += len(va["frames"])
        counts["train"] += 1
    return {"frames": frames, "clips": counts}
